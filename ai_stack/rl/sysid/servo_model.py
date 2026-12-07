"""The simple servo model the Zang sims use (ServoCfg) rolled out on the pendulum bench logs.

This is the TARGET of the BAM export: a MuJoCo-style position actuator
    tau = clip(kp * (target - q), -force_limit, +force_limit)
on a joint with damping, armature and Coulomb frictionloss, behind a command latency and a target slew cap (vmax).
Two implementations of the same model:
  * rollout_numpy: vectorised over all logs (fast; used for the least-squares re-fit),
  * rollout_mujoco: the real MuJoCo engine (bam.testbench_mujoco.Pendulum spec + a position actuator), used to
    verify the numbers before they go into assets/servo_ds_r003g.json.
Both read BAM processed logs (dt = 5 ms): pendulum mass / arm_mass / length, the goal_position series and torque_enable.
The BAM reference simulator (bam.simulate.Simulator) and this model share the same friction-clipping integrator, so
differences between them are due to the model structure, not to the numerics.
"""
import numpy as np

from bam.simulate import fractional_delay_shift

G = 9.80665
FIELDS = ("kp", "damping", "armature", "frictionloss", "force_limit")


def _slew(goal, vmax, dt, q0):
    """Target after a slew-rate cap of vmax rad/s (the servo's internal target limiter), starting at q0."""
    out = np.empty_like(goal)
    prev = q0
    step = vmax * dt
    for k in range(goal.shape[0]):
        prev = prev + np.clip(goal[k] - prev, -step, step)
        out[k] = prev
    return out


def _kp_scale(log_kp, servo):
    """The bench sweeps the firmware P gain; servo["kp"] is the position gain at the gain the ROBOT runs (servo["kp_ref"],
    firmware units). In the unsaturated regime the torque slope is proportional to the firmware gain, so a log recorded at
    another firmware gain sees kp * log_kp / kp_ref. Without kp_ref there is no scaling."""
    ref = servo.get("kp_ref")
    return 1.0 if not ref else np.asarray(log_kp, float) / ref


def rollout_numpy(batch, servo, latency_s=None, vmax=None):
    """batch: Logs.make_batch() dict. servo: dict with FIELDS (+ optionally latency_s, vmax). -> positions (T, N)."""
    dt = float(np.asarray(batch["dt"]).reshape(-1)[0])
    ent = batch["entries"]
    T = len(ent)
    goal = np.stack([e["goal_position"] for e in ent])
    en = np.stack([e["torque_enable"] for e in ent]).astype(float)
    latency_s = servo.get("latency_s", 0.0) if latency_s is None else latency_s
    vmax = servo.get("vmax", 1e3) if vmax is None else vmax
    q = np.array(ent[0]["position"], float)
    dq = np.array(ent[0]["speed"], float) if "speed" in ent[0] else np.zeros_like(q)
    if latency_s > 0:
        goal = fractional_delay_shift(goal, latency_s, dt)
    tgt = _slew(goal, vmax, dt, q.copy())
    m, ma, L = np.asarray(batch["mass"], float), np.asarray(batch["arm_mass"], float), np.asarray(batch["length"], float)
    inertia = m * L ** 2 + ma / 3 * L ** 2 + servo["armature"]
    pos = np.empty((T, len(q)))
    kp = servo["kp"] * _kp_scale(batch["kp"], servo)
    fl, damp, fric = servo["force_limit"], servo["damping"], servo["frictionloss"]
    for k in range(T):
        pos[k] = q
        bias = -(m + ma / 2) * G * L * np.sin(q)
        tau_m = np.clip(kp * (tgt[k] - q), -fl, fl) * en[k]
        net = tau_m + bias
        tau_stop = inertia / dt * dq + net
        net = net - np.sign(tau_stop) * np.minimum(np.abs(tau_stop), fric + damp * np.abs(dq))
        dq = np.clip(dq + net / inertia * dt, -100.0, 100.0)
        q = q + dq * dt
    return pos


def rollout_mujoco(log, servo, substeps=1):
    """One processed log through real MuJoCo with a position actuator carrying `servo`. -> positions (T,)."""
    import mujoco
    from bam.testbench_mujoco import Pendulum as MjPendulum
    dt = float(log["dt"])
    spec = MjPendulum({"mass": log["mass"], "arm_mass": log["arm_mass"], "length": log["length"]}).build_spec("pendulum")
    # replace the BAM motor by a position servo with the exported fields
    act = spec.actuators[0]
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    kp = servo["kp"] * float(_kp_scale(log["kp"], servo))
    act.gainprm[0] = kp
    act.biasprm[:3] = [0.0, -kp, 0.0]
    act.forcelimited = 1
    act.forcerange = [-servo["force_limit"], servo["force_limit"]]
    jnt = spec.joints[0]
    jnt.damping = [servo["damping"], 0.0, 0.0]
    jnt.armature, jnt.frictionloss = servo["armature"], servo["frictionloss"]
    m = spec.compile()
    m.opt.timestep = dt / substeps
    d = mujoco.MjData(m)
    ent = log["entries"]
    d.qpos[0] = ent[0]["position"]
    d.qvel[0] = ent[0].get("speed", 0.0)
    goal = np.array([e["goal_position"] for e in ent])
    en = np.array([e["torque_enable"] for e in ent], bool)
    lat, vmax = servo.get("latency_s", 0.0), servo.get("vmax", 1e3)
    if lat > 0:
        goal = fractional_delay_shift(goal, lat, dt)
    tgt = _slew(goal, vmax, dt, float(d.qpos[0]))
    pos = np.empty(len(ent))
    for k in range(len(ent)):
        pos[k] = d.qpos[0]
        m.actuator_gainprm[0, 0] = kp if en[k] else 0.0
        m.actuator_biasprm[0, 1] = -kp if en[k] else 0.0
        d.ctrl[0] = tgt[k]
        for _ in range(substeps):
            mujoco.mj_step(m, d)
    return pos


def torque_mask(batch):
    """(T, N) 1.0 where the servo is powered. The Zang sims never release torque, and a powered-off servo has no
    back-EMF damping, so torque-off samples (lift_and_drop's drop phase) are left out of the comparison and the re-fit."""
    return np.stack([e["torque_enable"] for e in batch["entries"]]).astype(float)


def mae_numpy(batch, servo, masked=True):
    pos = rollout_numpy(batch, servo)
    ref = np.stack([e["position"] for e in batch["entries"]])
    w = torque_mask(batch) if masked else np.ones_like(ref)
    return float((np.abs(pos - ref) * w).sum() / w.sum()), None


def mae_mujoco(logs, servo, substeps=1, masked=True):
    num = den = 0.0
    for l in logs:
        ref = np.array([e["position"] for e in l["entries"]])
        w = np.array([e["torque_enable"] for e in l["entries"]], float) if masked else np.ones_like(ref)
        num += float((np.abs(rollout_mujoco(l, servo, substeps) - ref) * w).sum())
        den += float(w.sum())
    return num / den
