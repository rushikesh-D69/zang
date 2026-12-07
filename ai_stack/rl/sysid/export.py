"""Turn an identified BAM model into assets/servo_ds_r003g.json (ServoCfg: kp, force_limit, damping, armature,
frictionloss, vmax, plus latency) and report what the mapping costs.

BAM's model is richer than ServoCfg:
  BAM  voltage-controlled DC motor:  duty = clip(rate-limited error * kp * error_gain * error_gain_ratio, +-max_pwm),
       tau_m = kt * vin * duty / R - kt^2 / R * dq     (back-EMF),
       friction budget (Coulomb + Stribeck + load-dependent + directional + quadratic, + viscous), stop-torque clipping.
  Zang  tau = clip(kp * (target - q), +-force_limit);  joint damping, armature, Coulomb frictionloss;  latency; vmax.
Mapping (step A, "analytic", the same algebra as bam.to_mujoco.voltage_controlled_to_mujoco, minus its max_pwm factor
on kp, which is wrong for a pure P law):
  kp           = kt * vin * (kp_fw * error_gain * error_gain_ratio) / R        small-signal torque per rad, at the
                 firmware gain kp_fw the ROBOT runs (--robot-kp); bench logs at other gains are scaled by log_kp / kp_fw
  force_limit  = kt * vin * max_pwm / R                                        stall torque at the supply voltage
  damping      = friction_viscous + kt^2 / R                                   back-EMF linearised as viscous
  frictionloss = friction_base  (+ the time average of the Stribeck / load-dependent terms over the bench logs)
  armature     = armature, vmax = max_velocity, latency_s = command_delay
Samples with torque released (lift_and_drop's drop phase) are excluded from every MAE and from the re-fit: the Zang sims
never unpower a servo, and an unpowered servo has no back-EMF damping, which the position-actuator model cannot show.
Step B ("refit") re-fits kp, damping, armature, frictionloss, force_limit on the bench logs with vmax and latency held,
starting from step A, because the richer friction cannot be represented exactly. The cost of the mapping is reported
as the change in position MAE (rad) on the logs: BAM model -> step A -> step B, in the reference integrator and in
real MuJoCo.
"""
import copy
import datetime
import json
import os

import numpy as np

from . import ds_actuator, servo_model as SM

ds_actuator.register()
from bam import simulate  # noqa: E402
from bam.logs import Logs  # noqa: E402
from bam.model import load_model  # noqa: E402

ASSET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "servo_ds_r003g.json")


def averaged_friction(model, logs):
    """Time-average of BAM's (frictionloss, damping) while the pendulum moves with torque on, over all logs."""
    rec = []
    orig = model.compute_frictions

    def spy(tm, te, dq):
        fl, dm = orig(tm, te, dq)
        rec.append((float(np.mean(fl)), float(np.mean(dm))))
        return fl, dm
    model.compute_frictions = spy
    try:
        for log in logs.logs:
            simulate.Simulator(model).rollout_log(log, simulate_control=True)
    finally:
        model.compute_frictions = orig
    a = np.array(rec)
    return float(a[:, 0].mean()), float(a[:, 1].mean())


def analytic_map(model, mean_frictionloss=None, robot_kp=None):
    """robot_kp: the firmware P gain the robot will run with (default: the actuator's nominal kp)."""
    act = model.actuator
    kt, R = model.kt.value, model.R.value
    robot_kp = act.kp if robot_kp is None else robot_kp
    gain = robot_kp * act.error_gain * model.error_gain_ratio.value
    return {"kp_ref": robot_kp,
        "kp": kt * act.vin * gain / R,
        "force_limit": kt * act.vin * act.max_pwm / R,
        "damping": model.friction_viscous.value + kt ** 2 / R,
        "frictionloss": model.friction_base.value if mean_frictionloss is None else mean_frictionloss,
        "armature": model.armature.value,
        "vmax": model.max_velocity.value,
        "latency_s": model.command_delay.value,
    }


def refit(batch, start, iters=200):
    """Least squares on log-parameters of (kp, damping, armature, frictionloss, force_limit); vmax, latency fixed."""
    from scipy.optimize import least_squares
    ref = np.stack([e["position"] for e in batch["entries"]])
    w = SM.torque_mask(batch)
    keys = list(SM.FIELDS)
    x0 = np.log(np.array([max(start[k], 1e-6) for k in keys]))
    lo, hi = x0 - np.log(30.0), x0 + np.log(30.0)

    def resid(x):
        s = dict(start)
        s.update({k: float(np.exp(v)) for k, v in zip(keys, x)})
        # mean over logs, per sample, of |error|: smooth L1 via soft_l1 below
        return ((SM.rollout_numpy(batch, s) - ref) * w).ravel()
    res = least_squares(resid, x0, bounds=(lo, hi), loss="soft_l1", f_scale=0.05, diff_step=0.05,
                        max_nfev=iters, x_scale=1.0)
    out = dict(start)
    out.update({k: float(np.exp(v)) for k, v in zip(keys, res.x)})
    return out


def _masked_mae(rollouts, logs, masked):
    num = den = 0.0
    for pos, l in zip(rollouts, logs.logs):
        ref = np.array([e["position"] for e in l["entries"]])
        w = np.array([e["torque_enable"] for e in l["entries"]], float) if masked else np.ones_like(ref)
        num += float((np.abs(np.array(pos) - ref) * w).sum())
        den += float(w.sum())
    return num / den


def mae_bam(model, logs, masked=True):
    return _masked_mae([simulate.Simulator(model).rollout_log(l, simulate_control=True)[0] for l in logs.logs], logs, masked)


def mae_bam_mujoco(model, logs, masked=True):
    from bam import mujoco as bm
    return _masked_mae([bm.Simulator(model, command_delay=True).rollout_log(l)[0] for l in logs.logs], logs, masked)


def export(params_json, logdir, out_json, source, validation_logdir=None, write_assets=False, do_refit=True,
           mujoco_check=True, robot_kp=None):
    """source: "real" | "emulator" | "synthetic". Only "real" may write the assets file (and set identified=true)."""
    import bam
    model = load_model(params_json)
    logs = Logs(logdir)
    batch = logs.make_batch()
    fl_mean, dm_mean = averaged_friction(load_model(params_json), logs)
    A = analytic_map(model, fl_mean, robot_kp)
    rep = {"source": source, "date": datetime.date.today().isoformat(), "bam_version": getattr(bam, "__version__", "1.0.3"),
           "bam_model": model.name, "bam_actuator": model.actuator_name, "n_logs": len(logs.logs),
           "logdir": os.path.abspath(logdir), "params_file": os.path.abspath(params_json),
           "bam_params": model.get_parameter_values(), "bam_mean_frictionloss": fl_mean, "bam_mean_damping_term": dm_mean,
           "mae_rad": {}}
    rep["mae_rad_all_samples_bam_reference"] = mae_bam(load_model(params_json), logs, masked=False)
    rep["torque_off_fraction"] = 1.0 - float(SM.torque_mask(batch).mean())
    rep["mae_rad"]["bam_reference"] = mae_bam(load_model(params_json), logs)
    A_servo = {k: A[k] for k in SM.FIELDS} | {"vmax": A["vmax"], "latency_s": A["latency_s"], "kp_ref": A["kp_ref"]}
    rep["analytic"] = A_servo
    rep["mae_rad"]["analytic_numpy"] = SM.mae_numpy(batch, A_servo)[0]
    best = A_servo
    with open(ASSET) as fh:        # the servo model the sims use right now (placeholder until a real export is written)
        cur = json.load(fh)
    cur_servo = {k: cur[k] for k in SM.FIELDS} | {"vmax": cur["vmax"], "latency_s": cur.get("latency_s", 0.0),
                                                      "kp_ref": ds_actuator.DEFAULT_KP}
    rep["asset_current"] = cur_servo
    rep["mae_rad"]["asset_current_numpy"] = SM.mae_numpy(batch, cur_servo)[0]
    if do_refit:
        best = refit(batch, A_servo)
        rep["mae_rad"]["refit_numpy"] = SM.mae_numpy(batch, best)[0]
    rep["servo"] = best
    if mujoco_check:
        rep["mae_rad"]["bam_mujoco_backend"] = mae_bam_mujoco(load_model(params_json), logs)
        rep["mae_rad"]["analytic_mujoco"] = SM.mae_mujoco(logs.logs, A_servo)
        if do_refit:
            rep["mae_rad"]["refit_mujoco"] = SM.mae_mujoco(logs.logs, best)
    if validation_logdir:
        vl = Logs(validation_logdir)
        vb = vl.make_batch()
        rep["mae_rad_validation"] = {"bam_reference": mae_bam(load_model(params_json), vl),
                                     "analytic_numpy": SM.mae_numpy(vb, A_servo)[0],
                                     "servo_numpy": SM.mae_numpy(vb, best)[0]}
    m = rep["mae_rad"]
    final = m.get("refit_numpy", m["analytic_numpy"])
    rep["mapping_cost_rad"] = {"analytic_minus_bam": m["analytic_numpy"] - m["bam_reference"],
                               "final_minus_bam": final - m["bam_reference"]}
    rep["mapping_cost_percent_of_bam"] = {k: 100 * v / max(m["bam_reference"], 1e-9)
                                          for k, v in rep["mapping_cost_rad"].items()}
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(rep, fh, indent=1)
    if write_assets:
        if source != "real":
            raise SystemExit(f"refusing to write {ASSET}: source={source!r}. Only logs recorded on the real servo may "
                             "become the sim's servo model.")
        write_asset(best, rep)
    return rep


def write_asset(servo, rep, path=ASSET):
    """Merge the exported values into the assets file (schema v2), keep unknown keys, set identified=true."""
    with open(path) as fh:
        cur = json.load(fh)
    cur.update(schema_version=2, kp=servo["kp"], damping=servo["damping"], armature=servo["armature"],
               frictionloss=servo["frictionloss"], force_limit=servo["force_limit"], vmax=servo["vmax"],
               latency_s=servo["latency_s"], kp_firmware=servo.get("kp_ref"), identified=True)
    cur["bam"] = {"source": rep["source"], "date": rep["date"], "bam_version": rep["bam_version"],
                  "model": rep["bam_model"], "actuator": rep["bam_actuator"], "params": rep["bam_params"],
                  "mae_rad": rep["mae_rad"], "mapping_cost_rad": rep["mapping_cost_rad"], "n_logs": rep["n_logs"]}
    with open(path, "w") as fh:
        json.dump(cur, fh, indent=2)
    return path


def check_fit(params_json, logdir, report_json=None, png=None, n_plot=4):
    """Sanity checks of a fit: parameters at their search bounds, datasheet cross-checks, held-out style overlay plot."""
    model = load_model(params_json)
    out = {"at_bounds": [], "datasheet": {}}
    for name, p in model.get_parameters().items():
        if not p.optimize:
            continue
        span = p.max - p.min
        if p.value - p.min < 0.02 * span:
            out["at_bounds"].append(f"{name} at its LOWER bound ({p.min})")
        if p.max - p.value < 0.02 * span:
            out["at_bounds"].append(f"{name} at its UPPER bound ({p.max})")
    act = model.actuator
    stall = model.kt.value * act.vin * act.max_pwm / model.R.value
    out["datasheet"] = {
        "stall_torque_Nm_fit": stall, "stall_torque_Nm_DS-R003D": ds_actuator.STALL_TORQUE_NM,
        "stall_ratio": stall / ds_actuator.STALL_TORQUE_NM,
        "noload_speed_rad_s_fit": min(model.max_velocity.value, act.vin * act.max_pwm / model.kt.value),
        "noload_speed_rad_s_DS-R003D": ds_actuator.NOLOAD_SPEED,
        "note": "DS-R003D is the closest public datasheet, not the DS-R003G: a ratio of 0.6 to 1.6 is plausible, "
                "outside that, suspect the bench (supply sag, loose horn, wrong mass or length)."}
    if png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        logs = Logs(logdir)
        pick = logs.logs[:: max(1, len(logs.logs) // n_plot)][:n_plot]
        servo = json.load(open(report_json))["servo"] if report_json else None
        fig, axes = plt.subplots(len(pick), 1, figsize=(9, 2.4 * len(pick)), squeeze=False)
        for ax, log in zip(axes[:, 0], pick):
            t = [e["timestamp"] for e in log["entries"]]
            ax.plot(t, [e["position"] for e in log["entries"]], "k", lw=1.2, label="measured")
            ax.plot(t, [e["goal_position"] for e in log["entries"]], ":", color="gray", label="goal")
            ax.plot(t, simulate.Simulator(load_model(params_json)).rollout_log(log, simulate_control=True)[0], "C0",
                    label="BAM model")
            if servo:
                ent = [{k: np.array([v]) for k, v in e.items()} for e in log["entries"]]
                batch = {"mass": np.array([log["mass"]]), "arm_mass": np.array([log["arm_mass"]]),
                         "length": np.array([log["length"]]), "dt": np.array([log["dt"]]), "kp": np.array([log["kp"]]),
                         "entries": ent}
                ax.plot(t, SM.rollout_numpy(batch, servo)[:, 0], "C3--", label="exported ServoCfg")
            ax.set_title(f"{log['trajectory']}  kp={log['kp']}  {log['mass']} kg x {log['length']} m", fontsize=9)
            ax.set_ylabel("rad")
        axes[0, 0].legend(ncol=4, fontsize=8)
        axes[-1, 0].set_xlabel("s")
        fig.tight_layout()
        fig.savefig(png, dpi=110)
        out["png"] = png
    return out
