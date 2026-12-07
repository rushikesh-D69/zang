"""OPTIONAL: run the identified BAM servo model inside the CPU MuJoCo sim instead of the position-actuator approximation.

BAM ships a MuJoCo CPU implementation: `bam.mujoco.MujocoController` (verified in better-actuator-models 1.0.3). Every
physics substep it (1) computes the motor torque from the firmware-like P law with the rate-limited internal target and
back-EMF, (2) writes it to data.ctrl, and (3) rewrites dof_frictionloss / dof_damping from the identified friction model
(Stribeck, load-dependent, ...). The actuators must be MuJoCo `motor`s (ctrl = torque), not `position`.

This module is the glue for the Zang model, for whoever owns the env files (zang_rl/gym_env.py, sim2sim.py); it does not
touch them. Not usable in zang_rl/env.py (mujoco.rollout runs C threads: no Python callback per substep) nor in the MJX env.

    from sysid.bam_mujoco import BamServoBank
    bank = BamServoBank(model, data, zm.joint_names, "path/to/bam_params.json")   # once, after robot.build / DR
    ...per substep, instead of  d.ctrl[zm.act_ids] = prof[k] + calib:
    bank.set_targets(prof[k] + calib)     # joint targets in wire order (rad)
    bank.update()                          # writes ctrl (torque) + friction/damping for this substep
    mujoco.mj_step(model, data)
    ...on reset:  bank.reset()

What changes in the model: `to_motor_actuators` rewrites the compiled MjModel's actuators in place (gain 1, no bias, no
ctrl range), so build a separate model for this mode (copy the MjModel), and skip the ServoCfg-based randomisation of kp,
force_limit, damping, frictionloss (BAM sets damping and frictionloss each step, and armature once). Randomise instead
through the BAM model: `bank.model.actuator.kp` (firmware gain), `bank.model.error_gain_ratio.value`, `kt`, `R`,
`max_velocity`, `armature` are plain attributes. Command latency and the ramp stay in core.servo_profile.
Cost: about 15 joints x 10 substeps = 150 Python calls per control step (measured below in the README).
"""
import mujoco
import numpy as np

from . import ds_actuator

ds_actuator.register()
from bam.model import load_model  # noqa: E402
from bam.mujoco import MujocoController  # noqa: E402


def to_motor_actuators(m, act_ids):
    """In place: make the listed actuators plain torque motors (ctrl = joint torque, no limits)."""
    a = np.asarray(act_ids)
    m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_gainprm[a, 0] = 1.0
    m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_NONE
    m.actuator_biasprm[a, :3] = 0.0
    m.actuator_ctrllimited[a] = 0
    m.actuator_forcelimited[a] = 0
    return m


class BamServoBank:
    def __init__(self, mj_model, mj_data, joint_names, bam_params_json=None, bam_model=None, act_ids=None):
        self.m, self.d = mj_model, mj_data
        self.names = list(joint_names)
        self.model = bam_model or load_model(bam_params_json)
        ids = [mj_model.actuator(n).id for n in self.names] if act_ids is None else act_ids
        to_motor_actuators(mj_model, ids)
        self.ctrl = MujocoController(self.model, self.names, mj_model, mj_data)

    def set_targets(self, q):
        self.ctrl.q_target[:] = q

    def update(self):
        self.ctrl.update()

    def reset(self):
        self.ctrl.reset()
