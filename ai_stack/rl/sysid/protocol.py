"""The DS-R003G bench protocol: what to record, in BAM's recording scheme (bam.feetech / bam.dynamixel all_record).

BAM records every (load, Kp, trajectory) combination for 6 s each, resamples to dt = 5 ms, and fits all logs jointly.
We keep that structure and only change the loads to the DS-R003G's torque class.
"""
from bam.trajectory import trajectories as BAM_TRAJECTORIES  # verified API: dict name -> callable(t) -> (angle, enable)

# trajectories BAM's all_record uses for MX/XL/Feetech servos (4 of the 7 in bam.trajectory)
TRAJECTORIES = ["sin_sin", "lift_and_drop", "up_and_down", "sin_time_square"]
DURATION_S = 6.0          # every BAM trajectory runs 6 s
PRE_HOLD_S = 1.0          # BAM holds the first goal for 1 s before logging
DT_PROCESSED = 0.005      # bam.process --dt default

# Firmware P gains swept by BAM for MX/XL320/Feetech: [4, 8, 16, 32]. The docs say: take the vendor default kp and
# test [kp/6, kp/4, kp/2, kp]. DS-R003G default is unknown; 32 is the ASSUMED SCS default (see ds_actuator.py).
KPS = [4, 8, 16, 32]

# Pendulum loads: (tip mass kg, arm length m). Gravity torque at horizontal = m g L must stay well under the 3.4 N.m
# stall (DS-R003D datasheet) and the 2.1 N.m dynamic rating: largest here 1.0 kg x 0.15 m = 1.47 N.m (43 % of stall).
# Spread over inertia (m L^2 from 0.002 to 0.0225 kg.m^2) and gravity torque (0.2 to 1.5 N.m).
LOADS = [(0.2, 0.10), (0.5, 0.10), (0.5, 0.15), (1.0, 0.10), (1.0, 0.15)]
ARM_MASS_KG = 0.03        # default arm bar mass (measure yours; BAM's Pendulum uses it as a uniform rod)

# 5 loads x 4 kp x 4 trajectories = 80 logs x 6 s = 8 min of motion, about 25 min with the return-to-zero and rests.


def session_plan(loads=LOADS, kps=KPS, trajectories=TRAJECTORIES):
    """List of dicts (mass, length, kp, trajectory), in the order BAM's all_record runs them (kp outer, trajectory inner)."""
    return [{"mass": m, "length": l, "kp": kp, "trajectory": tr}
            for (m, l) in loads for kp in kps for tr in trajectories]


def gravity_torque(mass, length, arm_mass=ARM_MASS_KG):
    """N.m at the horizontal arm (same expression as bam.testbench.Pendulum.compute_bias at q = pi/2)."""
    return (mass + arm_mass / 2) * 9.80665 * length


def trajectory_stats(name, amp_scale=1.0, n=3000):
    """(max |angle|, max |speed|) in rad and rad/s of a BAM trajectory scaled by amp_scale."""
    import numpy as np
    tr = BAM_TRAJECTORIES[name]
    ts = np.linspace(0, tr.duration, n)
    a = np.array([tr(t)[0] for t in ts]) * amp_scale
    return float(np.max(np.abs(a))), float(np.max(np.abs(np.gradient(a, ts))))
