"""Synthetic bench logs from a KNOWN BAM model, to test the fit end to end (parameter recovery).

These are not servo data. They are generated with bam.simulate.Simulator from TRUTH (a DS-R003G model with chosen
parameters), sampled at ~100 Hz with timestamp jitter, position quantisation (270 deg / 4096 ticks) and noise, and written
in BAM's raw format, so the same bam.process -> bam.fit path as real logs is exercised and the fitted parameters can be
compared with the truth.
"""
import json
import os

import numpy as np

from . import ds_actuator, protocol
from bam import simulate
from bam.model import load_model_from_dict

ds_actuator.register()

TRUTH = {"model": "m2", "actuator": "ds_r003g", "kt": 1.7, "R": 3.2, "armature": 0.004, "error_gain_ratio": 1.4,
         "max_velocity": 4.2, "command_delay": 0.012, "q_offset": 0.02, "friction_base": 0.04,
         "friction_stribeck": 0.03, "dtheta_stribeck": 0.3, "alpha": 1.5, "friction_viscous": 0.03}


def make_logs(logdir, truth=TRUTH, loads=protocol.LOADS, kps=(8, 32), trajectories=protocol.TRAJECTORIES, seed=0,
              rate_hz=100.0, noise_rad=0.0015, amp_scale=0.9, vin=7.4):
    rng = np.random.default_rng(seed)
    os.makedirs(logdir, exist_ok=True)
    paths = []
    for (mass, length) in loads:
        for kp in kps:
            for name in trajectories:
                tr = protocol.BAM_TRAJECTORIES[name]
                dt = 0.001
                n = int(tr.duration / dt)
                goal = np.array([tr(k * dt)[0] * amp_scale for k in range(n)])
                en = np.array([tr(k * dt)[1] for k in range(n)])
                goal = np.clip(goal, -1.5708, 1.5708)
                model = load_model_from_dict(truth)
                log = {"mass": mass, "arm_mass": protocol.ARM_MASS_KG, "length": length, "kp": kp, "vin": vin, "dt": dt,
                       "entries": [{"position": 0.0, "speed": 0.0, "goal_position": float(goal[k]),
                                    "torque_enable": bool(en[k])} for k in range(n)]}
                pos = np.array(simulate.Simulator(model).rollout_log(log, simulate_control=True)[0])
                # sample at ~rate_hz with jitter
                ts = np.cumsum(rng.normal(1 / rate_hz, 0.1 / rate_hz, int(tr.duration * rate_hz * 1.05)))
                ts = ts[ts < tr.duration - 0.01]
                ts = np.concatenate([[0.0], ts])
                q = np.interp(ts, np.arange(n) * dt, pos)
                q = np.round(q / 0.001150) * 0.001150 + rng.normal(0, noise_rad, len(ts))
                g = np.interp(ts, np.arange(n) * dt, goal)
                e = np.interp(ts, np.arange(n) * dt, en.astype(float)) > 0.5
                speed = np.gradient(q, ts)
                data = {"mass": mass, "arm_mass": protocol.ARM_MASS_KG, "length": length, "kp": kp, "vin": vin,
                        "motor": "ds_r003g", "trajectory": name,
                        "entries": [{"timestamp": float(ts[k]), "position": float(q[k]), "speed": float(speed[k]),
                                     "load": 0.0, "input_volts": vin, "temp": 30.0, "goal_position": float(g[k]),
                                     "torque_enable": bool(e[k])} for k in range(len(ts))]}
                path = os.path.join(logdir, f"synth_{name}_kp{kp}_m{mass}_l{length}.json")
                with open(path, "w") as fh:
                    json.dump(data, fh)
                paths.append(path)
    return paths
