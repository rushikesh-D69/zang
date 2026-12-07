"""ASAP step 1: run a policy on the robot (or an emulator) over ZLink and log what the delta-action model needs.

    # real robot, policy on the stand (feet just off the floor first, then on a slack safety string):
    rl/.venv/bin/python -m asap.collect --host zang.local --policy export/policy.onnx --episodes 10 --episode-s 10 \
        --excite 0.3 --out asap/runs/robot_001.npz
    # the home baseline (zero action) plus identification excitation
    rl/.venv/bin/python -m asap.collect --host zang.local --policy home --excite 0.5 --out asap/runs/robot_home.npz
    # no hardware: an in-process emulator on a spare port (kinematic servo lag, or --physics = MuJoCo twin)
    rl/.venv/bin/python -m asap.collect --emulate [--physics] --policy home --excite 0.5 --out asap/runs/emu.npz

Each control tick (50 Hz, like the P4 loop): read the latest STATE, build the 50-value IMU-free observation from two
successive bus reads (obs.py), query the policy, add the optional excitation, send JOINT_TARGETS (target = home + 0.3 * a,
move_ms = one control period) and log obs, action, measured q, and the NEXT tick's measured q. The robot never runs the
delta: this is the data the delta is fitted on (asap/README.md).

Also measured and written into the run's meta: the STATE rate, the tick timing jitter, and the command-to-motion latency
(velocity cross-correlation, as in tools/servo_id.py), which is the number to compare with the sim's latency range.

Safety: the run starts and ends with GO_HOME, each episode holds home for 1 s first, joint limits are enforced by the
firmware, Ctrl-C sends HOLD. There is no IMU on v0.0.1, so no fall detection: use the stand and the safety string.
"""
from __future__ import annotations

import argparse
import os
import threading
import time

import numpy as np

from asap import common as C
from zang_ai.link import zlink as Z
from zang_ai.link.client import RobotLink
from zang_ai.link.recorder import StateRecorder, estimate_delay


def load_policy(spec, n_obs):
    """'home' -> zero action. Otherwise an ONNX file: obs (1, n_obs) float32 -> action (1, 15) in env units."""
    if spec == "home":
        return lambda obs: np.zeros(C.N_JOINTS)
    import onnxruntime as ort
    sess = ort.InferenceSession(spec, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    if inp.shape[-1] not in (n_obs, "obs", None) and isinstance(inp.shape[-1], int):
        raise SystemExit(f"{spec}: expects {inp.shape[-1]} observation values, the IMU-free layout has {n_obs}")
    name = inp.name
    return lambda obs: np.asarray(sess.run(None, {name: obs[None].astype(np.float32)})[0]).reshape(-1)[:C.N_JOINTS]


def start_emulator(physics, port):
    from zang_ai.link.emulator import Emulator
    from zang_ai.robot import RobotModel
    emu = Emulator(RobotModel(), port, physics=physics)
    stop = threading.Event()
    threading.Thread(target=emu.serve, args=(stop,), daemon=True).start()
    return emu, stop


def run(a):
    home, lower, upper, names = C.robot_table()
    cfg = C.EnvCfg(task=a.task)
    dt, scale = cfg.ctrl_dt, cfg.action_scale
    rng = np.random.default_rng(a.seed)
    policy = load_policy(a.policy, 50)
    stop_emu = None
    host, port = a.host, a.port
    if a.emulate:
        port = a.port + 100
        _, stop_emu = start_emulator(a.physics, port)
        host = "127.0.0.1"
    link = RobotLink(host, port)
    info = link.connect()
    print("connected:", info)
    link.torque_on()
    link.go_home(1500)
    time.sleep(2.0)
    episodes, ticks_dt = [], []
    command = np.array(a.command, float)
    rec = StateRecorder(link)
    rec.__enter__()
    t_run0 = time.perf_counter()
    try:
        for ep in range(a.episodes):
            link.targets(home, 600)
            time.sleep(1.0)
            exc = C.Excitation(a.excite, a.excite_tau, dt, rng)
            phase = rng.uniform(0, 2 * np.pi)
            obs_l, act_l, q_l, qc_l, t_l = [], [], [], [], []
            q_prev = None
            last_action = np.zeros(C.N_JOINTS)
            n = int(round(a.episode_s / dt))
            t_next = time.perf_counter()
            for k in range(n):
                st = link.state
                q = None if st is None else np.asarray(st.q_meas, float)
                if q is None or np.isnan(q).any():       # servo not read this cycle: reuse the previous read
                    q = q_l[-1] if q_l else home.copy()
                if q_prev is None:
                    q_prev = q.copy()
                obs = C.build_obs(q, q_prev, last_action, command, phase, home, dt, a.task)
                action = np.clip(policy(obs) + exc(), -10.0, 10.0)
                target = C.action_to_target(action, home, lower, upper, scale)
                link.targets(target, int(round(dt * 1000)))
                obs_l.append(obs)
                act_l.append(action)
                q_l.append(q)
                qc_l.append(np.asarray(st.q_cmd, float) if st is not None else np.full(C.N_JOINTS, np.nan))
                t_l.append(time.perf_counter() - t_run0)
                q_prev, last_action = q, action
                phase = C.advance_phase(phase, dt, cfg.gait_period_s)
                t_next += dt
                ticks_dt.append(time.perf_counter() - (t_next - dt))
                time.sleep(max(0.0, t_next - time.perf_counter()))
            episodes.append(dict(obs=np.array(obs_l), action=np.array(act_l), q_meas=np.array(q_l), q_cmd=np.array(qc_l),
                                 t=np.array(t_l)))
            print(f"episode {ep + 1}/{a.episodes}: {n} ticks")
    except KeyboardInterrupt:
        print("interrupted: HOLD")
    finally:
        link.hold()
        tr, _, qm, qc = rec.arrays(t_run0)
        rec.__exit__(None, None, None)
        link.go_home(1500)
        time.sleep(1.8)
        link.close()
        if stop_emu:
            stop_emu.set()
    if not episodes:
        raise SystemExit("no complete episode logged")
    # command-to-motion latency per joint with real excitation (STATE-rate timeline, host clock)
    lat = []
    if len(tr) > 100:
        for j in range(C.N_JOINTS):
            if np.ptp(qc[:, j]) > np.radians(1.0):
                lat.append(estimate_delay(tr, qc[:, j], qm[:, j]) * 1000)
    meta = {"source": "emulator" if a.emulate else "robot", "emulator_physics": bool(a.emulate and a.physics),
            "policy": a.policy, "task": a.task, "excite": a.excite, "excite_tau_s": a.excite_tau, "seed": a.seed,
            "episodes": len(episodes), "episode_s": a.episode_s, "host": host, "joint_names": names,
            "state_rate_hz": round(len(tr) / max(tr[-1] - tr[0], 1e-6), 1) if len(tr) > 1 else None,
            "tick_late_ms_p95": round(float(np.percentile(ticks_dt, 95) * 1000), 2),
            "cmd_to_motion_latency_ms_median": round(float(np.median(lat)), 1) if lat else None,
            "robot": info, "note": "emulator data is not robot data" if a.emulate else ""}
    path = C.save_run(a.out, episodes, meta, home, lower, upper, scale, dt)
    print(f"wrote {path}: {sum(len(e['obs']) for e in episodes)} ticks; STATE {meta['state_rate_hz']} Hz; "
          f"cmd->motion latency {meta['cmd_to_motion_latency_ms_median']} ms; tick lateness p95 {meta['tick_late_ms_p95']} ms")
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=4210)
    ap.add_argument("--emulate", action="store_true", help="start an in-process emulator (port + 100) instead of a robot")
    ap.add_argument("--physics", action="store_true", help="with --emulate: servos simulated by the MuJoCo twin")
    ap.add_argument("--policy", default="home", help="'home' or an ONNX policy (obs 50 -> action 15)")
    ap.add_argument("--task", default="stand", choices=["stand", "joystick"])
    ap.add_argument("--command", type=float, nargs=3, default=[0.0, 0.0, 0.0], help="vx vy wz for the joystick task")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--episode-s", type=float, default=10.0)
    ap.add_argument("--excite", type=float, default=0.0, help="OU excitation std in action units (0 = pure policy)")
    ap.add_argument("--excite-tau", type=float, default=0.4, help="excitation correlation time, s")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    run(ap.parse_args())


if __name__ == "__main__":
    main()
