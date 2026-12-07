"""Validate the ASAP loop on a SYNTHETIC gap: "fake real" data from the sim with a known perturbation.

    rl/.venv/bin/python -m asap.synthetic_gap --out-dir asap/out/synth

1. FAKE REAL: Gymnasium env ZangStand-v0's own code path (zang_rl.gym_env.ZangGymEnv) with the servo kp scaled by
   --kp-scale (default 0.6) and +--extra-latency-ms of command latency (default 16 ms = 8 physics steps of 2 ms, the grid
   nearest to 15 ms), a fixed 6 ms bus read delay, bus noise and quantisation on, no domain randomisation, no pushes. The
   robot is driven by excitation (OU action noise) around the home pose, like collect.py --excite. Only what the real robot
   would log is kept: obs, actions, measured joint angles and the next ones.
2. NOMINAL SIM: AsapSim with the unperturbed servo model and zero latency.
3. train_delta fits the delta on the train episodes; held-out episodes (different from the training ones) measure the
   one-step and 5-step open-loop prediction error with and without the delta, in the TRUE sim (no linearisation).
The numbers it prints are the "before / after" of asap/README.md. It is a synthetic test: the real gap is not known.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time

import numpy as np

from asap import common as C
from zang_rl.config import EnvCfg, PushCfg, RandomizationCfg, ServoCfg
from zang_rl.gym_env import ZangGymEnv


def make_fake_real(path, episodes=40, episode_s=8.0, kp_scale=0.6, extra_latency_ms=16.0, read_delay_ms=6.0,
                   excite=0.3, excite_tau=0.4, noise=True, seed=0, extra=None):
    nominal = ServoCfg.load()
    servo = dataclasses.replace(nominal, kp=nominal.kp * kp_scale, **(extra or {}))
    cfg = EnvCfg(task="stand", nworld=1, episode_s=episode_s, servo=servo, dr=RandomizationCfg(enabled=False),
                 push=PushCfg(enabled=False), init_noise_q=0.02)
    cfg.noise.enabled = noise
    env = ZangGymEnv(cfg=cfg)
    dt = cfg.ctrl_dt
    home, lower, upper, _ = C.robot_table()
    rng = np.random.default_rng(seed)
    lat_sub = int(round(extra_latency_ms / 1000 / env.model.opt.timestep))
    read_sub = int(round(read_delay_ms / 1000 / env.model.opt.timestep))
    gain = cfg.gym_action_gain
    eps, falls = [], 0
    for e in range(episodes):
        env.reset(seed=int(rng.integers(1 << 30)))
        env.lat_sub[0] = lat_sub              # the "unknown" latency of the real servo path
        env.qdelay_sub[0] = read_sub          # fixed bus read delay (the ASAP sim assumes the same)
        exc = C.Excitation(excite, excite_tau, dt, rng)
        obs = env._observe()
        O, A, Q, QC, T = [], [], [], [], []
        for k in range(int(round(episode_s / dt))):
            a_env = np.clip(exc(), -gain, gain)               # env-unit action (target = home + 0.3 * a)
            O.append(obs.copy())
            A.append(a_env.copy())
            Q.append(obs[0:15] + home)                        # what the bus read at this tick
            QC.append(np.full(15, np.nan))
            T.append(k * dt)
            obs, _, term, _, _ = env.step(a_env / gain)
            if term:
                falls += 1
                break
        if len(O) > 10:
            eps.append(dict(obs=np.array(O), action=np.array(A), q_meas=np.array(Q), q_cmd=np.array(QC), t=np.array(T)))
    meta = {"source": "synthetic fake-real", "kp_scale": kp_scale, "extra_latency_ms": lat_sub * env.model.opt.timestep * 1000,
            "read_delay_ms": read_sub * env.model.opt.timestep * 1000, "excite": excite, "noise": noise,
            "episodes": len(eps), "falls": falls, "note": "synthetic: sim with a known perturbation, not robot data"}
    C.save_run(path, eps, meta, home, lower, upper, cfg.action_scale, dt)
    print(f"fake-real run: {len(eps)} episodes, {sum(len(e['obs']) for e in eps)} ticks, {falls} early terminations -> {path}")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=os.path.join(C.RL, "asap", "out", "synth"))
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--episode-s", type=float, default=8.0)
    ap.add_argument("--kp-scale", type=float, default=0.6)
    ap.add_argument("--extra-latency-ms", type=float, default=16.0)
    ap.add_argument("--excite", type=float, default=0.3)
    ap.add_argument("--no-noise", action="store_true")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--horizon", type=int, default=4)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--inner", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nthread", type=int, default=3)
    ap.add_argument("--skip-collect", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    run = os.path.join(a.out_dir, "fake_real.npz")
    if not a.skip_collect:
        t = time.time()
        make_fake_real(run, a.episodes, a.episode_s, a.kp_scale, a.extra_latency_ms, excite=a.excite, noise=not a.no_noise,
                       seed=a.seed)
        print(f"collect {time.time() - t:.0f} s")
    from asap import train_delta
    targs = train_delta.argparse.Namespace(
        runs=[run], out=os.path.join(a.out_dir, "delta.npz"), servo_json=None, latency_ms=0.0, read_delay_ms=6.0,
        horizon=a.horizon, eval_horizon=5, hidden=[64, 64], out_scale=0.5, iters=a.iters, inner=a.inner, batch=a.batch, stride=2,
        lr=3e-3, rho=0.02, lam=1e-3, fd_eps=0.02, val_frac=0.25, nthread=a.nthread, seed=a.seed)
    rep = train_delta.train(targs)
    b, af = rep["before"]["rms_deg"], rep["after"]["rms_deg"]
    print("\nHELD-OUT open-loop prediction error vs the fake real, true sim, RMS deg over 15 joints:")
    print("  step   before   after   reduction")
    for h, (x, y) in enumerate(zip(b, af)):
        print(f"  {h + 1:4d}  {x:7.3f}  {y:6.3f}   {100 * (1 - y / x):5.1f} %")
    print("mean absolute error (deg):", np.round(rep["before"]["mae_deg"], 3).tolist(), "->",
          np.round(rep["after"]["mae_deg"], 3).tolist())


if __name__ == "__main__":
    main()
