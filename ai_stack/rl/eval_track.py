"""Score a policy (or two baselines) on the motion-tracking task with the CPU rsl_rl env: mean tracking terms, fall rate.

    .venv/bin/python eval_track.py --env ZangTrack --clip march --imu on --policy logs/ZangTrack/<run>/policy.onnx
    .venv/bin/python eval_track.py --env ZangWalkRef --imu on --policy zero          # hold the home pose
    .venv/bin/python eval_track.py --env ZangWalkRef --imu on --policy reference     # play the clip's joint targets open loop

--policy: a policy.onnx, `zero` (zero action = home pose) or `reference` (action = (q_ref - home) / action_scale at the
clip phase: the open-loop clip playback through the servo model, a feasibility check of the clip inside the training
env, not a controller you can deploy). Same randomisation, sensor noise and pushes as in training unless --quiet.
Prints the mean per-step value of every reward term (already weighted by its scale and ctrl_dt) over all steps that
did not end an episode, plus the fall rate, the mean episode length and the true tracking errors (joint RMS, deg).
"""
import argparse
import json
import sys

import numpy as np
import torch

from zang_rl import core
from zang_rl.env import ZangEnv
from zang_rl.registry import make


def run(env_id, policy, nworld=16, steps=750, seed=0, quiet=False, **kw):
    cfg, _ = make(env_id, nworld=nworld, nthread=0, **kw)
    if quiet:
        cfg.dr.enabled = cfg.noise.enabled = cfg.push.enabled = False
    env = ZangEnv(cfg, seed=seed)
    zm = env.zm
    sess = None
    if policy not in ("zero", "reference"):
        import onnxruntime as ort
        sess = ort.InferenceSession(policy)
        inp = sess.get_inputs()[0].name
    sums, n, falls, eps, lens, jerr = {}, 0, 0, 0, [], []
    for t in range(steps):
        obs = env.get_observations()["policy"].numpy()
        if policy == "zero":
            act = np.zeros((nworld, 15), np.float32)
        elif policy == "reference":
            ref = core.ref_lookup(np, zm, cfg, env.command, env.phase)
            act = ((ref["q"] - zm.home_q) / cfg.action_scale).astype(np.float32)
        else:
            act = sess.run(None, {inp: obs})[0].astype(np.float32)
        _, rew, done, extras = env.step(torch.as_tensor(act))
        done = done.numpy().astype(bool)
        if "/termination/fall_rate" in extras["log"]:
            k = int(done.sum())
            falls += extras["log"]["/termination/fall_rate"] * k
            eps += k
            lens.append(extras["log"]["/termination/mean_len_s"])
        if not done.all() and t >= 2:
            _, terms, _ = core.rewards(np, zm, cfg, env.sens, np.ones(nworld, bool), env.last_action, env.prev_action,
                                       env.command, env.phase)
            for k, v in terms.items():
                sums[k] = sums.get(k, 0.0) + float(v[~done].sum())
            n += int((~done).sum())
            if cfg.task == "track":
                ref = core.ref_lookup(np, zm, cfg, env.command, env.phase)
                q = env.sens[:, core.q_sensor_slice(zm, "q")]
                jerr.append(float(np.degrees(np.sqrt(np.mean((q - ref["q"])[~done] ** 2)))))
    out = {k: v / max(n, 1) / cfg.ctrl_dt for k, v in sums.items()}      # per-second, scale included
    out["_total_per_s"] = sum(out.values())
    out["_fall_rate"] = falls / max(eps, 1)
    out["_episodes"] = eps
    out["_mean_ep_len_s"] = float(np.mean(lens)) if lens else float(steps * cfg.ctrl_dt)
    out["_joint_rms_err_deg"] = float(np.mean(jerr)) if jerr else None
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="ZangTrack")
    ap.add_argument("--policy", default="zero")
    ap.add_argument("--clip", default=None)
    ap.add_argument("--imu", choices=["on", "off"], default=None)
    ap.add_argument("--nworld", type=int, default=16)
    ap.add_argument("--steps", type=int, default=750)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quiet", action="store_true", help="no randomisation, sensor noise or pushes")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    kw = {}
    if a.imu:
        kw["imu"] = a.imu == "on"
    if a.clip:
        kw["ref_path" if a.clip.endswith(".npz") else "ref_clip"] = a.clip
    r = run(a.env, a.policy, a.nworld, a.steps, a.seed, a.quiet, **kw)
    if a.json:
        print(json.dumps(r))
    else:
        print(f"{a.env} {a.clip or ''} policy={a.policy}")
        for k, v in r.items():
            print(f"  {k:>22s} {v:9.3f}" if isinstance(v, float) else f"  {k:>22s} {v}")
