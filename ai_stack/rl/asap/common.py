"""Shared pieces of the ASAP loop: the run-log format and the actor-observation / action-to-target maths that
collect.py (robot or emulator) and the synthetic generator use. The maths is the one in zang_rl (obs.py, core.py), written
here with plain numpy so a robot-side run needs only robot.json, not the MuJoCo model.

RUN LOG (.npz, one file = several episodes; all arrays share the first axis T = control steps):
  obs        (T, 50)  actor observation exactly as the policy saw it (obs.py layout, IMU-free: q-home, dq, last_action, cmd, phase)
  action     (T, 15)  policy action sent (BEFORE any delta; the robot runs without the delta), env units
  q_meas     (T, 15)  measured joint angles at this control tick, rad (what the bus read)
  q_next     (T, 15)  measured joint angles at the NEXT tick (NaN on the last tick of an episode)
  q_cmd      (T, 15)  firmware q_cmd at this tick (after its limiter), rad (NaN if not available)
  t          (T,)     seconds since the start of the run (robot clock when available, else host)
  episode    (T,)     int episode id
  home_q (15,), action_scale, ctrl_dt, lower (15,), upper (15,), meta_json (str)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
AI = os.path.dirname(RL)
for p in (RL, AI):
    if p not in sys.path:
        sys.path.insert(0, p)

from zang_rl import obs as O  # noqa: E402
from zang_rl.config import EnvCfg  # noqa: E402

N_JOINTS = O.N_JOINTS


def robot_table():
    with open(os.path.join(AI, "config", "robot.json")) as fh:
        j = json.load(fh)["joints"]
    return (np.array([x["home"] for x in j]), np.array([x["lower"] for x in j]), np.array([x["upper"] for x in j]),
            [x["name"] for x in j])


def action_to_target(action, home, lower, upper, action_scale):
    """core.action_to_target in numpy: clip(home + scale * clip(a, -10, 10), lower, upper)."""
    return np.clip(home + action_scale * np.clip(action, -10.0, 10.0), lower, upper)


def build_obs(q, q_prev, last_action, command, phase, home, ctrl_dt, task="stand"):
    """The 50-value IMU-free actor observation from two successive bus reads (q, q_prev in rad)."""
    q_rel = np.asarray(q) - home
    dq = (np.asarray(q) - np.asarray(q_prev)) / ctrl_dt
    if task == "stand":
        cmd, ph = np.zeros(3), np.zeros(2)
    else:
        moving = float(np.linalg.norm(command) > 1e-6)
        cmd, ph = np.asarray(command, float), np.array([np.sin(phase), np.cos(phase)]) * moving
    return O.build_actor_obs(q_rel, dq, last_action, cmd, ph).astype(np.float32)


def advance_phase(phase, ctrl_dt, gait_period_s):
    return (phase + 2 * np.pi * ctrl_dt / gait_period_s) % (2 * np.pi)


class Excitation:
    """Smooth random action offsets (Ornstein-Uhlenbeck, per joint) added to the policy action for identification.
    amp is the stationary std in action units (0.3 rad per unit): amp 0.5 -> targets move about +-0.15 rad."""

    def __init__(self, amp, tau_s, ctrl_dt, rng, n=N_JOINTS):
        self.amp, self.rng, self.n = amp, rng, n
        self.a = float(np.exp(-ctrl_dt / max(tau_s, 1e-3)))
        self.x = np.zeros(n)

    def __call__(self):
        if self.amp <= 0:
            return np.zeros(self.n)
        self.x = self.a * self.x + np.sqrt(1 - self.a ** 2) * self.rng.normal(size=self.n)
        return self.amp * self.x


def save_run(path, episodes, meta, home, lower, upper, action_scale, ctrl_dt):
    """episodes: list of dicts with obs, action, q_meas, q_cmd, t (arrays over the episode's ticks)."""
    cat = lambda k: np.concatenate([e[k] for e in episodes], 0)
    q_meas = cat("q_meas")
    q_next, ep = [], []
    for i, e in enumerate(episodes):
        n = len(e["q_meas"])
        qn = np.full((n, N_JOINTS), np.nan)
        qn[:-1] = e["q_meas"][1:]
        q_next.append(qn)
        ep.append(np.full(n, i))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, obs=cat("obs").astype(np.float32), action=cat("action"), q_meas=q_meas,
                        q_next=np.concatenate(q_next, 0), q_cmd=cat("q_cmd"), t=cat("t"), episode=np.concatenate(ep),
                        home_q=home, lower=lower, upper=upper, action_scale=action_scale, ctrl_dt=ctrl_dt,
                        meta_json=json.dumps(meta))
    return path


def load_run(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files if k != "meta_json"}
    d["meta"] = json.loads(str(z["meta_json"]))
    d["action_scale"], d["ctrl_dt"] = float(d["action_scale"]), float(d["ctrl_dt"])
    return d


def make_windows(run, horizon):
    """Indices of windows of `horizon` consecutive control steps inside one episode, with a real next state at each step.
    -> idx (W,) first tick of each window. Needs ticks t..t+H-1 with q_next valid and t-1 in the same episode (for target_prev)."""
    ep, qn = run["episode"], run["q_next"]
    T = len(ep)
    ok = []
    for t in range(1, T - horizon + 1):
        if ep[t - 1] == ep[t] == ep[t + horizon - 1] and not np.isnan(qn[t:t + horizon]).any():
            ok.append(t)
    return np.array(ok, int)
