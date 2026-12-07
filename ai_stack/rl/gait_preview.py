"""Print a reference gait as the studio's replay JSON (the same format as replay_policy.py), no policy needed.

    .venv/bin/python gait_preview.py --gait walk --vx 0.05 --seconds 10 --json
    .venv/bin/python gait_preview.py --gait turn --wz 0.08 --seconds 12 --json --rollout     # + open-loop MuJoCo
    .venv/bin/python gait_preview.py --gait side --vy -0.04 --rollout sim2sim --json         # the other physics set

--gait march|walk|side|turn. Velocities are the nominal body velocity the step sizes come from: vx (m/s, walk), vy (m/s, side),
wz (rad/s, turn; |wz| <= 0.08, the honest open-loop limit, see README "Gaits"). `walk` also accepts vy and wz for combined
commands (the gait is shrunk until every foot target and the servo speed cap are feasible; `metrics.scale` says by how much).

--start stand (default): one shot from standing, with a half step in, full steps, a half step and a closing step out.
--start cycle: the steady gait cycle looped (what ZangTrack / ZangWalkRef track), starting mid-gait.

Output keys, as in replay_policy.py: fps, q (n x 15 servo angles, wire order), base (n x 7: x y z qw qx qy qz), tilt (deg,
per step), pushes (always []), fell_at (s or null), metrics, plus run/note/config/task/imu/push for the studio. By default q and
base are the REFERENCE (what a perfect controller would show) and metrics are its feasibility numbers (ZMP margin, joint speed
against the robot.json limits, foot clearance). With --rollout the reference is played OPEN LOOP through the servo command path
in CPU MuJoCo and q/base/tilt/fell_at/metrics are the measured rollout (the reference is then under "ref": {q, base}).
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def build(a):
    from zang_rl import gaits as g
    scale = 1.0
    kw = dict(step_period=a.step_period, lift=a.lift, sway=a.sway)
    if a.gait == "march":
        p = g.named_params("march", **kw)
    elif a.gait == "walk":
        if a.vy or a.wz:
            p = g.params_from_command(a.vx, a.vy, a.wz, name="walk", **kw)
        else:
            p = g.named_params("walk", vx=a.vx, **kw)
    elif a.gait == "side":
        p = g.named_params("side", vy=a.vy or 0.04, **kw)
    else:
        p = g.named_params("turn", wz=a.wz or 0.08, **kw)
    if abs(p.turn / p.step_period) > g.WZ_MAX + 1e-9:
        raise SystemExit(f"|wz| = {abs(p.turn / p.step_period):.3f} rad/s is above the {g.WZ_MAX} rad/s the robot can turn open loop")
    if a.start == "cycle":
        clip = g.make_clip(p)
    else:
        n_steps = max(1, int(round((a.seconds - 1.0) / p.step_period)) - 3)
        clip = g.make_clip(p, loop=False, n_steps=n_steps)
    return g, clip, scale


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gait", required=True, choices=["march", "walk", "side", "turn"])
    ap.add_argument("--vx", type=float, default=0.05)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--wz", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--start", choices=["stand", "cycle"], default="stand")
    ap.add_argument("--step-period", type=float, default=0.36)
    ap.add_argument("--lift", type=float, default=0.015)
    ap.add_argument("--sway", type=float, default=0.6)
    ap.add_argument("--rollout", nargs="?", const="train", default=None, choices=["train", "sim2sim"],
                    help="also play it open loop in CPU MuJoCo (physics set: train = 2 ms implicitfast feet-only, sim2sim = 1 ms RK4 all contacts)")
    ap.add_argument("--json", action="store_true", help="print only the JSON (otherwise a short summary first)")
    a = ap.parse_args()
    g, clip, scale = build(a)
    n = int(round(a.seconds * clip.fps))
    ref_json = g.clip_json(clip, a.seconds)
    if len(ref_json["q"]) < n:                                 # a one-shot clip shorter than --seconds: hold the last pose
        pad = n - len(ref_json["q"])
        ref_json["q"] += [ref_json["q"][-1]] * pad
        ref_json["base"] += [ref_json["base"][-1]] * pad
    feas = g.check_clip(clip) if clip.info.get("_plan") else {}
    out = dict(fps=clip.fps, run=f"gait:{a.gait}", note=f"reference gait {clip.params['name']}, start={a.start}", config="reference",
               task="gait", imu=False, q=ref_json["q"], base=ref_json["base"], tilt=[0.0] * len(ref_json["q"]), pushes=[],
               fell_at=None, push=0.0)
    metrics = dict(vx=clip.params["stride"] / clip.params["step_period"], vy=clip.params["side"] / clip.params["step_period"],
                   wz=clip.params["turn"] / clip.params["step_period"], step_period=clip.params["step_period"],
                   cycle_s=2 * clip.params["step_period"], **{k: v for k, v in feas.items() if k not in ("cmd",)})
    if a.rollout:
        o = g.play_open_loop(clip, seconds=a.seconds, config=a.rollout, record=True, rsi=a.start == "cycle")
        rec = o.pop("_rec")
        q, base, tilt = np.array(rec["q"]), np.array(rec["base"]), np.array(rec["tilt"])
        out.update(config=f"open-loop {a.rollout}", note=f"open-loop rollout of gait {clip.params['name']} in CPU MuJoCo ({a.rollout})",
                   q=np.round(q, 5).tolist(), base=np.round(base, 5).tolist(), tilt=np.round(tilt, 2).tolist(),
                   fell_at=rec["fell_at"], ref={"q": ref_json["q"], "base": ref_json["base"]})
        metrics.update({f"openloop_{k}": v for k, v in o.items()})
    out["metrics"] = {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in metrics.items()}
    if not a.json:
        m = out["metrics"]
        print(f"gait {a.gait}: cycle {m['cycle_s']:.2f} s, command vx {m['vx']:.3f} vy {m['vy']:.3f} wz {m['wz']:.3f}; "
              f"ZMP margin {m.get('zmp_margin_min_mm', float('nan')):.0f} mm, leg joint speed max {m.get('leg_speed_max', float('nan')):.1f} rad/s",
              file=sys.stderr)
        if a.rollout:
            print(f"open loop ({a.rollout}): fell={m['openloop_fell']} tilt_max={m['openloop_tilt_max_deg']:.1f} deg "
                  f"slip={m['openloop_slip_mean_mm_s']:.0f} mm/s drift={m['openloop_drift_err_xy_mm']} mm "
                  f"vel ref/sim={m['openloop_ref_vel']}/{m['openloop_sim_vel']}", file=sys.stderr)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
