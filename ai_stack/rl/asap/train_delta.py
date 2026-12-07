"""ASAP step 2: fit the delta-action MLP so that  sim(state, action + delta(obs, action))  matches the REAL next state.

    rl/.venv/bin/python -m asap.train_delta --runs asap/runs/robot_001.npz asap/runs/robot_002.npz --out asap/delta.npz

Model (the contract in zang_rl/delta_action.py):  delta = out_scale * MLP((concat(obs, action) - in_mean) / in_std),
tanh hidden layers, 15 outputs, written as W0,b0,...,in_mean,in_std,out_scale,n_obs,meta_json. After saving, the script
loads the file with delta_action.load / apply and checks them against the torch forward pass (they agree to float32 rounding).

How the fit works. MuJoCo is not differentiable, so the network is trained by Gauss-Newton on finite-difference sensitivities:
  repeat:  pick a minibatch of logged windows (H consecutive control steps, default 4)
           delta_w = net(obs, action) for every step of the window                      (current network)
           f_w, J_w = sim rollout from the logged joint state with action + delta, and d f / d(actions)  (asap/sim.py)
           minimise  | f_w + J_w (delta' - delta_w) - q_real |^2  +  rho | delta' - delta_w |^2  +  lam | delta' |^2
           over the network weights (Adam), delta' = net_weights(obs, action)
  then evaluate the TRUE sim (no linearisation) on held-out episodes and keep the best network.
The sim starts every window from the logged JOINT state only (v0.0.1 has no IMU: the base is placed standing, see sim.py).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from asap import common as C
from asap.sim import AsapSim
from zang_rl import delta_action

DEG = 180.0 / np.pi


def load_runs(paths):
    runs = [C.load_run(p) for p in paths]
    r0 = runs[0]
    keys = ("obs", "action", "q_meas", "q_next", "q_cmd", "t")
    out = {k: np.concatenate([r[k] for r in runs], 0) for k in keys}
    off = np.cumsum([0] + [int(r["episode"].max()) + 1 for r in runs[:-1]])
    out["episode"] = np.concatenate([r["episode"] + o for r, o in zip(runs, off)])
    for k in ("home_q", "lower", "upper", "action_scale", "ctrl_dt"):
        out[k] = r0[k]
    out["meta"] = [r["meta"] for r in runs]
    return out


class Windows:
    """All windows of H steps of a run set, with everything the sim and the network need."""

    def __init__(self, run, sim, H, idx):
        self.H = H
        self.idx = idx
        W = len(idx)
        ar = idx[:, None] + np.arange(H)[None]
        self.obs = run["obs"][ar]                                  # (W, H, 50)
        self.action = run["action"][ar]                            # (W, H, 15)
        self.y = run["q_next"][ar]                                 # (W, H, 15)
        home = run["home_q"]
        lo, hi = run["lower"], run["upper"]
        self.target_prev = C.action_to_target(run["action"][idx - 1], home, lo, hi, run["action_scale"])
        q0 = run["q_meas"][idx]
        dq0 = run["obs"][idx, 15:30]                               # dq block of the observation (rad/s)
        self.states = sim.init_states(q0, dq0)
        self.x = np.concatenate([self.obs, self.action], -1).astype(np.float32)   # (W, H, n_in)
        self.n = W


class DeltaNet(torch.nn.Module):
    def __init__(self, n_in, hidden, n_out, in_mean, in_std, out_scale):
        super().__init__()
        dims = [n_in, *hidden, n_out]
        self.layers = torch.nn.ModuleList(torch.nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.register_buffer("in_mean", torch.as_tensor(in_mean, dtype=torch.float32))
        self.register_buffer("in_std", torch.as_tensor(in_std, dtype=torch.float32))
        self.register_buffer("out_scale", torch.as_tensor(out_scale, dtype=torch.float32))
        with torch.no_grad():
            self.layers[-1].weight.mul_(0.01)
            self.layers[-1].bias.zero_()

    def forward(self, x):
        x = (x - self.in_mean) / self.in_std
        for i, l in enumerate(self.layers):
            x = l(x)
            if i < len(self.layers) - 1:
                x = torch.tanh(x)
        return self.out_scale * x


def net_delta(net, x):
    """x (W, H, n_in) numpy -> delta (W, H, 15) numpy (float64)."""
    with torch.no_grad():
        return net(torch.as_tensor(x.reshape(-1, x.shape[-1]))).numpy().astype(np.float64).reshape(x.shape[0], x.shape[1], -1)


def evaluate(sim, win, net, horizon=None):
    """True-sim open-loop prediction error vs the real next states, without and with the delta. -> dict of deg arrays (H,)."""
    H = horizon or win.H
    res = {}
    for name, use in (("no_delta", False), ("delta", True)):
        d = net_delta(net, win.x[:, :H]) if use else 0.0
        f = sim.predict(win.states, win.target_prev, win.action[:, :H] + d)
        e = (f - win.y[:, :H]) * DEG
        ok = np.isfinite(e).all(-1)
        res[name] = {"rms_deg": [float(np.sqrt(np.mean(e[:, h][ok[:, h]] ** 2))) for h in range(H)],
                     "mae_deg": [float(np.mean(np.abs(e[:, h][ok[:, h]]))) for h in range(H)]}
    return res


def export_npz(net, path, n_obs, meta):
    """Write the delta_action contract and verify load/apply against torch."""
    arrs = {}
    for i, l in enumerate(net.layers):
        arrs[f"W{i}"] = l.weight.detach().numpy().T.astype(np.float32).copy()     # x @ W + b
        arrs[f"b{i}"] = l.bias.detach().numpy().astype(np.float32).copy()
    np.savez(path, **arrs, in_mean=net.in_mean.numpy().astype(np.float32), in_std=net.in_std.numpy().astype(np.float32),
             out_scale=net.out_scale.numpy().astype(np.float32), n_obs=np.int64(n_obs), meta_json=np.array(json.dumps(meta)))
    return path


def check_contract(net, path, n_obs, n_test=256, seed=0):
    """delta_action.load/apply (numpy, and jax if installed) vs the torch forward pass. -> max abs difference."""
    rng = np.random.default_rng(seed)
    p = delta_action.load(path)
    obs = rng.normal(size=(n_test, n_obs)).astype(np.float32) * p["in_std"][:n_obs] + p["in_mean"][:n_obs]
    act = rng.normal(size=(n_test, 15)).astype(np.float32)
    with torch.no_grad():
        t = net(torch.as_tensor(np.concatenate([obs, act], -1))).numpy() + act
    out = {"numpy": float(np.abs(delta_action.apply(np, p, obs, act) - t).max())}
    try:
        import jax.numpy as jnp
        out["jax"] = float(np.abs(np.asarray(delta_action.apply(jnp, p, jnp.asarray(obs), jnp.asarray(act))) - t).max())
    except Exception as e:  # jax optional
        out["jax"] = f"skipped ({type(e).__name__})"
    out["identity_when_None"] = bool(delta_action.apply(np, None, obs, act) is act)
    return out


def split_episodes(run, val_frac, seed):
    eps = np.unique(run["episode"])
    rng = np.random.default_rng(seed)
    rng.shuffle(eps)
    nval = max(1, int(round(len(eps) * val_frac)))
    return set(eps[:nval].tolist()), set(eps[nval:].tolist())


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    run = load_runs(args.runs)
    from zang_rl.config import ServoCfg
    servo = ServoCfg.load(args.servo_json) if args.servo_json else ServoCfg.load()
    sim = AsapSim(servo, latency_s=args.latency_ms / 1000, read_delay_s=args.read_delay_ms / 1000, nthread=args.nthread,
                  ctrl_dt=float(run["ctrl_dt"]), action_scale=float(run["action_scale"]))
    assert np.allclose(sim.zm.home_q, run["home_q"], atol=1e-6), "robot.json home != MJCF home keyframe"
    n_obs = run["obs"].shape[1]
    val_eps, train_eps = split_episodes(run, args.val_frac, args.seed)
    H = args.horizon
    allw = C.make_windows(run, max(H, args.eval_horizon))
    in_tr = np.array([run["episode"][i] in train_eps for i in allw])
    tr_idx, va_idx = allw[in_tr][::args.stride], allw[~in_tr][::args.stride]
    print(f"{len(run['obs'])} ticks, {len(train_eps)} train / {len(val_eps)} held-out episodes, "
          f"{len(tr_idx)} train / {len(va_idx)} held-out windows (H_train={H}, H_eval={args.eval_horizon})")
    tw = Windows(run, sim, H, tr_idx)
    vw = Windows(run, sim, args.eval_horizon, va_idx)
    x_all = np.concatenate([run["obs"], run["action"]], -1)
    in_mean = x_all.mean(0)
    in_std = x_all.std(0)
    in_std = np.where(in_std < 1e-6, 1.0, np.maximum(in_std, 1e-3))
    net = DeltaNet(n_obs + 15, args.hidden, 15, in_mean, in_std, np.full(15, args.out_scale))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)

    base = evaluate(sim, vw, net)       # untrained net == no delta (last layer ~ 0)
    hist = [{"iter": 0, "heldout": base["delta"], "no_delta": base["no_delta"]}]
    best, best_state = float(np.mean(base["no_delta"]["rms_deg"])), {k: v.clone() for k, v in net.state_dict().items()}
    print(f"held-out RMS (deg) per step, no delta: {np.round(base['no_delta']['rms_deg'], 3).tolist()}")
    for it in range(1, args.iters + 1):
        sel = rng.choice(tw.n, size=min(args.batch, tw.n), replace=False)
        d0 = net_delta(net, tw.x[sel])
        f0, J = sim.jacobian(tw.states[sel], tw.target_prev[sel], tw.action[sel] + d0, eps=args.fd_eps)
        y = tw.y[sel]
        Jt = torch.as_tensor(J.reshape(len(sel), H * 15, H * 15) * DEG)                  # deg per action unit
        r0 = torch.as_tensor(((f0 - y) * DEG).reshape(len(sel), H * 15))
        x = torch.as_tensor(tw.x[sel])
        d0t = torch.as_tensor(d0.reshape(len(sel), H * 15), dtype=torch.float32)
        ok = torch.isfinite(r0).all(-1)
        for _ in range(args.inner):
            dn = net(x.reshape(-1, x.shape[-1])).reshape(len(sel), H * 15)
            step = dn - d0t
            pred = r0.float() + torch.einsum("bij,bj->bi", Jt.float(), step)
            loss = (pred[ok] ** 2).mean() + args.rho * (step[ok] ** 2).mean() + args.lam * (dn[ok] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        ev = evaluate(sim, vw, net)
        hist.append({"iter": it, "train_loss": float(loss), "heldout": ev["delta"], "no_delta": ev["no_delta"]})
        r1 = ev["delta"]["rms_deg"]
        print(f"iter {it:2d}  lin-loss {float(loss):7.4f}  held-out RMS deg per step {np.round(r1, 3).tolist()}  "
              f"({time.time() - t0:.0f} s)")
        score = float(np.mean(r1))
        if score < best:
            best = score
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    final = evaluate(sim, vw, net)
    meta = {"trained_on": [os.path.basename(p) for p in args.runs], "obs_layout": "obs.py IMU-free (50): q-home, dq, "
            "last_action, command, phase", "n_obs": n_obs, "horizon_train": H, "hidden": list(args.hidden),
            "out_scale": args.out_scale, "iters": args.iters, "servo": servo.__dict__ if hasattr(servo, "__dict__") else {},
            "latency_ms": args.latency_ms, "read_delay_ms": args.read_delay_ms, "date": time.strftime("%Y-%m-%d"),
            "sources": [m.get("source") for m in run["meta"]],
            "heldout_rms_deg_no_delta": final["no_delta"]["rms_deg"], "heldout_rms_deg_delta": final["delta"]["rms_deg"]}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    export_npz(net, args.out, n_obs, meta)
    chk = check_contract(net, args.out, n_obs)
    print("contract check (max |delta_action.apply - torch|):", chk)
    rep = {"before": final["no_delta"], "after": final["delta"], "history": hist, "contract_check": chk,
           "windows": {"train": int(tw.n), "heldout": int(vw.n)}, "args": {k: v for k, v in vars(args).items()}}
    with open(os.path.splitext(args.out)[0] + "_report.json", "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print("held-out RMS deg per step: no delta", np.round(final["no_delta"]["rms_deg"], 3).tolist(),
          " with delta", np.round(final["delta"]["rms_deg"], 3).tolist())
    print(f"wrote {args.out}")
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--servo-json", default=None, help="servo model of the SIM (default assets/servo_ds_r003g.json)")
    ap.add_argument("--latency-ms", type=float, default=0.0, help="sim command latency (the DR range centre if unsure)")
    ap.add_argument("--read-delay-ms", type=float, default=6.0, help="bus read delay assumed for q_meas")
    ap.add_argument("--horizon", type=int, default=4, help="control steps per training window")
    ap.add_argument("--eval-horizon", type=int, default=5)
    ap.add_argument("--hidden", type=int, nargs="+", default=[64, 64])
    ap.add_argument("--out-scale", type=float, default=0.5, help="max |delta| in action units (tanh output * out_scale)")
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--inner", type=int, default=60)
    ap.add_argument("--batch", type=int, default=400)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--rho", type=float, default=0.02)
    ap.add_argument("--lam", type=float, default=1e-3)
    ap.add_argument("--fd-eps", type=float, default=0.02)
    ap.add_argument("--val-frac", type=float, default=0.25)
    ap.add_argument("--nthread", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    train(ap.parse_args())


if __name__ == "__main__":
    main()
