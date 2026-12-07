"""ASAP-style delta-action model: a small learned correction added to the policy action, so the SIMULATOR behaves like
the REAL robot (ASAP, arXiv 2502.01143). Train it from logged real runs (rl/asap/), then fine-tune policies in sim with
it switched on; the deployed policy runs WITHOUT it on the robot.

CONTRACT (shared by the env code and the ASAP trainer; change only together):
    params = load(path)                          # path to a .npz written by the ASAP trainer, or None -> no-op
    action_used = apply(xp, params, obs, action) # xp = numpy or jax.numpy; obs (B, n_obs) actor observation,
                                                 # action (B, 15) policy action (same units as the env action)
The .npz holds an MLP:  in = concat(obs, action) -> tanh hidden layers -> out (15), plus normalisation:
    keys  W0,b0, W1,b1, ..., Wk,bk   (float32, x @ W + b)
          in_mean (n_in,), in_std (n_in,), out_scale (15,)   delta = out_scale * mlp((x - in_mean) / in_std)
          n_obs (int), meta_json (str: what it was trained on, obs layout, date)
apply() returns action + delta. With params None it returns action unchanged (the default everywhere).
"""
import json

import numpy as np


def load(path):
    if not path:
        return None
    z = np.load(path, allow_pickle=False)
    k = 0
    layers = []
    while f"W{k}" in z:
        layers.append((z[f"W{k}"].astype(np.float32), z[f"b{k}"].astype(np.float32)))
        k += 1
    if not layers:
        raise ValueError(f"{path}: no MLP layers (W0, b0, ...)")
    return {"layers": layers, "in_mean": z["in_mean"].astype(np.float32), "in_std": z["in_std"].astype(np.float32),
            "out_scale": z["out_scale"].astype(np.float32), "n_obs": int(z["n_obs"]),
            "meta": json.loads(str(z["meta_json"])) if "meta_json" in z else {}}


def apply(xp, params, obs, action):
    if params is None:
        return action
    x = xp.concatenate([obs, action], axis=-1)
    x = (x - params["in_mean"]) / params["in_std"]
    n = len(params["layers"])
    for i, (W, b) in enumerate(params["layers"]):
        x = x @ W + b
        if i < n - 1:
            x = xp.tanh(x)
    return action + params["out_scale"] * x
