"""Regenerate the pelvis-bob table of config/demo.json from the analytic leg IK (IK/zang_ik.py).

    .venv/bin/python tools/demo_bob_table.py           # rewrite bob_table.rows in place
    .venv/bin/python tools/demo_bob_table.py --check   # exit 1 if the table differs from the IK by > 0.0005 rad

Row k = pelvis lowered by k * step_mm with both soles fixed under it (flat, no roll): [hip_pitch, knee_pitch] deltas
from home, averaged over both legs (they differ by < 0.001 rad because the CAD is not perfectly mirrored).
"""
import argparse
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "IK"))
from zang_ik import HOME, Zang  # noqa: E402

DEMO = os.path.join(ROOT, "config", "demo.json")


def table(n_rows, step_mm):
    z = Zang()
    F = z.fk(dict(HOME))
    pel_inv = np.linalg.inv(F["pelvis"])
    rows = []
    for k in range(n_rows):
        dh, dk = [], []
        for side in ("left", "right"):
            sole = (pel_inv @ np.r_[z.sole_pos(F, side), 1.0])[:3]
            sole[2] += k * step_mm / 1000.0  # pelvis down = sole closer to the pelvis
            q = z.leg_ik(side, sole, 0.0)
            dh.append(q[f"{side}_hip_pitch"] - HOME[f"{side}_hip_pitch"])
            dk.append(q[f"{side}_knee_pitch"] - HOME[f"{side}_knee_pitch"])
        rows.append([round(float(np.mean(dh)), 6), round(float(np.mean(dk)), 6)])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = open(DEMO, encoding="utf-8").read()
    cfg = json.loads(text)
    bt = cfg["bob_table"]
    n = int(round(cfg["channels"]["bob"]["max"] / bt["step_mm"])) + 3  # a little headroom past the clamp
    rows = table(n, bt["step_mm"])
    if a.check:
        old = np.array(bt["rows"])
        ok = old.shape == (n, 2) and np.abs(old - np.array(rows)).max() <= 5e-4
        print("bob table", "up to date" if ok else "STALE: run tools/demo_bob_table.py")
        sys.exit(0 if ok else 1)
    # rewrite only the rows line, keep the hand-formatted file
    new = '"rows": [' + ", ".join(f"[{h}, {k}]" for h, k in rows) + "]"
    text2, nsub = re.subn(r'"rows": \[\[.*?\]\]', new, text, count=1, flags=re.S)
    assert nsub == 1, "rows line not found"
    json.loads(text2)
    with open(DEMO, "w", encoding="utf-8") as fh:
        fh.write(text2)
    print(f"bob table: {n} rows, {rows[-1]} at {(n - 1) * bt['step_mm']:.0f} mm")


if __name__ == "__main__":
    main()
