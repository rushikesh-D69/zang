"""Goldens for the firmware demo engine (components/demo/demo_engine.c) from its Python mirror (zang_ai/demo.py).

    .venv/bin/python tools/gen_demo_goldens.py     # -> firmware/zang_p4/components/demo/test/demo_goldens.json

Cases: every routine at gain 1.0 and 0.6, played from rest, stopped at the end of a loop pass or when a one-shot
finishes, ticked every 20 ms; plus a mid-routine stop, a restart while playing, and channels -> joints -> channels.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from zang_ai import paths  # noqa: E402
from zang_ai.demo import EV_DONE, Demo, Engine  # noqa: E402
from zang_ai.robot import load_json  # noqa: E402

OUT = os.path.join(os.path.dirname(paths.ROOT), "firmware", "zang_p4", "components", "demo", "test", "demo_goldens.json")
TICK = 20


def run(d, script, t_end):
    """script: {t_ms: ("play", r) | ("stop",) | ("gain", g)}. Returns ticks [t, ev, yaw, sway, bob, [cues]]."""
    e = Engine(d)
    out = []
    for t in range(0, t_end + 1, TICK):
        for cmd in script.get(t, []):
            if cmd[0] == "play":
                e.play(cmd[1], t)
            elif cmd[0] == "stop":
                e.stop(t)
            elif cmd[0] == "gain":
                e.set_gain(cmd[1])
        ev, cues = e.tick(t)
        if ev & EV_DONE:
            e.stop(t)
        out.append([t, ev, *[round(v, 5) for v in e.cur], cues])
    return out


def flat(script):
    """-> [[t_ms, op, arg]] with op 0 play (arg routine), 1 stop, 2 gain (arg = gain)."""
    ops = {"play": 0, "stop": 1, "gain": 2}
    return [[t, ops[c[0]], c[1] if len(c) > 1 else 0] for t in sorted(script) for c in script[t]]


def main():
    rj = load_json("robot.json")
    names = [j["name"] for j in rj["joints"]]
    home = [j["home"] for j in rj["joints"]]
    d = Demo(names, home)
    cases = []
    for rid, r in enumerate(d.routines):
        for g in (1.0, 0.6):
            dur = r["duration_ms"]
            script = {0: [("gain", g), ("play", rid)]}
            if r["loop"]:
                script.setdefault(dur + dur // 2 - (dur // 2) % TICK, []).append(("stop",))  # stop mid second pass
                t_end = dur + dur // 2 + d.stop_ms + 200
            else:
                t_end = dur + d.stop_ms + 200
            cases.append({"name": f"{r['name']}@{g}", "script": flat(script), "ticks": run(d, script, t_end)})
    script = {0: [("play", 4)], 1500: [("play", 1)], 2600: [("stop",)]}
    cases.append({"name": "restart", "script": flat(script), "ticks": run(d, script, 4200)})
    rng = np.random.default_rng(3)
    mapping = []
    for _ in range(12):
        ch = [float(rng.uniform(-40, 40)), float(rng.uniform(-8, 8)), float(rng.uniform(0, 18))]
        q = d.to_q(ch)
        mapping.append({"ch": [round(v, 5) for v in ch], "q": [round(float(v), 6) for v in q],
                        "back": [round(v, 4) for v in d.from_q(q)]})
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump({"tick_ms": TICK, "home": home, "cases": cases, "mapping": mapping}, fh, separators=(",", ":"))
    n = sum(len(c["ticks"]) for c in cases)
    print(f"{len(cases)} cases, {n} ticks, {len(mapping)} mapping checks -> {os.path.relpath(OUT, os.path.dirname(paths.ROOT))}")


if __name__ == "__main__":
    main()
