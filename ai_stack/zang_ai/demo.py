"""Demo build: torso + pelvis routines, voice cues and the channel <-> joint mapping (config/demo.json).

The same engine runs on the robot (firmware/zang_p4/components/demo/demo_engine.c). This is its Python mirror, line
for line: the studio previews routines with it, the emulator plays them, and tools/gen_demo_goldens.py writes the
goldens the C port is tested against. Change both together.

Channels (human units): yaw deg (+ = robot's left), sway deg of hip roll (+ = weight onto the left foot), bob mm of
crouch. Arms never move; legs move only through sway and bob.
"""
import json
import math

import numpy as np

from . import paths

CHANNELS = ("yaw", "sway", "bob")
IDLE, PLAY, HOLD, STOPPING = range(4)
EV_DONE, EV_STOPPED = 1, 2


def load():
    with open(paths.config("demo.json"), encoding="utf-8") as fh:
        return json.load(fh)


def calib_limits(cfg, names):
    """Demo-only position windows (demo.json "calibration") as model-angle limits (lower, upper), rad, in joint order."""
    lo, hi = np.zeros(len(names)), np.zeros(len(names))
    for i, n in enumerate(names):
        c = cfg["calibration"]["joints"][n]
        a, b = (c["sign"] * math.radians(c[k] - c["s0"]) for k in ("min", "max"))
        lo[i], hi[i] = min(a, b), max(a, b)
    return lo, hi


def smoothstep(u):
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return u * u * (3.0 - 2.0 * u)


class Demo:
    """Routines + mapping bound to the joint table (names -> robot.json indices)."""

    def __init__(self, joint_names, home, cfg=None):
        self.cfg = cfg or load()
        self.idx = {n: i for i, n in enumerate(joint_names)}
        self.home = np.asarray(home, float)
        ch = self.cfg["channels"]
        self.lo = np.array([ch[c]["min"] for c in CHANNELS], float)
        self.hi = np.array([ch[c]["max"] for c in CHANNELS], float)
        self.routines = self.cfg["routines"]
        self.lines = self.cfg["lines"]
        self.line_idx = {ln["name"]: i for i, ln in enumerate(self.lines)}
        self.styles = self.cfg["styles"]
        bt = self.cfg["bob_table"]
        self.bob_step = float(bt["step_mm"])
        self.bob_rows = np.asarray(bt["rows"], float)
        m = self.cfg["mapping"]
        self.yaw_map = [(self.idx[j], float(s)) for j, s in m["yaw"]]
        self.sway_map = [(self.idx[j], float(s)) for j, s in m["sway"]]
        self.bob_joints = [self.idx[j] for j in m["bob"]]
        tm = self.cfg["timing"]
        self.blend_in_ms, self.stop_ms, self.tick_ms = tm["blend_in_ms"], tm["stop_ms"], tm["tick_ms"]

    def routine_id(self, name_or_id):
        if isinstance(name_or_id, int):
            return name_or_id
        return [r["name"] for r in self.routines].index(name_or_id)

    # ---- one routine ---------------------------------------------------------------------------------
    def eval(self, r, t_ms):
        """Raw channels at routine-local time t_ms (int): keys smoothstep + osc (before gain and clamp)."""
        keys = r["keys"]
        if t_ms <= keys[0][0] or len(keys) == 1:
            out = list(map(float, keys[0][1:]))
        elif t_ms >= keys[-1][0]:
            out = list(map(float, keys[-1][1:]))
        else:
            i = 0
            while i + 1 < len(keys) and keys[i + 1][0] <= t_ms:
                i += 1
            u = (t_ms - keys[i][0]) / (keys[i + 1][0] - keys[i][0])
            s = smoothstep(u)
            out = [keys[i][1 + c] + (keys[i + 1][1 + c] - keys[i][1 + c]) * s for c in range(3)]
        for ch, amp, period, phase in r["osc"]:
            ph = (t_ms % period) / period + phase
            out[CHANNELS.index(ch)] += amp * math.sin(2 * math.pi * ph)
        return out

    def apply(self, gain, raw):
        return [min(max(v * gain, self.lo[c]), self.hi[c]) for c, v in enumerate(raw)]

    # ---- channels <-> joints ------------------------------------------------------------------------------
    def bob_lookup(self, mm):
        x = mm / self.bob_step
        if x <= 0:
            return 0.0, 0.0
        i = int(x)
        rows = self.bob_rows
        if i >= len(rows) - 1:
            return float(rows[-1, 0]), float(rows[-1, 1])
        f = x - i
        return tuple(float(rows[i, k] + (rows[i + 1, k] - rows[i, k]) * f) for k in range(2))

    def to_q(self, ch):
        """Channels (yaw, sway, bob) -> model q (n,) radians."""
        q = self.home.copy()
        for j, s in self.yaw_map:
            q[j] += s * math.radians(ch[0])
        for j, s in self.sway_map:
            q[j] += s * math.radians(ch[1])
        hip, knee = self.bob_lookup(ch[2])
        q[self.bob_joints[0]] += hip
        q[self.bob_joints[1]] += knee
        q[self.bob_joints[2]] += hip
        q[self.bob_joints[3]] += knee
        return q

    def from_q(self, q):
        (jy, sy), (js, ss) = self.yaw_map[0], self.sway_map[0]
        yaw = math.degrees((q[jy] - self.home[jy]) / sy)
        sway = math.degrees((q[js] - self.home[js]) / ss)
        b0, b2 = self.bob_joints[0], self.bob_joints[2]
        d = 0.5 * ((q[b0] - self.home[b0]) + (q[b2] - self.home[b2]))
        mm, rows = 0.0, self.bob_rows[:, 0]
        if d < 0:
            i = 0
            while i + 1 < len(rows) and rows[i + 1] > d:
                i += 1
            mm = (len(rows) - 1) * self.bob_step if i + 1 >= len(rows) else (i + (d - rows[i]) / (rows[i + 1] - rows[i])) * self.bob_step
        return [yaw, sway, mm]

    # ---- offline: a whole routine as a trajectory (studio preview, tests) ---------------------------------------
    def trajectory(self, routine, gain=1.0, loops=1, fps=50, start=(0.0, 0.0, 0.0)):
        """Play a routine through the engine from `start` channels: (t s, Q rad (N, 15), CH (N, 3), cues [(t s, line)]).
        A one-shot routine is followed by the ease home; a loop plays `loops` passes then eases home."""
        e = Engine(self)
        e.cur = list(start)
        e.set_gain(gain)
        rid = self.routine_id(routine)
        e.play(rid, 0)
        r = self.routines[rid]
        loop_end = r["duration_ms"] * loops if r["loop"] else None
        dt = int(round(1000 / fps))
        T, CH, cues, t = [], [], [], 0
        while True:
            if loop_end is not None and t >= loop_end and e.mode == PLAY:
                e.stop(t)
            ev, fired = e.tick(t)
            if ev & EV_DONE:
                e.stop(t)
            cues += [(t / 1000.0, self.lines[i]["name"]) for i in fired]
            T.append(t / 1000.0)
            CH.append(list(e.cur))
            if e.mode == IDLE:
                break
            t += dt
        CH = np.asarray(CH)
        Q = np.array([self.to_q(c) for c in CH])
        return np.asarray(T), Q, CH, cues


class Engine:
    """Mirror of demo_engine_t / demo_engine_tick (firmware)."""

    def __init__(self, demo):
        self.d = demo
        self.mode, self.routine, self.t0 = IDLE, -1, 0
        self.frm = [0.0, 0.0, 0.0]
        self.cur = [0.0, 0.0, 0.0]
        self.gain = 1.0
        self.last_local = -1

    def play(self, r, now):
        if not 0 <= r < len(self.d.routines):
            return False
        self.frm = list(self.cur)
        self.routine, self.mode, self.t0, self.last_local = r, PLAY, now, -1
        return True

    def stop(self, now):
        if self.mode in (IDLE, STOPPING):
            return
        self.frm = list(self.cur)
        self.mode, self.t0 = STOPPING, now

    def set_gain(self, g):
        self.gain = min(max(float(g), 0.0), 1.0)

    def _fire(self, r, lo, hi, out):
        for t, name in r["cues"]:
            if lo < t <= hi and len(out) < 4:
                out.append(self.d.line_idx[name])

    def tick(self, now):
        """-> (event bits, [cue line ids]). Updates self.cur."""
        ev, cues = 0, []
        t = max(0, now - self.t0)
        if self.mode == STOPPING:
            k = 1.0 - smoothstep(t / self.d.stop_ms)
            self.cur = [f * k for f in self.frm]
            if t >= self.d.stop_ms:
                self.mode, self.routine = IDLE, -1
                ev |= EV_STOPPED
            return ev, cues
        if self.mode != PLAY:
            return 0, cues
        r = self.d.routines[self.routine]
        dur = r["duration_ms"]
        local = t % dur if r["loop"] else min(t, dur)
        if r["loop"] and local < self.last_local:
            self._fire(r, self.last_local, dur, cues)
            self._fire(r, -1, local, cues)
        else:
            self._fire(r, self.last_local, local, cues)
        self.last_local = local
        tgt = self.d.apply(self.gain, self.d.eval(r, local))
        w = smoothstep(t / self.d.blend_in_ms)
        self.cur = [f + (g - f) * w for f, g in zip(self.frm, tgt)]
        if not r["loop"] and t >= dur:
            self.mode = HOLD
            ev |= EV_DONE
        return ev, cues
