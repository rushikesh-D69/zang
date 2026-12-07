"""The demo show: a playlist of whole-body movements with a voice line each, played from the robot's SD card in a loop.

Each movement is a list of key poses in human terms; build() turns it into a 50 fps joint trajectory (all 15 joints),
tools/gen_show.py writes it with the studio's .zact exporter (zang_ai/motion/export.py) next to its voice line, and
the demo firmware plays the playlist (firmware/docs/ZLINK.md "Demo show on the SD card"). The chest display draws the
anime pilot whose arms follow the robot's arm joints, so the robot lifting its left hand = the pilot lifting theirs.

Pose fields (anything left out keeps its previous value; every movement starts and ends at home):
    yaw   torso turn, deg, + = robot's left        (demo.json channel, mapped to waist_yaw)
    sway  pelvis shift, deg, + = onto the left foot (hip roll + ankle roll, feet flat)
    bob   pelvis drop, mm, + = crouch               (hip + knee pitch from the leg IK table)
    L, R  arm (fwd, side, elbow) deg: fwd = raise forward, side = raise out sideways, elbow = bend the forearm
          outward / up (negative = inward, across the body). Mirrored for the right arm, so (0, 80, 80) is the same
          "hand up beside the head" on both sides.

Joint signs (checked against the MJCF in tests/test_show.py): shoulder_pitch = -fwd; left roll = +side, right roll =
-side; left elbow = +elbow, right elbow = -elbow.
"""
import math

import numpy as np

from . import demo as demo_mod

FPS = 50
ARMS = {"L": ("left_shoulder_pitch", "left_shoulder_roll", "left_elbow", 1.0),
        "R": ("right_shoulder_pitch", "right_shoulder_roll", "right_elbow", -1.0)}
HOME = {"yaw": 0.0, "sway": 0.0, "bob": 0.0, "L": (0.0, 0.0, 0.0), "R": (0.0, 0.0, 0.0)}
SHOW_STYLE = "anime"
SPEED_MARGIN = 0.85     # peak joint speed <= this x robot.json vmax

# ------------------------------------------------------------------------------------------------ pose vocabulary
DOWN = (0, 0, 0)
UP = (0, 82, 82)          # hand up beside the head
WAVE_A, WAVE_B = (0, 80, 50), (0, 80, 86)
SIDE = (0, 85, 0)         # arm straight out to the side
FWD = (80, 0, 0)          # arm straight forward (pointing)
FLEX = (0, 80, 88)        # biceps
GUARD = (55, 20, -45)     # forearm across the chest
JAB = (85, 0, -5)         # punch, arm extended
CLAP_OPEN, CLAP_SHUT = (75, 0, -10), (75, 0, -52)
SALUTE = (25, 55, 88)
HALF = (0, 45, 40)
SWING_F, SWING_B = (35, 8, 15), (-25, 8, 0)


def _wave(arm, n, half=0.42):
    keys = [(0.9, {arm: WAVE_A})]
    for i in range(n):
        keys.append((half, {arm: WAVE_B if i % 2 == 0 else WAVE_A}))
    return keys


def _home(t=1.2):
    return [(t, dict(HOME))]


# ------------------------------------------------------------------------------------------------ the movements
# (name, title, speaker, text, keys); keys = [(seconds to reach, pose changes)], from home and back to home.
MOVES = [
    ("hello", "HELLO", "pilot", "Hello everyone! I am Zang.",
     _wave("L", 6) + _home()),
    ("wave_right", "WAVE", "ai", "Greetings from the other side.",
     _wave("R", 6) + _home()),
    ("arms_up", "ARMS UP", "pilot", "Systems online. Arms up!",
     [(1.2, {"L": UP, "R": UP}), (1.4, {}), (0.9, {"L": SIDE, "R": SIDE}), (0.9, {"L": UP, "R": UP}), (1.0, {})]
     + _home()),
    ("look_around", "SCAN", "ai", "Scanning the area. All clear.",
     [(1.4, {"yaw": 32, "L": HALF}), (0.8, {}), (2.2, {"yaw": -32, "L": DOWN, "R": HALF}), (0.8, {}),
      (1.4, {"yaw": 0, "R": DOWN})] + _home(0.6)),
    ("salute", "SALUTE", "pilot", "Pilot reporting for duty.",
     [(1.3, {"R": SALUTE}), (2.2, {}), (1.0, {"R": HALF})] + _home()),
    ("flex", "POWER", "ai", "Power levels at maximum.",
     [(1.2, {"L": FLEX, "R": FLEX}), (0.6, {"bob": 8}), (0.6, {"bob": 0}), (0.6, {"bob": 8}), (0.8, {"bob": 0}),
      (0.8, {"L": SIDE, "R": SIDE}), (0.8, {"L": FLEX, "R": FLEX}), (0.8, {})] + _home()),
    ("point_left", "TARGET LEFT", "pilot", "Target on the left!",
     [(1.3, {"yaw": 28, "L": (70, 30, 0)}), (2.0, {}), (1.2, {"yaw": 0, "L": DOWN})] + _home(0.6)),
    ("point_right", "TARGET RIGHT", "pilot", "And another one on the right!",
     [(1.3, {"yaw": -28, "R": (70, 30, 0)}), (2.0, {}), (1.2, {"yaw": 0, "R": DOWN})] + _home(0.6)),
    ("clap", "APPLAUSE", "pilot", "Give it up for the team!",
     [(1.2, {"L": CLAP_OPEN, "R": CLAP_OPEN})]
     + [(0.32, {"L": CLAP_SHUT, "R": CLAP_SHUT}) if i % 2 == 0 else (0.32, {"L": CLAP_OPEN, "R": CLAP_OPEN})
        for i in range(10)] + _home()),
    ("squat", "STANCE", "ai", "Lowering stance. Stabilizers engaged.",
     [(1.2, {"L": (40, 0, 0), "R": (40, 0, 0)}), (1.6, {"bob": 16}), (1.2, {}), (1.6, {"bob": 0}), (0.6, {})]
     + _home()),
    ("sway", "RHYTHM", "pilot", "Feel the rhythm.",
     [(1.0, {"sway": 6, "L": HALF, "R": (0, 20, 10)}), (1.0, {"sway": -6, "L": (0, 20, 10), "R": HALF}),
      (1.0, {"sway": 6, "L": HALF, "R": (0, 20, 10)}), (1.0, {"sway": -6, "L": (0, 20, 10), "R": HALF}),
      (1.0, {"sway": 6, "L": UP, "R": UP}), (1.0, {"sway": -6}), (1.0, {"sway": 0})] + _home()),
    ("boxing", "COMBAT", "ai", "Combat mode. Left, right, left!",
     [(1.2, {"L": GUARD, "R": GUARD, "bob": 6}), (0.4, {"L": JAB, "yaw": -12}), (0.5, {"L": GUARD, "yaw": 0}),
      (0.4, {"R": JAB, "yaw": 12}), (0.5, {"R": GUARD, "yaw": 0}), (0.4, {"L": JAB, "yaw": -12}),
      (0.5, {"L": GUARD, "yaw": 0}), (0.6, {}), (0.4, {"R": JAB, "yaw": 12}), (0.5, {"R": GUARD, "yaw": 0}),
      (0.8, {"bob": 0})] + _home()),
    ("stretch", "STRETCH", "pilot", "A quick stretch for the servos.",
     [(1.4, {"L": UP, "R": UP}), (1.6, {"sway": 7}), (0.8, {}), (2.2, {"sway": -7}), (0.8, {}), (1.4, {"sway": 0}),
      (1.2, {"L": SIDE, "R": SIDE}), (0.8, {})] + _home()),
    ("robot_dance", "ROBOT DANCE", "ai", "Initiating robot dance protocol.",
     [(0.8, {"L": (0, 85, 0), "R": DOWN}), (0.6, {"L": (0, 85, 85)}), (0.6, {"L": DOWN, "R": (0, 85, 0)}),
      (0.6, {"R": (0, 85, 85)}), (0.8, {"yaw": 25, "L": FWD, "R": DOWN}), (0.8, {"yaw": -25, "L": DOWN, "R": FWD}),
      (0.8, {"yaw": 0, "L": SIDE, "R": SIDE}), (0.6, {"L": UP}), (0.6, {"R": UP}), (0.6, {"L": SIDE}),
      (0.6, {"R": SIDE}), (0.8, {"bob": 10, "L": CLAP_OPEN, "R": CLAP_OPEN}), (0.4, {"L": CLAP_SHUT, "R": CLAP_SHUT}),
      (0.4, {"L": CLAP_OPEN, "R": CLAP_OPEN}), (0.4, {"L": CLAP_SHUT, "R": CLAP_SHUT}), (0.8, {"bob": 0, "L": UP, "R": UP}),
      (0.8, {"sway": 6}), (1.0, {"sway": -6}), (0.8, {"sway": 0}), (0.8, {"L": DOWN, "R": DOWN, "yaw": 20}),
      (1.0, {"yaw": -20}), (0.8, {"yaw": 0})] + _home(0.8)),
    ("victory", "VICTORY", "pilot", "Mission complete. Victory!",
     [(1.0, {"L": GUARD, "R": GUARD}), (1.0, {}), (0.9, {"L": UP, "R": UP, "bob": 0}), (0.5, {"bob": 6}),
      (0.5, {"bob": 0}), (0.5, {"bob": 6}), (0.5, {"bob": 0}), (0.8, {"L": WAVE_B, "R": WAVE_B}),
      (0.5, {"L": WAVE_A, "R": WAVE_A}), (0.5, {"L": WAVE_B, "R": WAVE_B}), (0.6, {})] + _home()),
    ("finale", "FINALE", "ai", "Thank you for watching. Zang, signing off.",
     _wave("L", 4) + [(0.8, {"L": DOWN})] + _wave("R", 4) + [(0.8, {"R": DOWN})]
     + [(1.2, {"L": FLEX, "R": FLEX}), (0.8, {"bob": 8}), (0.8, {"bob": 0}),
        (1.0, {"yaw": 25, "L": FWD, "R": DOWN}), (1.6, {"yaw": -25, "L": DOWN, "R": FWD}), (1.0, {"yaw": 0, "R": DOWN}),
        (1.0, {"sway": 6, "L": UP, "R": UP}), (1.0, {"sway": -6}), (1.0, {"sway": 0}),
        (1.2, {"L": DOWN, "R": SALUTE}), (1.8, {}), (1.0, {"R": DOWN}),
        (1.4, {"bob": 14, "L": (30, 0, 0), "R": (30, 0, 0)}), (1.5, {}), (1.4, {"bob": 0})] + _home()),
]


def _smooth(u):
    """Minimum-jerk blend 0..1 (zero speed and acceleration at both ends)."""
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _pose_vec(p):
    return [p["yaw"], p["sway"], p["bob"], *p["L"], *p["R"]]


class Show:
    def __init__(self, robot, demo=None):
        self.r = robot
        self.demo = demo or demo_mod.Demo(robot.names, robot.home)
        ch = demo_mod.load()["channels"]
        self.ch_lim = [(ch[c]["min"], ch[c]["max"]) for c in demo_mod.CHANNELS]
        self.clipped = {}   # movement index -> samples that hit a window (last build)
        self.moves = [{"name": m[0], "title": m[1], "speaker": m[2], "text": m[3], "keys": m[4]} for m in MOVES]
        self.arm_idx = {k: [robot.idx[j] for j in v[:3]] for k, v in ARMS.items()}

    def file_name(self, i):
        return f"{i + 1:02d}_{self.moves[i]['name']}"

    def pose_to_q(self, v):
        """[yaw, sway, bob, L fwd, side, elbow, R fwd, side, elbow] -> q (15,) rad."""
        # the demo channel limits (sway only 0..8: the measured windows allow a shift onto the left foot only), so the
        # hip and ankle rolls stay a coherent pair instead of one of them hitting its window
        v = [min(max(x, lo), hi) for x, (lo, hi) in zip(v[:3], self.ch_lim)] + list(v[3:])
        q = self.demo.to_q(v[:3])
        for k, off in (("L", 3), ("R", 6)):
            fwd, side, elb = (math.radians(x) for x in v[off:off + 3])
            m = ARMS[k][3]
            jp, jr, je = self.arm_idx[k]
            q[jp] = self.r.home[jp] - fwd
            q[jr] = self.r.home[jr] + m * side
            q[je] = self.r.home[je] + m * elb
        return q

    def build(self, i, min_seconds=0.0):
        """Movement i -> (t (N,) s, Q (N, 15) rad, V (N, 9) pose channels). Holds home at the end until min_seconds."""
        cur = dict(HOME)
        knots = [(0.0, _pose_vec(cur))]
        t, q_prev = 0.0, self.pose_to_q(_pose_vec(cur))
        for dt, ch in self.moves[i]["keys"]:
            cur = {**cur, **ch}
            q = self.pose_to_q(_pose_vec(cur))
            # a segment that would be too fast is stretched: min-jerk peaks at 1.875x the mean speed
            need = float(np.max(1.875 * np.abs(q - q_prev) / (SPEED_MARGIN * self.r.vmax)))
            t += max(dt, need)
            knots.append((t, _pose_vec(cur)))
            q_prev = q
        assert knots[-1][1] == _pose_vec(HOME), f"{self.moves[i]['name']} must end at home"
        end = max(t, min_seconds)
        n = int(math.ceil(end * FPS - 1e-9)) + 1   # the last sample lands on (or after) the last key
        T = np.arange(n) / FPS
        V = np.zeros((n, 9))
        k = 0
        for f, tf in enumerate(T):
            while k + 1 < len(knots) - 1 and tf > knots[k + 1][0]:
                k += 1
            (t0, a), (t1, b) = knots[k], knots[min(k + 1, len(knots) - 1)]
            u = 1.0 if t1 <= t0 else min(1.0, max(0.0, (tf - t0) / (t1 - t0)))
            s = _smooth(u)
            V[f] = [x + (y - x) * s for x, y in zip(a, b)]
        # model angles only: the servo calibration (demo.json, direction / zero of each servo) is the firmware's job
        Q = np.array([self.pose_to_q(v) for v in V])
        self.clipped[i] = 0
        return T, Q, V

    def trajectory(self, items=None, gap_s=0.5):
        """Several items back to back (the show as the robot plays it, without the loop): (t, Q)."""
        items = range(len(self.moves)) if items is None else items
        ts, qs, t0 = [], [], 0.0
        for i in items:
            T, Q, _ = self.build(i)
            ts.append(T + t0)
            qs.append(Q)
            t0 = ts[-1][-1] + gap_s
        return np.concatenate(ts), np.concatenate(qs)
