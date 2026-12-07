"""Reference-gait generator for Zang: march, forward walk, side-step and turn, built on IK/zang_ik.py.

A gait is a TIME-INDEXED REFERENCE CLIP: for every control step (50 Hz) the 15 servo targets (wire order of
ai_stack/config/robot.json), the pelvis pose and the foot contacts. The same clip format feeds the motion-tracking
task (core.py, ZangTrack / ZangWalkRef), gait_preview.py (studio replay JSON) and, later, library gestures and GMR
retargeted clips (write them with `save_clip`, see "Clip format" below).

How a gait is made (feasible by construction)
  1. Footsteps: each step moves a nominal body pose by (stride, side, turn); the swing foot lands at that pose +-
     half the step width. Steps alternate, cycle = 2 steps = 2 * step_period. Phase 0 = start of a step with the LEFT
     foot as stance, the same convention as core.cmd_phase ("sin(phase) >= 0: left stance").
  2. ZMP reference: the stance foot's sole centre in single support (pulled toward the body centre line by
     `sway`: 1 = foot centre, 0.5 = halfway), a linear transfer in the double-support part of each step.
  3. CoM: a linear inverted pendulum (zc = whole-body CoM height at home, 0.198 m, w = 7 1/s) tracks that ZMP. It is solved
     as a jerk-minimal batch preview problem (Kajita-style, all the future ZMP is known) at 50 Hz, so the pendulum's
     ZMP stays inside the support polygon whenever the reference does. `check_clip` verifies this with margins.
  4. IK: for every frame `Zang.whole_body_ik` puts both flat soles on their planned positions with the pelvis moved
     until the TRUE whole-body CoM (all 25 links, including the arms) sits on the LIPM CoM; joint limits are enforced
     by the IK (it raises IKError when a foot target is unreachable). No ankle pitch exists (parallelogram legs), so
     the soles are parallel to the pelvis by construction.
  5. A steady cycle is cut from the middle of a multi-cycle plan and made exactly periodic, so it loops as a clip.

Turning (the hard part; numbers in README "Gaits")
  The legs have NO hip yaw and a parallelogram leg keeps the foot yaw equal to the pelvis yaw, so the pelvis can only
  yaw relative to the ground by sliding the stance foot. Two ratchets were tried in open-loop MuJoCo:
    * waist ratchet (chest wound forward in double support, unwound in single support): the reaction is only the
      chest's inertial torque, far below the stance-foot friction torque. Measured yaw rate: about 0.006 rad/s.
      It stays in the generator (`waist_swing`, `waist_kick`, `arm_kick`) but is NOT used.
    * swing-leg kick (`kick`): during flight the swing foot makes a FAST sagittal pulse (left foot forward, right foot
      backward for a left turn) and a slow return. The reaction of the fast part exceeds the stance-foot friction and
      yaws the body about the stance sole; the slow return stays under friction. Measured: about 0.07-0.08 rad/s
      (4-5 deg/s), same in both turn directions and in both physics configs, but sensitive to the gait parameters.
  The clip's yaw reference is the rate the kick actually achieves (KICK_PER_WZ, WZ_MAX), not an ideal turn.

Clip format (npz, one or many clips; write with `save_clip`, read with `load_clip` / core.RefSet)
  A file holds G clips of T frames on a grid of nominal commands. A single clip is G = 1.
    q          (G, T, 15)  servo targets, rad, wire order (robot.json)
    base       (G, T, 7)   pelvis pose in the clip frame: x y z, quaternion w x y z  (= MuJoCo qpos[:7])
    contact    (G, T, 2)   1 = sole on the ground, [left, right]
    foot_z     (G, T, 2)   sole height above the floor, m
    vel        (G, T, 4)   pelvis velocity in the heading frame: vx, vy, vz (m/s), yaw rate (rad/s)
    fps        scalar      control rate (50)
    loop       scalar bool the clip repeats (a gait cycle); false = play once and hold the last frame
    cmd        (G, 3)      the clip's own average (vx, vy, wz), measured from `base`
    cycle      (G, 4)      pose change over one period (dx, dy, dz, dyaw) for loop clips, zeros otherwise
    axes_vx, axes_vy, axes_wz  nominal command grid; G = nvx * nvy * nwz, index = (ix * nvy + iy) * nwz + iz
    period     scalar      clip duration T / fps, s (the gait cycle for loop clips)
    names      (G,) str, params_json (str)  what generated each clip
  GMR / gesture clips: make the arrays above (waist/arm joints from the retargeted motion, legs standing: q at home,
  contact = [1, 1], foot_z = 0, base from the retarget), save with loop=False, G = 1.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RL_ROOT = os.path.dirname(HERE)
ZANG = os.path.dirname(os.path.dirname(RL_ROOT))
ROBOT_JSON = os.path.join(os.path.dirname(RL_ROOT), "config", "robot.json")
ASSETS = os.path.join(RL_ROOT, "assets")
DEFAULT_LIBRARY = os.path.join(ASSETS, "gait_library.npz")
FPS = 50
DT = 1.0 / FPS
G = 9.81
CONTACT_Z = 0.006                # a sole below this height counts as in contact (same as core.CONTACT_Z)

# sole rectangle in the foot frame (zang_rl/robot.py): the sole site is its centre
SOLE_HALF = (0.065, 0.0423)

NAMED = ("march", "walk", "side", "turn")


# ================================================================================================ parameters
@dataclasses.dataclass
class GaitParams:
    """All lengths in m, angles in rad, times in s. `stride`, `side` and `turn` are PER STEP (a cycle is two steps)."""
    name: str = "walk"
    step_period: float = 0.36       # time between two touchdowns (cycle = 2x = 0.72 s = EnvCfg.gait_period_s for the clips)
    double_support: float = 0.25    # fraction of the step with both feet down (weight transfer)
    lift: float = 0.015             # swing-foot apex height
    stride: float = 0.0             # body advance per step along its x axis (forward +)
    side: float = 0.0               # body advance per step along its y axis (left +)
    turn: float = 0.0               # pelvis yaw advance per step (left / CCW +)
    step_width: float = 0.1156      # lateral distance between the sole centres (home: 0.1156)
    sway: float = 0.6               # ZMP lateral position in single support: 1 = stance sole centre, 0 = body centre line
                                    # (measured: 1.0 sways the soft servos into falling, 0.5-0.65 is the working band)
    zmp_x: float = 0.0              # ZMP shift along the stance foot (m, + = toward the toes)
    pelvis_z: float | None = None   # None: home height
    waist_swing: float = 0.0        # waist ratchet amplitude (rad), sign follows `turn` (weak: the chest is light)
    kick: float = 0.0               # turn ratchet (the one that works, see the module docstring): fast sagittal swing-foot pulse (m, + = turn left): the left foot kicks
                                    # forward and the right foot backward, then both return slowly. The reaction of the
                                    # fast pulse yaws the body about the stance foot; the slow return stays under friction.
    kick_t: float = 0.10            # pulse rise time as a fraction of the flight time
    waist_kick: float = 0.0         # waist whip (rad) with the same pulse: the chest swings AGAINST the turn, fast, then returns
    arm_kick: float = 0.0           # arm whip (rad of shoulder pitch): the arm on the side of the forward foot swings forward
    arm_swing: float = 0.0          # arm counter-swing, rad of shoulder pitch per m of foot separation along x
    arm_spread: float = 0.0         # shoulder roll abduction (rad) held all the time (more chest inertia for the ratchet)

    def command(self) -> tuple[float, float, float]:
        t = self.step_period
        return (self.stride / t, self.side / t, self.turn / t)


# Turn calibration measured in open-loop sim (README "Gaits"): the kick amplitude that gives ~0.075 rad/s, per rad/s asked
KICK_PER_WZ = 0.25               # m of swing-foot pulse per rad/s of commanded yaw rate (0.02 m -> 0.08 rad/s)
KICK_LEG_SPEED = 11.5            # the kick pulse needs more than the servo cap (6 rad/s) at 50 Hz: the servo model clips it
WZ_MAX = 0.08                    # honest open-loop turn-rate limit of this robot (rad/s), see README


def named_params(gait: str, vx: float = 0.05, vy: float = 0.04, wz: float = 0.08, **kw) -> GaitParams:
    """The four named gaits. vx, vy, wz are the nominal body velocities (m/s, m/s, rad/s) the step sizes are derived
    from; extra keywords override any GaitParams field. Combined commands: pass any of vx / vy / wz with gait='walk'
    (all three are used there; 'side' and 'turn' use only their own)."""
    base = dict(kw)
    t = base.get("step_period", GaitParams.step_period)
    if gait == "march":
        p = GaitParams(name="march", **base)
    elif gait == "walk":
        p = GaitParams(name="walk", stride=vx * t, side=0.0, turn=0.0, **base)
    elif gait == "side":
        p = GaitParams(name="side", side=vy * t, **base)
    elif gait == "turn":
        p = GaitParams(name="turn", turn=wz * t, kick=KICK_PER_WZ * wz, **base)
    else:
        raise ValueError(f"gait must be one of {NAMED}, got {gait!r}")
    return p


def params_from_command(vx: float, vy: float, wz: float, name: str = "cmd", **kw) -> GaitParams:
    """Gait parameters for a body velocity command (m/s, m/s, rad/s): step sizes from the velocities, the turn kick from
    the calibration. A zero command gives the march (stepping in place)."""
    t = kw.get("step_period", GaitParams.step_period)
    return GaitParams(name=name, stride=vx * t, side=vy * t, turn=wz * t, kick=KICK_PER_WZ * wz, **kw)


# ================================================================================================ robot model
_Z = None


def _zang():
    """IK library (IK/zang_ik.py, numpy only) loaded once."""
    global _Z
    if _Z is None:
        ik_dir = os.path.join(ZANG, "IK")
        if ik_dir not in sys.path:
            sys.path.insert(0, ik_dir)
        import zang_ik
        _Z = zang_ik.Zang()
    return _Z


def joint_table():
    with open(ROBOT_JSON) as f:
        t = json.load(f)
    js = sorted(t["joints"], key=lambda j: j["index"])
    return t, [j["name"] for j in js], np.array([j["lower"] for j in js]), np.array([j["upper"] for j in js]), \
        np.array([j["home"] for j in js])


def _rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s], [s, c]])


def _smooth(s):
    """Quintic smoothstep 0 -> 1 with zero velocity and acceleration at both ends."""
    s = np.clip(s, 0.0, 1.0)
    return s ** 3 * (10 - 15 * s + 6 * s * s)


# ================================================================================================ planning
@dataclasses.dataclass
class Plan:
    t: np.ndarray                   # (N,) time
    zmp: np.ndarray                 # (N, 2) ZMP reference (world)
    com: np.ndarray                 # (N, 2) LIPM CoM (world)
    zmp_lipm: np.ndarray            # (N, 2) ZMP of the planned CoM (= reference up to the preview error)
    foot: np.ndarray                # (N, 2, 3) sole centre positions [left, right] (world)
    contact: np.ndarray             # (N, 2) bool
    yaw: np.ndarray                 # (N,) pelvis yaw
    waist: np.ndarray               # (N,) waist yaw
    step_of: np.ndarray             # (N,) step index (-1 before the first / after the last)
    step_t0: np.ndarray             # (S,) start time of each step
    stance: list                    # (S,) 'L' | 'R'
    params: GaitParams
    zc: float
    support_hull: list              # (N,) polygons (k, 2) of the support area in the world frame
    pulse: np.ndarray = None        # (N,) the fast-out slow-back turn pulse (0..1) inside each flight window


def _com_height(z):
    q = z.home()
    F = z.fk(q, (0, 0, 0))
    return float(z.com(F)[2] - z.sole_pos(F, "left")[2]), z.sole_pos(F, "left"), z.sole_pos(F, "right")


def lipm_preview(zmp_ref, x0, v0, zc, dt=DT, r=1e-7):
    """Batch preview control of the cart-table model: minimise sum (p_k - zmp_k)^2 + r * jerk_k^2 over the whole
    horizon from the state (x0, v0, a0 = 0). Returns CoM (N,) and the ZMP the CoM actually produces (N,)."""
    N = len(zmp_ref)
    A = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1.0]])
    B = np.array([dt ** 3 / 6, dt * dt / 2, dt])
    C = np.array([1.0, 0.0, -zc / G])
    Px = np.zeros((N, 3))
    Pu = np.zeros((N, N))
    Ak = np.eye(3)
    rows = []                                                  # C A^k
    for k in range(N):
        Ak = A @ Ak                                            # A^(k+1)
        Px[k] = C @ Ak
        rows.append(C @ _powm_B(A, k, B))
    for k in range(N):
        for j in range(k + 1):
            Pu[k, k - j] = rows[j]
    s0 = np.array([x0, v0, 0.0])
    U = np.linalg.solve(Pu.T @ Pu + r * np.eye(N), Pu.T @ (zmp_ref - Px @ s0))
    # roll the state forward
    s = s0.copy()
    com, zmp = np.empty(N), np.empty(N)
    for k in range(N):
        s = A @ s + B * U[k]
        com[k], zmp[k] = s[0], C @ s
    return com, zmp


def _powm_B(A, k, B):
    out = B.copy()
    for _ in range(k):
        out = A @ out
    return out


def plan(p: GaitParams, n_steps: int | None = None, cycles: int | None = None, ramp: bool = True,
         hold: float = 0.4, tail: float = 0.6) -> Plan:
    """Footsteps, ZMP, CoM and foot trajectories at 50 Hz (no IK yet).
    ramp=True: stand -> half step -> full steps -> half step -> closing step -> stand (use for a one-shot motion);
    n_steps = number of full-size steps in between. cycles=N is a shortcut for the steady-state plan the clip is cut from."""
    z = _zang()
    zc, solL, solR = _com_height(z)
    omega_check = math.sqrt(G / zc)
    T, ds = p.step_period, p.double_support * p.step_period
    if cycles is not None:
        n_steps = 2 * cycles
    n_steps = 4 if n_steps is None else n_steps
    hw = 0.5 * p.step_width
    home_feet = np.array([[solL[0], hw], [solR[0], -hw]])      # world xy of the sole centres at t = 0 (yaw 0)
    fac = np.concatenate([[0.5], np.ones(n_steps), [0.5, 0.0]]) if ramp else np.ones(n_steps)
    # footstep sequence: pose P_k after step k, feet land at P_k +- hw
    S = len(fac)
    pos = np.zeros(2)
    yaw = 0.0
    poses = []                                                 # (pos, yaw) after each step
    for k in range(S):
        step = np.array([p.stride, p.side]) * fac[k]
        pos = pos + _rotz(yaw) @ step
        yaw = yaw + p.turn * fac[k]
        poses.append((pos.copy(), yaw))
    stance = ["L" if k % 2 == 0 else "R" for k in range(S)]
    feet_xy = {"L": home_feet[0].copy(), "R": home_feet[1].copy()}   # current landed position per foot
    # per step: swing foot start/landing
    land = []
    swing_from = []
    for k in range(S):
        sw = "R" if stance[k] == "L" else "L"
        off = np.array([0.0, hw if sw == "L" else -hw])
        # keep the sole-centre x offset of the home pose
        tgt = poses[k][0] + _rotz(poses[k][1]) @ off + _rotz(poses[k][1]) @ np.array([home_feet[0][0], 0.0])
        swing_from.append(feet_xy[sw].copy())
        land.append(tgt)
        feet_xy[sw] = tgt
    t_end_steps = hold + S * T
    t_total = t_end_steps + tail
    N = int(round(t_total / DT)) + 1
    t = np.arange(N) * DT
    # ---- foot trajectories ----------------------------------------------------------------------------------------
    foot = np.zeros((N, 2, 3))
    contact = np.ones((N, 2), bool)
    cur = {"L": home_feet[0].copy(), "R": home_feet[1].copy()}
    step_of = -np.ones(N, int)
    step_t0 = hold + np.arange(S) * T
    ys = {"L": 0, "R": 1}
    # piecewise: iterate over steps, fill the swing foot
    foot[:, 0, :2], foot[:, 1, :2] = home_feet[0], home_feet[1]
    pulse_t = np.zeros(N)
    yaw_at = lambda kk: poses[kk - 1][1] if kk >= 1 else 0.0
    for k in range(S):
        sw = "R" if stance[k] == "L" else "L"
        i = ys[sw]
        t_lift, t_land = step_t0[k] + ds, step_t0[k] + T
        a = swing_from[k]
        b = land[k]
        for n in range(N):
            tn = t[n]
            if tn >= t_land:
                foot[n, i, :2] = b
                foot[n, i, 2] = 0.0
            elif tn >= t_lift:
                s = (tn - t_lift) / (t_land - t_lift)
                u = _smooth(s)
                foot[n, i, :2] = a + (b - a) * u
                foot[n, i, 2] = p.lift * 0.5 * (1 - math.cos(2 * math.pi * s))
                r0 = 0.25
                pul = _smooth((s - r0) / p.kick_t) * (1 - _smooth((s - r0 - p.kick_t) / (0.9 - r0 - p.kick_t)))
                pulse_t[n] = pul * fac[k]
                if p.kick != 0.0:
                    sgn = 1.0 if sw == "L" else -1.0
                    foot[n, i, :2] += pul * p.kick * sgn * np.array([math.cos(yaw_at(k)), math.sin(yaw_at(k))])
                contact[n, i] = False
    for n in range(N):
        k = int((t[n] - hold) // T) if t[n] >= hold else -1
        step_of[n] = k if 0 <= k < S else -1
    # ---- yaw and waist ---------------------------------------------------------------------------------------------
    yaw_t = np.zeros(N)
    waist_t = np.zeros(N)
    psi = 0.0
    wa = p.waist_swing
    for k in range(S):
        dpsi = p.turn * fac[k]
        amp = wa * (fac[k] if p.turn != 0 else 0.0)
        t0, tl = step_t0[k], step_t0[k] + ds
        for n in range(N):
            tn = t[n]
            if tn < t0:
                continue
            if tn >= t0 + T:
                continue
            if tn < tl:                                        # double support: yaw fixed, chest wound forward
                yaw_t[n] = psi
                w0 = 0.0 if k == 0 else -amp
                waist_t[n] = w0 + (amp - w0) * _smooth((tn - t0) / ds) if ds > 1e-9 else amp
            else:                                              # single support: pelvis turns, waist unwinds
                s = (tn - tl) / (t0 + T - tl)
                yaw_t[n] = psi + dpsi * _smooth(s)
                waist_t[n] = amp * (1 - 2 * _smooth(s))
        psi += dpsi
    yaw_t[t >= t_end_steps] = psi
    if wa != 0.0:                                              # soften the steps at the step boundaries
        pad = np.pad(waist_t, 2, mode='edge')
        waist_t = np.convolve(pad, np.ones(5) / 5, mode='valid')
    first = t < hold
    yaw_t[first] = 0.0
    # ---- ZMP reference ---------------------------------------------------------------------------------------------
    zmp = np.zeros((N, 2))
    centre0 = 0.5 * (home_feet[0] + home_feet[1])
    prev_pt = centre0.copy()
    zmp[first] = centre0
    for k in range(S):
        st = stance[k]
        stance_xy = land[k - 1] if k >= 1 else home_feet[0 if st == "L" else 1]
        # stance foot = the foot that landed at the end of step k-1 (or the initial foot)
        if k >= 1:
            stance_xy = land[k - 1]
        body = poses[k - 1][0] if k >= 1 else np.zeros(2)
        byaw = poses[k - 1][1] if k >= 1 else 0.0
        tgt = stance_xy + (1 - p.sway) * (body + _rotz(byaw) @ np.array([home_feet[0][0], 0.0]) - stance_xy) \
            + _rotz(byaw) @ np.array([p.zmp_x, 0.0])
        t0 = step_t0[k]
        for n in range(N):
            tn = t[n]
            if t0 <= tn < t0 + T:
                s = min((tn - t0) / ds, 1.0) if ds > 1e-9 else 1.0
                zmp[n] = prev_pt + (tgt - prev_pt) * _smooth(s)
        prev_pt = tgt
    last_k = S - 1
    end_centre = 0.5 * (foot[-1, 0, :2] + foot[-1, 1, :2])
    for n in range(N):
        if t[n] >= t_end_steps:
            s = (t[n] - t_end_steps) / max(0.5 * tail, 1e-6)
            zmp[n] = prev_pt + (end_centre - prev_pt) * _smooth(s)
    # ---- CoM from the LIPM -----------------------------------------------------------------------------------------
    com = np.zeros((N, 2))
    zl = np.zeros((N, 2))
    for ax in (0, 1):
        com[:, ax], zl[:, ax] = lipm_preview(zmp[:, ax], centre0[ax], 0.0, zc)
    # ---- support polygon -------------------------------------------------------------------------------------------
    hulls = []
    for n in range(N):
        polys = []
        for i in (0, 1):
            if contact[n, i]:
                polys.append(sole_rect(foot[n, i, :2], yaw_t[n]))
        hulls.append(convex_hull(np.vstack(polys)))
    st_names = [stance[k] for k in range(S)]
    return Plan(t=t, zmp=zmp, com=com, zmp_lipm=zl, foot=foot, contact=contact, yaw=yaw_t, waist=waist_t,
                step_of=step_of, step_t0=step_t0, stance=st_names, params=p, zc=zc, support_hull=hulls, pulse=pulse_t)


def sole_rect(centre_xy, yaw):
    c = np.asarray(centre_xy)
    R = _rotz(yaw)
    corners = np.array([[sx * SOLE_HALF[0], sy * SOLE_HALF[1]] for sx in (-1, 1) for sy in (-1, 1)])
    return c + corners @ R.T


def convex_hull(pts):
    pts = sorted(map(tuple, pts))
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def inside_margin(poly, pt):
    """Signed distance (m) from pt to the polygon boundary, positive inside (counter-clockwise polygon)."""
    m = np.inf
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        e = b - a
        n = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-12)
        m = min(m, float(n @ (np.asarray(pt) - a)))
    return m


# ================================================================================================ IK stage
def solve_ik(pl: Plan, frames=None, hint0=None):
    """Joint targets and pelvis pose for the plan's frames. Returns q (n, 15) wire order, base (n, 7), true CoM (n, 2)."""
    z = _zang()
    from zang_ik import rpy
    _, names, lo, hi, home = joint_table()
    p = pl.params
    z_home = -z.sole_pos(z.fk(z.home(), (0, 0, 0)), "left")[2]
    pz = z_home if p.pelvis_z is None else p.pelvis_z
    idx = np.arange(len(pl.t)) if frames is None else np.asarray(frames)
    q_out = np.zeros((len(idx), 15))
    base = np.zeros((len(idx), 7))
    com_true = np.zeros((len(idx), 2))
    off = np.zeros(2)
    first = True
    for r, n in enumerate(idx):
        psi = float(pl.yaw[n])
        arms = {}
        if p.arm_swing != 0.0 or p.arm_spread != 0.0:
            R = _rotz(psi)
            d = [(R.T @ (pl.foot[n, i, :2] - pl.com[n]))[0] for i in (0, 1)]
            sep = d[0] - d[1]                                  # left foot ahead of the right by sep (m)
            arms = {"left_shoulder_pitch": p.arm_swing * sep, "right_shoulder_pitch": -p.arm_swing * sep,
                    "left_shoulder_roll": p.arm_spread, "right_shoulder_roll": -p.arm_spread}
        sg = 1.0 if (p.kick > 0 or (p.kick == 0 and p.turn >= 0)) else -1.0     # turn direction (left +)
        if p.arm_kick != 0.0:      # measured in sim: left arm forward / right arm back whips the body left
            arms["left_shoulder_pitch"] = arms.get("left_shoulder_pitch", 0.0) - sg * p.arm_kick * pl.pulse[n]
            arms["right_shoulder_pitch"] = arms.get("right_shoulder_pitch", 0.0) + sg * p.arm_kick * pl.pulse[n]
        wst = float(pl.waist[n]) + sg * p.waist_kick * pl.pulse[n]     # measured in sim: chest whipped CCW turns the body left
        hint = dict(arms)
        feet = {"left": (np.array([*pl.foot[n, 0, :2], pl.foot[n, 0, 2]]), 0.0),
                "right": (np.array([*pl.foot[n, 1, :2], pl.foot[n, 1, 2]]), 0.0)}
        pp = np.array([*(pl.com[n] + off), pz])
        for it in range(30):
            q = z.whole_body_ik(pp, (0.0, 0.0, psi), feet, None, wst,
                                hint={**z.home(), **hint})
            c = z.com(z.fk(q, pp, rpy(0.0, 0.0, psi)))[:2]
            err = pl.com[n] - c
            if np.linalg.norm(err) < 2e-5:
                break
            pp[:2] += err
        off = pp[:2] - pl.com[n]
        q_out[r] = [q[nm] for nm in names]
        com_true[r] = c
        base[r] = [*pp, math.cos(psi / 2), 0.0, 0.0, math.sin(psi / 2)]
    return q_out, base, com_true


# ================================================================================================ clips
@dataclasses.dataclass
class Clip:
    name: str
    fps: int
    loop: bool
    q: np.ndarray                   # (T, 15)
    base: np.ndarray                # (T, 7)
    contact: np.ndarray             # (T, 2)
    foot_z: np.ndarray              # (T, 2)
    vel: np.ndarray                 # (T, 4)
    params: dict
    info: dict
    cycle: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(4))   # pose change per period: dx dy dz dyaw

    @property
    def T(self):
        return len(self.q)

    @property
    def cmd(self):
        """Mean (vx, vy, wz) in the heading frame over the clip."""
        return np.array([self.vel[:, 0].mean(), self.vel[:, 1].mean(), self.vel[:, 3].mean()])


def _quat_yaw(base):
    w, x, y, zq = base[..., 3], base[..., 4], base[..., 5], base[..., 6]
    return np.arctan2(2 * (w * zq + x * y), 1 - 2 * (y * y + zq * zq))


def heading_velocity(base, fps, cycle=None):
    """Pelvis velocity in the heading frame (vx, vy, vz) and the yaw rate, by central differences. cycle = (dx, dy, dz,
    dyaw), the pose change over one period, for a periodic clip (the seam wraps); None for a one-shot clip."""
    pos, yaw = base[:, :3], np.unwrap(_quat_yaw(base))
    n = len(pos)
    if cycle is not None:
        cyc = np.asarray(cycle, float)
        pe = np.concatenate([[pos[-1] - cyc[:3]], pos, [pos[0] + cyc[:3]]])
        ye = np.concatenate([[yaw[-1] - cyc[3]], yaw, [yaw[0] + cyc[3]]])
        d, dy = (pe[2:] - pe[:-2]) * fps / 2, (ye[2:] - ye[:-2]) * fps / 2
    else:
        d, dy = np.gradient(pos, 1 / fps, axis=0), np.gradient(yaw, 1 / fps)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2], dy], -1)


def make_clip(p: GaitParams, loop: bool = True, n_cycles: int = 5, ramp: bool | None = None,
              n_steps: int = 6) -> Clip:
    """Generate a gait clip. loop=True: one steady cycle (2 steps), exactly periodic. loop=False: a one-shot motion
    from standing: ramp-in, n_steps steps, ramp-out, hold."""
    t0 = time.time()
    _, names, lo, hi, home = joint_table()
    if loop:
        pl = plan(p, cycles=n_cycles, ramp=True)
        k0 = 2 * (n_cycles // 2)                               # even step index = left stance; middle of the plan
        k0 = max(k0, 4)
        a = int(round(pl.step_t0[k0] / DT))
        T = int(round(2 * p.step_period / DT))
        frames = np.arange(a, a + T + 1)
        q, base, com = solve_ik(pl, frames)
        yaw_u = np.unwrap(_quat_yaw(base))
        cycle = np.array([*(base[T, :3] - base[0, :3]), yaw_u[T] - yaw_u[0]])
        wrap = np.abs(q[T] - q[0]).max()
        # make the cycle exactly periodic: remove the residual seam linearly in time
        w = (np.arange(T + 1) / T)[:, None]
        q = q - w * (q[T] - q[0])
        q, base = q[:T], base[:T]
        fr = frames[:T]
        foot = pl.foot[fr]
        contact = pl.contact[fr]
        info = dict(wrap_seam_rad=float(wrap))
    else:
        cycle = None
        pl = plan(p, n_steps=n_steps, ramp=True)
        fr = np.arange(len(pl.t))
        q, base, com = solve_ik(pl, fr)
        foot = pl.foot
        contact = pl.contact
        info = {}
    q = np.clip(q, lo, hi)
    vel = heading_velocity(base, FPS, cycle)
    clip = Clip(name=p.name, fps=FPS, loop=loop, q=q, base=base, contact=(foot[:, :, 2] < CONTACT_Z).astype(np.float64),
                foot_z=foot[:, :, 2].copy(), vel=vel, params=dataclasses.asdict(p), info=info,
                cycle=np.zeros(4) if cycle is None else cycle)
    clip.info.update(gen_s=time.time() - t0)
    clip.info["_plan"] = (pl, fr)
    return clip


def check_clip(clip: Clip, margin_min: float = 0.0) -> dict:
    """Feasibility numbers of the REFERENCE: ZMP of the LIPM inside the support polygon, joint limits, joint speed vs
    robot.json group limits, foot clearance, flat feet (by construction), whole-body CoM vs LIPM CoM."""
    table, names, lo, hi, home = joint_table()
    pl, fr = clip.info["_plan"]
    margins = []
    for r, n in enumerate(fr[:clip.T]):
        margins.append(inside_margin(pl.support_hull[n], pl.zmp_lipm[n]))
    margins = np.array(margins)
    gl = table["group_limits"]
    legs = [i for i, j in enumerate(table["joints"]) if j["group"] == "leg"]
    arms = [i for i, j in enumerate(table["joints"]) if j["group"] == "arm"]
    dq = np.diff(np.concatenate([clip.q, clip.q[:1]] if clip.loop else [clip.q]), axis=0) * clip.fps
    dd = np.diff(dq, axis=0) * clip.fps if len(dq) > 1 else np.zeros((1, 15))
    # foot-foot lateral gap (sole rectangles, pelvis frame is not needed: distance between centres in the body y axis)
    gap = []
    for r, n in enumerate(fr[:clip.T]):
        R = _rotz(pl.yaw[n])
        d = R.T @ (pl.foot[n, 0, :2] - pl.foot[n, 1, :2])
        gap.append(d[1] - 2 * SOLE_HALF[1])
    return dict(
        zmp_margin_min_mm=float(margins.min() * 1e3), zmp_inside_frac=float((margins >= margin_min).mean()),
        q_min_margin_deg=float(np.degrees(np.minimum(clip.q - lo, hi - clip.q).min())),
        leg_speed_max=float(np.abs(dq[:, legs]).max()), leg_speed_limit=gl["leg"]["vmax"],
        leg_speed_p95=float(np.percentile(np.abs(dq[:, legs]), 95)),
        leg_acc_max=float(np.abs(dd[:, legs]).max()), leg_acc_limit=gl["leg"]["amax"],
        waist_speed_max=float(np.abs(dq[:, 0]).max()), arm_speed_max=float(np.abs(dq[:, arms]).max()),
        foot_gap_min_mm=float(min(gap) * 1e3), swing_apex_mm=float(clip.foot_z.max() * 1e3),
        cycle_s=clip.T / clip.fps, cmd=[round(float(x), 4) for x in clip.cmd],
        seam_rad=clip.info.get("wrap_seam_rad"),
    )


# ================================================================================================ library file
def save_clips(path: str, clips: list, axes=None, names=None):
    """Write clips (all with the same T, fps, loop) as one npz. axes = (vx_axis, vy_axis, wz_axis) when the clips form
    a command grid (index = (ix*ny + iy)*nz + iz); otherwise G independent clips on a 1-D axis."""
    T = clips[0].T
    assert all(c.T == T and c.fps == clips[0].fps and c.loop == clips[0].loop for c in clips), "clips must share T/fps/loop"
    ax = axes or (np.arange(len(clips), dtype=float), np.zeros(1), np.zeros(1))
    G_ = len(clips)
    assert G_ == len(ax[0]) * len(ax[1]) * len(ax[2]), "clip count must equal the grid size"
    out = dict(q=np.stack([c.q for c in clips]).astype(np.float32), base=np.stack([c.base for c in clips]).astype(np.float32),
               contact=np.stack([c.contact for c in clips]).astype(np.float32),
               foot_z=np.stack([c.foot_z for c in clips]).astype(np.float32),
               vel=np.stack([c.vel for c in clips]).astype(np.float32), fps=np.int32(clips[0].fps),
               loop=np.bool_(clips[0].loop), cmd=np.stack([c.cmd for c in clips]).astype(np.float32),
               axes_vx=np.asarray(ax[0], np.float32), axes_vy=np.asarray(ax[1], np.float32),
               axes_wz=np.asarray(ax[2], np.float32), period=np.float32(T / clips[0].fps),
               cycle=np.stack([c.cycle for c in clips]).astype(np.float32),
               names=np.array(names or [c.name for c in clips]),
               params_json=np.array(json.dumps([c.params for c in clips])))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(path, **out)
    return path


def save_clip(path: str, clip: Clip):
    return save_clips(path, [clip])


def load_clip(path: str, index: int = 0) -> Clip:
    z = np.load(path, allow_pickle=False)
    params = json.loads(str(z["params_json"]))
    return Clip(name=str(z["names"][index]), fps=int(z["fps"]), loop=bool(z["loop"]), q=z["q"][index].astype(np.float64),
                base=z["base"][index].astype(np.float64), contact=z["contact"][index].astype(np.float64),
                foot_z=z["foot_z"][index].astype(np.float64), vel=z["vel"][index].astype(np.float64),
                params=params[index], info={}, cycle=z["cycle"][index].astype(np.float64))


# ================================================================================================ replay JSON
def clip_json(clip: Clip, seconds: float | None = None) -> dict:
    """Reference as the studio's replay JSON (fps, q, base). A looped clip repeats for `seconds`, the base pose continued
    by the per-cycle displacement (rotating with the cycle yaw)."""
    q, base = clip.q, clip.base
    if clip.loop and seconds:
        reps = int(math.ceil(seconds * clip.fps / clip.T))
        yaw0 = np.unwrap(_quat_yaw(base))
        qs, bs = [], []
        origin, psi = base[0, :3].copy(), 0.0                  # start of cycle r: origin, accumulated yaw
        for r in range(reps):
            c, s = math.cos(psi), math.sin(psi)
            R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            b = base.copy()
            b[:, :3] = origin + (base[:, :3] - base[0, :3]) @ R.T
            yw = yaw0 + psi
            b[:, 3:] = np.stack([np.cos(yw / 2), 0 * yw, 0 * yw, np.sin(yw / 2)], -1)
            qs.append(q)
            bs.append(b)
            origin = origin + R @ clip.cycle[:3]
            psi += clip.cycle[3]
        q, base = np.concatenate(qs), np.concatenate(bs)
    if seconds:
        n = int(round(seconds * clip.fps))
        q, base = q[:n], base[:n]
    return dict(fps=clip.fps, q=np.round(q, 5).tolist(), base=np.round(base, 5).tolist())


# ================================================================================================ open-loop validation
CONFIGS = {   # same physics sets as sim2sim.py
    "train": dict(timestep=0.002, integrator="implicitfast", collisions="feet"),
    "sim2sim": dict(timestep=0.001, integrator="rk4", collisions="all"),
}


def play_open_loop(clip: Clip, seconds: float = 10.0, config: str = "train", latency: float = 0.010, rsi: bool = True,
                   servo=None, record: bool = False, seed: int = 0, dr: dict | None = None):
    """Play the clip's servo targets open loop in CPU MuJoCo through the real servo command path (latency, DS ramp,
    speed cap) and measure: falls, tilt, drift against the reference, foot slip, joint tracking. Needs mujoco + the RL model.
    rsi: start in the reference state (pose, joint and base velocity) at frame 0; otherwise from the home pose."""
    import mujoco

    from . import core, robot
    from . import obs as O
    from .config import ServoCfg
    c = CONFIGS[config]
    integ = {"implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST, "rk4": mujoco.mjtIntegrator.mjINT_RK4}[c["integrator"]]
    zm = robot.build(collisions=c["collisions"], timestep=c["timestep"], integrator=integ)
    sv = servo or ServoCfg.load()
    m = zm.model
    if dr:
        for k, v in dr.items():
            if k == "foot_friction":
                m.geom_friction[:, 0] = np.where(m.geom_contype > 0, v, m.geom_friction[:, 0])
            elif k == "kp_scale":
                m.actuator_gainprm[zm.act_ids, 0] *= v
                m.actuator_biasprm[zm.act_ids, 1] *= v
            elif k == "mass_scale":
                m.body_mass[:] *= v
                m.body_inertia[:] *= v
    core_dr = None
    _apply_servo(zm, sv)
    d = mujoco.MjData(m)
    nsub = int(round(clip.fps ** -1 / m.opt.timestep))
    lat = int(round(latency / m.opt.timestep))
    q_ref = clip.q
    n = int(round(seconds * clip.fps))
    idx = np.arange(n) % clip.T if clip.loop else np.minimum(np.arange(n), clip.T - 1)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    q0 = q_ref[0]
    d.qpos[zm.qpos_adr] = q0
    for pa, sa, k in zm.eq_pairs:
        d.qpos[pa] = k * d.qpos[sa]
    yaw0 = float(np.unwrap(_quat_yaw(clip.base))[0])
    d.qpos[3:7] = [math.cos(yaw0 / 2), 0, 0, math.sin(yaw0 / 2)]
    d.qpos[:2] = clip.base[0, :2]
    mujoco.mj_kinematics(m, d)
    d.qpos[2] += core.SOLE_CLEARANCE - min(d.site_xpos[s][2] for s in zm.foot_site_ids)
    if rsi and clip.loop:
        v = clip.vel[0]
        cy, sy = math.cos(yaw0), math.sin(yaw0)
        d.qvel[0], d.qvel[1], d.qvel[2], d.qvel[5] = cy * v[0] - sy * v[1], sy * v[0] + cy * v[1], v[2], v[3]
        dq = (q_ref[1] - q_ref[-1]) * clip.fps / 2
        d.qvel[zm.dof_adr] = dq
        # pins follow their drivers (parallelogram coupling)
        for pa, sa, k in zm.eq_pairs:
            pass
    d.ctrl[zm.act_ids] = q0
    mujoco.mj_forward(m, d)
    qs = core.q_sensor_slice(zm, "q")
    target_prev = q0.copy()
    rec = dict(base=[], q=[], tilt=[], fell_at=None)
    fell_at, post = None, 0
    base_log, yaw_log, tilt_log = [], [], []
    foot_v = []                      # (n, 2) horizontal sole speed, contact flag, yaw rate per foot
    foot_ct = []
    foot_w = []
    track_sq = 0.0
    zlo, zhi = [], []
    for k in range(n):
        target = np.clip(q_ref[idx[k]], zm.lower, zm.upper)
        prof = core.servo_profile(np, target_prev[None], target[None], np.array([lat]), nsub, m.opt.timestep, sv)[0]
        for j in range(nsub):
            d.ctrl[zm.act_ids] = prof[j]
            mujoco.mj_step(m, d)
        target_prev = prof[-1].copy()
        s = d.sensordata
        track_sq += float(np.sum((target_prev - s[qs]) ** 2))
        g = O.gravity_from_quat(zm.sensor(s, "pelvis_quat"))
        tilt = math.degrees(math.acos(np.clip(-g[2], -1, 1)))
        pz = float(zm.sensor(s, "pelvis_pos")[2])
        base_log.append(d.qpos[:7].copy())
        tilt_log.append(tilt)
        fz = np.array([zm.sensor(s, "left_sole_pos")[2], zm.sensor(s, "right_sole_pos")[2]])
        ct = fz < core.CONTACT_Z
        foot_ct.append(ct)
        foot_v.append([np.linalg.norm(zm.sensor(s, f"{sd}_sole_linvel")[:2]) for sd in ("left", "right")])
        foot_w.append(float(d.qvel[5]))
        if record:
            rec["base"].append(d.qpos[:7].copy())
            rec["q"].append(s[qs].copy())
            rec["tilt"].append(tilt)
        if fell_at is None and (math.radians(tilt) > 0.8 or pz < 0.14 or not np.isfinite(d.qpos).all()):
            fell_at = k / clip.fps
            rec["fell_at"] = fell_at
        if fell_at is not None:
            post += 1
            if post > (30 if record else 0):
                break
    base_log = np.array(base_log)
    nrun = len(base_log)
    t_run = nrun / clip.fps
    stop = nrun if fell_at is None else max(int(fell_at * clip.fps), 1)
    out = dict(config=config, seconds=t_run, fell=fell_at is not None, fell_at_s=fell_at,
               tilt_max_deg=float(np.max(tilt_log[:stop])), tilt_mean_deg=float(np.mean(tilt_log[:stop])),
               track_rms_deg=float(math.degrees(math.sqrt(track_sq / max(nrun * 15, 1)))))
    # drift against the reference, in the reference's start heading frame
    yaw_sim = np.unwrap(_quat_yaw(np.concatenate([base_log[:, 3:7][:, [0, 1, 2, 3]]], -1) if False else
                                  np.concatenate([base_log[:, :3], base_log[:, 3:7]], -1)))
    ref_pos, ref_yaw = _ref_track(clip, nrun)
    R0 = _rotz(float(ref_yaw[0]))
    sim_rel = (base_log[:stop, :2] - base_log[0, :2]) @ R0
    ref_rel = (ref_pos[:stop, :2] - ref_pos[0, :2]) @ R0
    sim_yaw = yaw_sim[:stop] - yaw_sim[0]
    ref_yawr = ref_yaw[:stop] - ref_yaw[0]
    T_eff = max(stop / clip.fps, 1e-6)
    out.update(
        ref_disp_xy_mm=[round(float(x) * 1e3, 1) for x in ref_rel[-1]], sim_disp_xy_mm=[round(float(x) * 1e3, 1) for x in sim_rel[-1]],
        drift_err_xy_mm=[round(float(x) * 1e3, 1) for x in (sim_rel[-1] - ref_rel[-1])],
        ref_yaw_deg=float(math.degrees(ref_yawr[-1])), sim_yaw_deg=float(math.degrees(sim_yaw[-1])),
        yaw_err_deg=float(math.degrees(sim_yaw[-1] - ref_yawr[-1])),
        ref_vel=[round(float(x), 4) for x in (ref_rel[-1, 0] / T_eff, ref_rel[-1, 1] / T_eff, ref_yawr[-1] / T_eff)],
        sim_vel=[round(float(x), 4) for x in (sim_rel[-1, 0] / T_eff, sim_rel[-1, 1] / T_eff, sim_yaw[-1] / T_eff)],
        z_mean_mm=float(base_log[:stop, 2].mean() * 1e3))
    fv, fc = np.array(foot_v)[:stop], np.array(foot_ct)[:stop]
    vs = fv[fc]
    steps = max(T_eff / clip.params["step_period"], 1e-6)
    out.update(
        slip_mean_mm_s=float(vs.mean() * 1e3) if vs.size else 0.0, slip_p95_mm_s=float(np.percentile(vs, 95) * 1e3) if vs.size else 0.0,
        slip_per_step_mm=float(fv[fc].sum() / clip.fps * 1e3 / steps) if vs.size else 0.0,
        contact_frac=[round(float(x), 2) for x in fc.mean(0)])
    # ZMP / foot contact agreement with the reference
    ref_ct = clip.contact[idx[:stop]] > 0.5
    out["contact_match"] = float((fc == ref_ct).mean())
    if record:
        rec["base_arr"] = base_log
        out["_rec"] = rec
    return out


def _ref_track(clip: Clip, n: int):
    """Reference pelvis (x, y, z) and unwrapped yaw for n frames, a looped clip continued by its cycle displacement."""
    pos, yaw = clip.base[:, :3], np.unwrap(_quat_yaw(clip.base))
    if not clip.loop:
        i = np.minimum(np.arange(n), clip.T - 1)
        return pos[i], yaw[i]
    ps, ys = [], []
    origin, psi = pos[0].copy(), 0.0
    reps = int(math.ceil(n / clip.T))
    for r in range(reps):
        c, s = math.cos(psi), math.sin(psi)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        ps.append(origin + (pos - pos[0]) @ R.T)
        ys.append(yaw + psi)
        origin = origin + R @ clip.cycle[:3]
        psi += clip.cycle[3]
    return np.concatenate(ps)[:n], np.concatenate(ys)[:n]


def _apply_servo(zm, sv):
    m, a, dd = zm.model, zm.act_ids, zm.dof_adr
    m.actuator_gainprm[a, 0] = sv.kp
    m.actuator_biasprm[a, 1] = -sv.kp
    m.actuator_forcerange[a, 0], m.actuator_forcerange[a, 1] = -sv.force_limit, sv.force_limit
    m.actuator_ctrlrange[a, 0], m.actuator_ctrlrange[a, 1] = zm.lower - 0.2, zm.upper + 0.2
    m.dof_damping[dd], m.dof_armature[dd], m.dof_frictionloss[dd] = sv.damping, sv.armature, sv.frictionloss


# ================================================================================================ library
def feasible_clip(vx: float, vy: float, wz: float, name: str = "cmd", max_leg_speed: float = 5.8, **kw):
    """Loop clip for a body velocity command, shrunk (x0.9 per try) until every foot target is reachable and no leg joint
    needs more than max_leg_speed rad/s (the servo model's cap is 6). Returns (clip, scale actually used)."""
    scale = 1.0
    for _ in range(12):
        p = params_from_command(vx * scale, vy * scale, wz * scale, name=name, **kw)
        try:
            c = make_clip(p)
            legs = [i for i in range(15) if i in (1, 2, 3, 4, 5, 6, 7, 8)]
            sp = np.abs(np.diff(np.concatenate([c.q, c.q[:1]]), axis=0) * c.fps)[:, legs].max()
            if sp <= (max_leg_speed if wz == 0 else KICK_LEG_SPEED):
                c.info["leg_speed_max"] = float(sp)
                return c, scale
        except Exception as e:                                  # IKError: unreachable foot target
            if type(e).__name__ != "IKError":
                raise
        scale *= 0.9
    raise RuntimeError(f"no feasible clip for command {(vx, vy, wz)}")


GRID_AXES = (np.array([-0.08, -0.04, 0.0, 0.04, 0.08]), np.array([-0.04, 0.0, 0.04]), np.array([-WZ_MAX, 0.0, WZ_MAX]))


def build_library(path: str = DEFAULT_LIBRARY, axes=GRID_AXES, verbose=True, **kw):
    """The ZangWalkRef library: one clip per (vx, vy, wz) grid node, all with the same cycle (2 * step_period)."""
    clips, scales = [], []
    t0 = time.time()
    for vx in axes[0]:
        for vy in axes[1]:
            for wz in axes[2]:
                c, sc = feasible_clip(float(vx), float(vy), float(wz), name=f"v{vx:+.2f}_{vy:+.2f}_{wz:+.2f}", **kw)
                clips.append(c)
                scales.append(sc)
                if verbose and sc < 1:
                    print(f"  node ({vx:+.2f}, {vy:+.2f}, {wz:+.2f}) shrunk to x{sc:.2f}")
    save_clips(path, clips, axes=axes)
    if verbose:
        print(f"library {path}: {len(clips)} clips x {clips[0].T} frames, built in {time.time() - t0:.0f} s")
    return clips, scales


def build_clip_files(assets: str = ASSETS):
    """clip_march / clip_walk / clip_side / clip_turn .npz: one looping clip per named gait, for ZangTrack."""
    out = {}
    for g in NAMED:
        c = make_clip(named_params(g))
        out[g] = save_clip(os.path.join(assets, f"clip_{g}.npz"), c)
    return out


# ================================================================================================ validation + CLI
def _row(o):
    keep = ("fell", "fell_at_s", "tilt_max_deg", "tilt_mean_deg", "track_rms_deg", "ref_vel", "sim_vel", "drift_err_xy_mm",
            "yaw_err_deg", "slip_mean_mm_s", "slip_per_step_mm", "contact_match")
    return {k: o[k] for k in keep}


def validate_all(seconds: float = 10.0, out_json: str | None = None, configs=("train", "sim2sim"), library=True, verbose=True):
    """Open-loop MuJoCo validation of the named gaits (steady cycle, reference-state start, and a one-shot from standing)
    and of every library node. Writes a JSON report (assets/gait_validation.json by default)."""
    report = dict(seconds=seconds, named={}, library=[])
    for name in NAMED:
        p = named_params(name)
        c = make_clip(p)
        feas = check_clip(c)
        row = dict(params=dataclasses.asdict(p), feasibility={k: v for k, v in feas.items()})
        for cfg in configs:
            row[f"cycle_{cfg}"] = _row(play_open_loop(c, seconds=seconds, config=cfg))
        n_steps = max(1, int(round((seconds - 1.0) / p.step_period)) - 3)
        cs = make_clip(p, loop=False, n_steps=n_steps)
        for cfg in configs:
            row[f"stand_start_{cfg}"] = _row(play_open_loop(cs, seconds=seconds, config=cfg, rsi=False))
        report["named"][name] = row
        if verbose:
            print(name, {k: row[k] for k in row if k.startswith(("cycle_train", "stand_start_train"))})
    if library:
        z = np.load(DEFAULT_LIBRARY, allow_pickle=False)
        ax = [z["axes_vx"], z["axes_vy"], z["axes_wz"]]
        names = [str(n) for n in z["names"]]
        for i in range(len(names)):
            c = load_clip(DEFAULT_LIBRARY, i)
            o = play_open_loop(c, seconds=seconds, config="train")
            report["library"].append(dict(name=names[i], cmd=[round(float(x), 4) for x in c.cmd], **_row(o)))
        falls = sum(r["fell"] for r in report["library"])
        report["library_falls"] = falls
        if verbose:
            print(f"library: {falls} of {len(names)} nodes fall in {seconds:.0f} s open loop")
    out_json = out_json or os.path.join(ASSETS, "gait_validation.json")
    with open(out_json, "w") as f:
        json.dump(report, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return report


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="gait assets: python -m zang_rl.gaits build | validate")
    ap.add_argument("what", choices=["build", "validate"])
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--no-library", action="store_true")
    a = ap.parse_args(argv)
    if a.what == "build":
        print(build_clip_files())
        build_library()
    else:
        validate_all(a.seconds, library=not a.no_library)


if __name__ == "__main__":
    main()
