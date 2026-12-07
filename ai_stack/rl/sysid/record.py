"""Drive ONE joint over ZLink through BAM's trajectories and write BAM raw logs.

Per sample (one STATE message): timestamp (s, robot clock, starts at 0), position (rad, bench frame: 0 = arm hanging
down), speed (rad/s, finite difference), load (0, unavailable), input_volts (STATE vbat), temp (STATE temp_max_c),
goal_position (rad, bench frame; the firmware's q_cmd, i.e. AFTER its joint-limit and rate limiter, which is what the
servo actually receives), goal_requested (what we asked for), torque_enable (STATE flag bit0).
The file layout is the one bam.dynamixel.record / bam.feetech.record write (docs: "Raw data format"), so bam.process,
bam.jitter, bam.plot and bam.fit read it unchanged.

STATE rate: the firmware accepts CMD SET_RATE up to 100 Hz (ZLink.md, app.c; default 50). That is the fastest rate it
offers, and we ask for it. The emulator ignores SET_RATE and stays at 50 Hz.
Torque release (lift_and_drop, nothing): ZLink has no plain torque-off, so we use CMD ESTOP (torque off, latched) and
CMD TORQUE_ON afterwards. Check the firmware's TORQUE_ON behaviour on the bench first (README, Safety).
"""
import datetime
import json
import os
import threading
import time

import numpy as np

from bam.trajectory import trajectories

from zang_ai.link import zlink as Z
from zang_ai.link.client import RobotLink

CMD_SET_RATE = 5


class SingleJointBench:
    """One joint on the bench. sign/zero_rad map the bench frame (0 = hanging, + = lifts the arm) to the model angle."""

    def __init__(self, host="127.0.0.1", port=4210, joint="left_elbow", sign=1, zero_deg=0.0, amp_scale=0.9,
                 cmd_dt=0.01, move_ms=None, state_hz=100, rest_s=2.0):
        from zang_ai.robot import RobotModel
        self.robot = RobotModel()
        self.j = self.robot.idx[joint]
        self.joint = joint
        self.sign, self.zero = float(sign), np.radians(zero_deg)
        self.amp_scale = amp_scale
        self.cmd_dt = cmd_dt
        self.move_ms = int(round(cmd_dt * 1000)) if move_ms is None else move_ms
        self.state_hz = state_hz
        self.rest_s = rest_s
        self.link = RobotLink(host, port)
        self.rows = []
        self._lock = threading.Lock()
        self.q_hold = self.robot.home.copy()

    # ---- helpers ------------------------------------------------------------------------------------------
    def to_model(self, bench):
        return self.zero + self.sign * bench

    def to_bench(self, model):
        return self.sign * (model - self.zero)

    def lo_hi_bench(self):
        a, b = self.to_bench(self.robot.lower[self.j]), self.to_bench(self.robot.upper[self.j])
        return min(a, b), max(a, b)

    def _send_goal(self, bench, move_ms=None):
        q = self.q_hold.copy()
        q[self.j] = self.to_model(bench)
        self.link._send(Z.JOINT_TARGETS, Z.joint_targets(q, 0, 1 << self.j, self.move_ms if move_ms is None else move_ms))

    def _on_state(self, s):
        with self._lock:
            self.rows.append((time.perf_counter(), s.t_robot_ms, float(s.q_meas[self.j]), float(s.q_cmd[self.j]),
                              int(s.flags & 1), s.vbat_mv / 1000.0, int(s.temp_max_c)))

    def connect(self):
        info = self.link.connect()
        self.link.on_state = self._on_state
        self.link._send(Z.CMD, Z.cmd(CMD_SET_RATE, bytes([min(100, int(self.state_hz))])))
        self.link.torque_on()
        self.link.targets(self.robot.home, 800)
        time.sleep(1.0)
        # everything else stays where it is: from now on only this joint is addressed (mask)
        st = self.link.state
        if st is not None and not np.isnan(st.q_meas).any():
            self.q_hold = st.q_meas.copy()
        return info

    def close(self):
        self.link.close()

    # ---- one recording ------------------------------------------------------------------------------------
    def record(self, trajectory, mass, length, arm_mass, kp, vin=None, logdir="data_raw", note=""):
        tr = trajectories[trajectory]
        lo, hi = self.lo_hi_bench()
        goal_of = lambda t: float(np.clip(tr(t)[0] * self.amp_scale, lo, hi))
        # 1. pre-hold at the first goal, torque on (BAM: 1 s)
        self.link.torque_on()
        self._send_goal(goal_of(0.0), 600)
        time.sleep(1.0)
        # 2. play
        with self._lock:
            self.rows.clear()
        req = []
        t_start = time.perf_counter()
        next_t = t_start
        enabled = True
        while True:
            now = time.perf_counter()
            t = now - t_start
            if t >= tr.duration:
                break
            g, en = tr(t)
            if en != enabled:
                if en:
                    self.link.torque_on()
                else:
                    self.link.estop()
                enabled = en
            if en:
                self._send_goal(goal_of(t))
            req.append((now, goal_of(t)))
            next_t += self.cmd_dt
            time.sleep(max(0.0, next_t - time.perf_counter()))
        with self._lock:
            rows = list(self.rows)
        # 3. return to rest hanging, gently, torque back on
        self._recover()
        return self._to_log(rows, req, trajectory, mass, length, arm_mass, kp, vin, logdir, note)

    def _recover(self):
        time.sleep(self.rest_s)  # let the arm stop swinging after a torque release
        self.link.torque_on()
        st = self.link.state
        if st is not None and not np.isnan(st.q_meas[self.j]):
            self._send_goal(float(self.to_bench(st.q_meas[self.j])), 50)
            time.sleep(0.1)
        self._send_goal(0.0, 1500)
        time.sleep(1.7)

    def _to_log(self, rows, req, trajectory, mass, length, arm_mass, kp, vin, logdir, note):
        rows = [r for r in rows if not (np.isnan(r[2]) or np.isnan(r[3]))]
        if len(rows) < 20:
            raise RuntimeError(f"only {len(rows)} usable STATE samples: is the servo bus read working?")
        t_host = np.array([r[0] for r in rows])
        t_rob = (np.array([r[1] for r in rows], float) - rows[0][1]) / 1000.0
        # robot ms wraps are impossible in 6 s; use the robot clock (jitter-free), fall back to host clock if stuck
        t = t_rob if np.all(np.diff(t_rob) >= 0) and t_rob[-1] > 1.0 else t_host - t_host[0]
        pos = self.to_bench(np.array([r[2] for r in rows]))
        goal = self.to_bench(np.array([r[3] for r in rows]))
        tg = np.array([r[0] for r in req]) - req[0][0]
        goal_req = np.interp(t_host - req[0][0], tg, [r[1] for r in req])
        order = np.argsort(t, kind="stable")
        keep = np.concatenate([[True], np.diff(t[order]) > 0])  # strictly increasing timestamps (bam.process divides by dt)
        idx = order[keep]
        t, pos, goal, goal_req = t[idx], pos[idx], goal[idx], goal_req[idx]
        speed = np.gradient(pos, t)
        volts = np.array([rows[i][5] for i in idx])
        temp = np.array([rows[i][6] for i in idx])
        en = np.array([rows[i][4] for i in idx])
        vin_log = float(np.median(volts[volts > 1.0])) if np.any(volts > 1.0) else (7.4 if vin is None else vin)
        data = {"mass": float(mass), "arm_mass": float(arm_mass), "length": float(length), "kp": kp,
                "vin": float(vin if vin is not None else vin_log), "motor": "ds_r003g", "trajectory": trajectory,
                "entries": [{"timestamp": float(t[k] - t[0]), "position": float(pos[k]), "speed": float(speed[k]),
                             "load": 0.0, "input_volts": float(volts[k]), "temp": float(temp[k]),
                             "goal_position": float(goal[k]), "goal_requested": float(goal_req[k]),
                             "torque_enable": bool(en[k])} for k in range(len(t))],
        }
        os.makedirs(logdir, exist_ok=True)
        name = f"{datetime.datetime.now().strftime('%Y-%m-%d_%Hh%Mm%S_%f')}_{trajectory}_kp{kp}_m{mass}_l{length}.json"
        path = os.path.join(logdir, name)
        with open(path, "w") as fh:
            json.dump(data, fh)
        rate = (len(t) - 1) / (t[-1] - t[0])
        meta = {"joint": self.joint, "sign": self.sign, "zero_deg": float(np.degrees(self.zero)),
                "amp_scale": self.amp_scale, "state_rate_hz": round(float(rate), 1), "samples": int(len(t)),
                "note": note, "source": "zlink"}
        with open(path[:-5] + ".meta.txt", "w") as fh:
            json.dump(meta, fh)
        return path, meta
