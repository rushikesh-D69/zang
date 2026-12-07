"""The simulator side of ASAP: Zang's CPU MuJoCo model driven through the SAME command path as the envs, rolled out
from logged states in parallel C threads (mujoco.rollout), with no randomisation, pushes or sensor noise.

What a logged window gives us: the measured joint angles and velocity estimate (what the robot reads; hardware v0.0.1 has
no IMU, so the base pose and velocity are NOT observed). The base is therefore placed the way a standing robot has it:
yaw 0, feet flat, lowest sole SOLE_CLEARANCE above the floor, zero velocity; the parallelogram passive joints follow the
equality couplings. This is the main modelling error of the one-step predictor, and it is the same before and after the
delta, so the before/after comparison stays fair.

One window = start state + the previous joint target + H actions (already including the delta). `predict` returns the
joint angles the robot would READ after each of the H control steps (same bus read delay as obs.py: the angle
`read_delay_s` before the end of the step). `jacobian` adds forward finite differences with respect to every action of the
window; train_delta.py uses them for a Gauss-Newton fit of the delta network (MuJoCo is not differentiable).
"""
from __future__ import annotations

import dataclasses
import os
import sys

import mujoco
import numpy as np
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))
RL = os.path.dirname(HERE)
if RL not in sys.path:
    sys.path.insert(0, RL)

from zang_rl import core, robot  # noqa: E402
from zang_rl.config import EnvCfg, ServoCfg  # noqa: E402


class AsapSim:
    def __init__(self, servo: ServoCfg | None = None, latency_s: float = 0.0, read_delay_s: float = 0.006,
                 nthread: int | None = None, ctrl_dt: float = 0.02, action_scale: float = 0.3):
        self.cfg = EnvCfg(task="stand", nworld=1, ctrl_dt=ctrl_dt, action_scale=action_scale,
                          servo=servo or ServoCfg.load())
        self.zm = zm = robot.build()
        self.m = m = zm.model
        self.dt = float(m.opt.timestep)
        self.nsub = int(round(ctrl_dt / self.dt))
        self.nj = zm.nj
        sv = self.cfg.servo
        a, d = zm.act_ids, zm.dof_adr
        m.actuator_gainprm[a, 0] = sv.kp
        m.actuator_biasprm[a, 1] = -sv.kp
        m.actuator_forcerange[a] = [-sv.force_limit, sv.force_limit]
        m.dof_damping[d] = sv.damping
        m.dof_armature[d] = sv.armature
        m.dof_frictionloss[d] = sv.frictionloss
        self.lat_sub = int(round(latency_s / self.dt))
        self.read_sub = int(np.clip(round(read_delay_s / self.dt), 0, self.nsub - 1))
        nthread = nthread or max(1, (os.cpu_count() or 2) // 2)
        self.datas = [mujoco.MjData(m) for _ in range(nthread)]
        self.roller = rollout.Rollout(nthread=nthread)
        self.spec = mujoco.mjtState.mjSTATE_FULLPHYSICS
        self.nstate = mujoco.mj_stateSize(m, self.spec)
        self.scratch = mujoco.MjData(m)
        # passive (parallelogram) joints: dof address, driving servo index, coupling
        self.passive = []
        for p, s, k in zm.eq_pairs:
            jid = int(np.flatnonzero(m.jnt_qposadr == p)[0])
            drv = int(np.flatnonzero(zm.qpos_adr == s)[0]) if s in zm.qpos_adr else None
            self.passive.append((p, int(m.jnt_dofadr[jid]), s, k, drv))
        self.home_target = zm.home_q

    # ---- states ---------------------------------------------------------------------------------------------------
    def init_states(self, q, dq):
        """q, dq (N, 15) servo joint angles / velocities -> FULLPHYSICS states (N, nstate), base placed standing."""
        zm, m, d = self.zm, self.m, self.scratch
        q, dq = np.atleast_2d(q), np.atleast_2d(dq)
        N = len(q)
        out = np.zeros((N, self.nstate))
        base_pos = zm.home_qpos.copy()
        for i in range(N):
            qp = base_pos.copy()
            qp[zm.qpos_adr] = q[i]
            qv = np.zeros(m.nv)
            qv[zm.dof_adr] = dq[i]
            for p, pd, s, k, drv in self.passive:
                qp[p] = k * qp[s]
                qv[pd] = k * qv[zm.dof_adr[drv]] if drv is not None else 0.0
            d.qpos[:] = qp
            mujoco.mj_kinematics(m, d)
            qp[2] += core.SOLE_CLEARANCE - min(d.site_xpos[s][2] for s in zm.foot_site_ids)
            out[i, 1:1 + m.nq] = qp
            out[i, 1 + m.nq:1 + m.nq + m.nv] = qv
        return out

    # ---- prediction -----------------------------------------------------------------------------------------------
    def controls(self, target_prev, actions):
        """Per-substep ctrl (N, H*nsub, nu) for H actions, through the env's command path (latency, ramp, speed cap)."""
        zm, cfg = self.zm, self.cfg
        N, H = actions.shape[:2]
        ctrl = np.zeros((N, H * self.nsub, self.m.nu))
        prev = target_prev
        lat = np.full(N, self.lat_sub)
        for h in range(H):
            tgt = core.action_to_target(np, zm, cfg, actions[:, h])
            prof = core.servo_profile(np, prev, tgt, lat, self.nsub, self.dt, cfg.servo)
            ctrl[:, h * self.nsub:(h + 1) * self.nsub][:, :, zm.act_ids] = prof
            prev = prof[:, -1]
        return ctrl

    def predict(self, states, target_prev, actions, chunk=2500):
        """states (N, nstate), target_prev (N, 15), actions (N, H, 15) -> q read after each step (N, H, 15)."""
        N, H = actions.shape[:2]
        out = np.zeros((N, H, self.nj))
        idx = np.array([h * self.nsub + self.nsub - 1 - self.read_sub for h in range(H)])
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            ctrl = self.controls(target_prev[a:b], actions[a:b])
            st, _ = self.roller.rollout(self.m, self.datas, states[a:b], ctrl, control_spec=mujoco.mjtState.mjSTATE_CTRL,
                                        nstep=H * self.nsub)
            out[a:b] = st[:, idx][:, :, 1:1 + self.m.nq][:, :, self.zm.qpos_adr]
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def jacobian(self, states, target_prev, actions, eps=0.02, chunk=40):
        """Forward finite differences. -> f0 (N,H,15), J (N,H,15,H*15): d q_pred[h, j] / d actions.reshape(N, H*15)."""
        N, H, nj = actions.shape
        K = H * nj
        f0 = self.predict(states, target_prev, actions)
        J = np.zeros((N, H, nj, K))
        for a in range(0, N, chunk):
            b = min(a + chunk, N)
            n = b - a
            acts = np.repeat(actions[a:b], K, axis=0).reshape(n * K, H, nj)
            pert = np.tile(np.eye(K) * eps, (n, 1)).reshape(n * K, H, nj)
            f = self.predict(np.repeat(states[a:b], K, axis=0), np.repeat(target_prev[a:b], K, axis=0), acts + pert)
            J[a:b] = ((f.reshape(n, K, H, nj) - f0[a:b, None]) / eps).transpose(0, 2, 3, 1)
        return f0, J

    def clone_servo(self, **changes):
        return dataclasses.replace(self.cfg.servo, **changes)
