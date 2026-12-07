"""The demo show (zang_ai/show.py, tools/gen_show.py): joint signs against the MJCF, every movement safe (limits, speed,
balance, physics twin, home to home), the SD files, and DEMO SHOW through the emulator.

    .venv/bin/python -m pytest -q tests/test_show.py
"""
import os
import threading
import time

import mujoco
import numpy as np
import pytest

from zang_ai import paths
from zang_ai.link import zlink as Z
from zang_ai.robot import RobotModel
from zang_ai.show import HOME, MOVES, SPEED_MARGIN, UP, Show

SHOW_DIR = os.path.join(paths.OUT, "sdcard", "zang", "show")
MJCF = os.path.join(os.path.dirname(paths.ROOT), "zang_description", "mjcf", "scene.xml")


@pytest.fixture(scope="module")
def robot():
    return RobotModel()


@pytest.fixture(scope="module")
def show(robot):
    return Show(robot)


def _hand_tips(robot, q):
    """Forearm tip of each arm relative to the chest, in the MJCF (x forward, y left, z up)."""
    m = mujoco.MjModel.from_xml_path(MJCF)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    for j, name in enumerate(robot.names):
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q[j]
    mujoco.mj_kinematics(m, d)
    ch = d.xpos[m.body("chest").id]
    out = []
    for side in ("left", "right"):
        b = m.body(f"{side}_hand").id
        out.append(d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([0, 0, -0.06]) - ch)
    return out


def test_sixteen_movements_basic_to_long(show):
    assert 10 <= len(show.moves) <= 20
    assert len({m["name"] for m in show.moves}) == len(show.moves)
    secs = [show.build(i)[0][-1] for i in range(len(show.moves))]
    assert secs[0] < 8 and secs[-1] > 20, "starts with short movements, ends with the long finale"


def test_arm_signs_match_the_mjcf(robot, show):
    """'Hand up' raises the robot's own hand on the named side; 'forward' reaches toward the front (the pilot on the
    display mirrors these joints, so this is what makes the pilot lift the same hand as the robot)."""
    rest_l, rest_r = _hand_tips(robot, show.pose_to_q([0, 0, 0, 0, 0, 0, 0, 0, 0]))
    up_l, still_r = _hand_tips(robot, show.pose_to_q([0, 0, 0, *UP, 0, 0, 0]))
    assert up_l[2] > rest_l[2] + 0.08 and up_l[1] > rest_l[1]          # left hand up, on the left (+y)
    assert np.allclose(still_r, rest_r, atol=1e-6)                      # the right arm did not move
    _, up_r = _hand_tips(robot, show.pose_to_q([0, 0, 0, 0, 0, 0, *UP]))
    assert up_r[2] > rest_r[2] + 0.08 and up_r[1] < rest_r[1]          # right hand up, on the right (-y)
    fwd_l, _ = _hand_tips(robot, show.pose_to_q([0, 0, 0, 80, 0, 0, 0, 0, 0]))
    assert fwd_l[0] > rest_l[0] + 0.08                                  # forward = toward the audience


@pytest.mark.parametrize("i", range(len(MOVES)))
def test_movement_is_safe(robot, show, i):
    T, Q, V = show.build(i)
    assert np.allclose(Q[0], robot.home, atol=1e-9) and np.allclose(Q[-1], robot.home, atol=1e-9), "home to home"
    assert np.all(Q >= robot.lower) and np.all(Q <= robot.upper)
    ratio = np.abs(np.diff(Q, axis=0)) / np.diff(T)[:, None] / robot.vmax
    assert ratio.max() <= SPEED_MARGIN + 0.02, f"{MOVES[i][0]}: joint speed {ratio.max():.2f} x vmax"
    _, margin = robot.com_margin(Q[::5])
    assert margin.min() >= robot.motion["balance"]["min_margin_mm"]


def test_show_passes_the_physics_twin(robot, show):
    from zang_ai.sim.twin import PhysicsTwin, report
    tw = PhysicsTwin(robot)
    for i, m in enumerate(show.moves):
        rep = report(tw, tw.simulate(show.build(i)[1], 50))
        assert rep["pass"], (m["name"], rep)


def test_min_seconds_holds_home(show):
    T, Q, _ = show.build(0, min_seconds=12.0)
    assert T[-1] >= 12.0 and np.allclose(Q[-1], Q[-50])


@pytest.mark.skipif(not os.path.exists(os.path.join(SHOW_DIR, "show.txt")), reason="run tools/gen_show.py first")
def test_sd_files_match_the_show(show):
    from zang_ai.motion.export import read_zact
    lines = [ln for ln in open(os.path.join(SHOW_DIR, "show.txt")).read().splitlines() if ln and not ln.startswith("#")]
    assert len(lines) == len(show.moves)
    for i, ln in enumerate(lines):
        f, title = ln.split("|")
        assert f == show.file_name(i) + ".zact" and title == show.moves[i]["title"]
        assert len(f) < 40 and len(title) < 24, "firmware ShowItem buffers"
        z = read_zact(os.path.join(SHOW_DIR, f))
        T, Q, _ = show.build(i, min_seconds=float(z["t"][-1]))
        assert len(z["t"]) == len(T) and np.allclose(z["q"], Q, atol=2e-4), f"{f} is stale: run tools/gen_show.py"
        assert z["audio"] == show.file_name(i) + ".wav" and os.path.exists(os.path.join(SHOW_DIR, z["audio"]))


def test_demo_show_codec():
    assert Z.demo(Z.DEMO_SHOW, Z.DEMO_SHOW_FIRST, Z.DEMO_ONCE) == bytes([5, 255, 2])
    with pytest.raises(Z.ZLinkError):
        Z.demo(6)


def test_emulator_plays_the_show(robot):
    from zang_ai.link.client import RobotLink
    from zang_ai.link.emulator import Emulator
    emu = Emulator(robot, 4298, demo=True)
    stop = threading.Event()
    threading.Thread(target=emu.serve, args=(stop,), daemon=True).start()
    link = RobotLink("127.0.0.1", 4298)
    try:
        link.connect()
        link.estop()
        time.sleep(0.1)
        assert link.demo_show(0, once=True) == 1                 # torque off / estop: refused
        link.torque_on() if hasattr(link, "torque_on") else link.cmd(Z.CMD_TORQUE_ON)
        time.sleep(0.1)
        assert link.demo_show(200) == 2                          # no such item
        assert link.demo_show(0, once=True) == 0                 # 01 hello: the left hand waves
        time.sleep(1.6)
        li = robot.idx["left_shoulder_roll"]
        assert np.degrees(link.state.q_cmd[li] - robot.home[li]) > 30
        kinds = [d[:2] for k, d in link.events if k == Z.EV_DEMO]
        assert (Z.DEMO_EV_SHOW, 0) in [tuple(x) for x in kinds]
        assert link.demo_stop() == 0
        time.sleep(1.5)
        assert np.allclose(link.state.q_cmd, robot.home, atol=0.02)   # eased home
    finally:
        stop.set()
        time.sleep(0.05)
        link.close()
        emu.sock.close()


def test_home_pose_is_all_zero():
    assert HOME == {"yaw": 0.0, "sway": 0.0, "bob": 0.0, "L": (0.0, 0.0, 0.0), "R": (0.0, 0.0, 0.0)}
