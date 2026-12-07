"""Demo build: config/demo.json contract, routine safety (envelope, rate, balance, physics), the engine mirror, the
generated firmware tables and goldens, voice cue timing, and the emulator's DEMO protocol.

    .venv/bin/python -m pytest -q tests/test_demo.py
"""
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from zang_ai import paths
from zang_ai.demo import EV_DONE, IDLE, Demo, Engine, load
from zang_ai.link import zlink as Z
from zang_ai.robot import RobotModel

FW = os.path.join(os.path.dirname(paths.ROOT), "firmware")


@pytest.fixture(scope="module")
def robot():
    return RobotModel()


@pytest.fixture(scope="module")
def demo(robot):
    return Demo(robot.names, robot.home)


# ---- contract -------------------------------------------------------------------------------------------------
def test_twelve_styles_and_unique_names(demo):
    assert len(demo.styles) == 12
    arts = [st.get("art", "cockpit") for st in demo.styles]
    assert arts.count("cockpit") == 5 and {"realistic", "anime", "comic", "pixel", "sketch", "portrait", "clay"} <= set(arts)
    assert all("hud" not in st and st["fx"] in ("none", "stars", "grid") for st in demo.styles), "no overlay layers"
    for key in ("styles", "routines", "lines"):
        names = [x["name"] for x in demo.cfg[key]]
        assert len(names) == len(set(names)), key


def test_mapping_signs_match_the_mjcf(robot, demo):
    """+yaw = chest turns to the robot's left, +sway = weight onto the left foot (signs derived from the MJCF)."""
    q = demo.to_q([10.0, 0.0, 0.0])
    assert np.sign(q[robot.idx["waist_yaw"]] - robot.home[robot.idx["waist_yaw"]]) == robot.anat_sign["gaze"]
    q = demo.to_q([0.0, 3.0, 0.0])
    want = robot.home + np.radians(3.0) * robot._sway_vec(1.0, robot.anat_sign["sway"])
    assert np.allclose(q, want, atol=1e-9)


def test_bob_table_matches_leg_ik():
    r = subprocess.run([sys.executable, os.path.join(paths.ROOT, "tools", "demo_bob_table.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_bob_lowers_the_pelvis_with_feet_flat(robot, demo):
    d = robot.d
    robot.kinematics(demo.to_q([0, 0, 0]), d=d)
    z0 = d.xpos[robot.pelvis][2] - d.xpos[robot.feet["left"]][2]
    R0 = d.xmat[robot.feet["left"]].reshape(3, 3).copy()
    robot.kinematics(demo.to_q([0, 0, 12.0]), d=d)
    z1 = d.xpos[robot.pelvis][2] - d.xpos[robot.feet["left"]][2]
    R1 = d.xmat[robot.feet["left"]].reshape(3, 3)
    assert 10.5 < (z0 - z1) * 1000 < 13.5          # ~12 mm lower
    assert np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))) < 2.0   # foot keeps its attitude


def test_channels_roundtrip(demo):
    for ch in ([12.0, -3.0, 7.5], [-40.0, 8.0, 18.0], [0.0, 0.0, 0.0]):
        assert np.allclose(demo.from_q(demo.to_q(ch)), ch, atol=1e-3)


# ---- routines are safe ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", [r["name"] for r in load()["routines"]])
def test_routine_is_safe(robot, demo, name):
    T, Q, CH, _ = demo.trajectory(name)
    assert np.all(CH >= demo.lo - 1e-6) and np.all(CH <= demo.hi + 1e-6)
    moving = np.ptp(Q, axis=0) > 1e-9
    allowed = {robot.idx[j] for j, _ in demo.cfg["mapping"]["yaw"] + demo.cfg["mapping"]["sway"]}
    allowed |= {robot.idx[j] for j in demo.cfg["mapping"]["bob"]}
    assert set(np.flatnonzero(moving)) <= allowed, "only torso + pelvis joints may move"
    assert np.all(Q >= robot.lower) and np.all(Q <= robot.upper)
    vel = np.abs(np.diff(Q, axis=0)) / np.diff(T)[:, None]
    assert np.all(vel <= robot.vmax * 0.95), f"joint speed {vel.max(0)} vs {robot.vmax}"
    _, margin = robot.com_margin(Q[::5])
    assert margin.min() >= robot.motion["balance"]["min_margin_mm"]
    assert np.allclose(Q[-1], robot.home, atol=1e-6), "every routine ends back home"


def test_routines_pass_the_physics_twin(robot, demo):
    from zang_ai.sim.twin import PhysicsTwin, report
    tw = PhysicsTwin(robot)
    for r in demo.routines:
        sim = tw.simulate(demo.trajectory(r["name"])[1], 50)
        rep = report(tw, sim)
        assert rep["pass"], (r["name"], rep)


def test_gain_scales_and_clamps(demo):
    e = Engine(demo)
    e.set_gain(0.5)
    e.play(demo.routine_id("scan"), 0)
    e.tick(2500 + demo.blend_in_ms)   # past the blend: plain routine value * gain
    raw = demo.eval(demo.routines[demo.routine_id("scan")], 2500 + demo.blend_in_ms)
    assert np.allclose(e.cur, demo.apply(0.5, raw))


def test_stop_eases_home_and_reports(demo):
    e = Engine(demo)
    e.play(demo.routine_id("combat"), 0)
    for t in range(0, 3001, 20):
        e.tick(t)
    e.stop(3000)
    evs = 0
    for t in range(3000, 3000 + demo.stop_ms + 40, 20):
        ev, _ = e.tick(t)
        evs |= ev
    assert e.mode == IDLE and np.allclose(e.cur, 0) and evs & 2


def test_one_shot_reports_done(demo):
    e = Engine(demo)
    r = demo.routine_id("greet")
    e.play(r, 0)
    done = [t for t in range(0, demo.routines[r]["duration_ms"] + 100, 20) if e.tick(t)[0] & EV_DONE]
    assert done == [demo.routines[r]["duration_ms"]]


def test_voice_cues_do_not_overlap():
    idx = os.path.join(paths.OUT, "sdcard", "zang", "demo", "index.json")
    if not os.path.exists(idx):
        pytest.skip("voices not rendered (tools/gen_demo_voices.py)")
    secs = {k: v["seconds"] for k, v in json.load(open(idx)).items()}
    for r in load()["routines"]:
        cues = sorted(r["cues"])
        for (ta, a), (tb, _) in zip(cues, cues[1:] + ([[cues[0][0] + r["duration_ms"], ""]] if r["loop"] and cues else [])):
            assert ta + secs[a] * 1000 <= tb + 50, f"{r['name']}: {a} still speaking at {tb} ms"


# ---- firmware side is generated from the same file -------------------------------------------------------------
def test_firmware_tables_up_to_date():
    r = subprocess.run([sys.executable, os.path.join(FW, "tools", "gen_demo.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_engine_goldens_up_to_date(demo):
    path = os.path.join(FW, "zang_p4", "components", "demo", "test", "demo_goldens.json")
    g = json.load(open(path))
    sys.path.insert(0, os.path.join(paths.ROOT, "tools"))
    from gen_demo_goldens import run  # noqa: E402
    for case in g["cases"][:4] + g["cases"][-1:]:
        script = {}
        for t, op, a in case["script"]:
            script.setdefault(t, []).append(("play", int(a)) if op == 0 else ("stop",) if op == 1 else ("gain", a))
        assert run(demo, script, case["ticks"][-1][0]) == [list(x) for x in case["ticks"]], case["name"]


# ---- protocol ---------------------------------------------------------------------------------------------------
def test_demo_codec():
    assert Z.demo(Z.DEMO_PLAY, 3, Z.DEMO_MUTE) == bytes([1, 3, 1])
    with pytest.raises(Z.ZLinkError):
        Z.demo(9)
    assert Z.display_mode(Z.DISPLAY_COCKPIT, 4)[:1] == b"\x05"


def test_emulator_demo_roundtrip(robot):
    from zang_ai.link.client import RobotLink
    from zang_ai.link.emulator import Emulator
    emu = Emulator(robot, 4297, demo=True)
    stop = threading.Event()
    threading.Thread(target=emu.serve, args=(stop,), daemon=True).start()
    link = RobotLink("127.0.0.1", 4297)
    try:
        link.connect()
        assert link.is_demo
        assert link.demo_style(7) == 0 and link.demo_style(200) == 2
        assert link.demo_play(load()["routines"].index(next(r for r in load()["routines"] if r["name"] == "scan"))) == 0
        time.sleep(1.5)
        assert abs(np.degrees(link.state.q_cmd[robot.idx["waist_yaw"]])) > 3.0      # the torso is turning
        assert link.state.display_mode == Z.DISPLAY_COCKPIT
        link.targets(robot.home, 200)                                                 # host takes over
        time.sleep(0.2)
        kinds = [d[0] for k, d in link.events if k == Z.EV_DEMO]
        assert Z.DEMO_EV_STYLE in kinds and Z.DEMO_EV_STARTED in kinds and Z.DEMO_EV_STOPPED in kinds
        link.estop()
        time.sleep(0.1)
        assert link.demo_play(0) == 1                                                 # refused while e-stopped
    finally:
        stop.set()
        link.close()
        emu.sock.close()


def test_demo_calibration_windows():
    """demo.json calibration: home and every show pose lie inside the servo travel; dial angles are 0..360."""
    import numpy as np
    from zang_ai import demo as dm
    from zang_ai.robot import RobotModel
    from zang_ai.show import Show
    r = RobotModel()
    cfg = dm.load()
    lo, hi = dm.calib_limits(cfg, r.names)
    assert np.all(lo <= r.home + 1e-9) and np.all(r.home <= hi + 1e-9)
    for n in r.names:
        c = cfg["calibration"]["joints"][n]
        assert 0 <= c["min"] <= c["s0"] <= c["max"] <= 360
    # the show is calibration-free (model angles; the firmware maps them to the servos)
    s = Show(r)
    _, Q, _ = s.build(0)
    assert s.clipped[0] == 0
