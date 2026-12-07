"""ZLink over USB serial: target parsing, port listing, the stream parser against console noise, and a full session with the
studio's RobotLink over a pseudo-terminal (the emulator stands in for the robot's USB-Serial-JTAG port, with log lines
interleaved between its frames like the real port).

    .venv/bin/python -m pytest -q tests/test_serial_link.py
"""
import os
import threading
import time

import numpy as np
import pytest

from zang_ai.link import zlink as Z
from zang_ai.link.client import RobotLink, list_serial_ports, serial_target
from zang_ai.robot import RobotModel


def test_serial_target_parsing():
    assert serial_target("127.0.0.1") is None
    assert serial_target("zang.local") is None
    assert serial_target("serial:/dev/ttyACM0") == "/dev/ttyACM0"
    assert serial_target("/dev/ttyUSB3") == "/dev/ttyUSB3"
    assert serial_target("COM7") == "COM7"


def test_list_serial_ports_shape():
    for p in list_serial_ports():
        assert set(p) >= {"device", "description", "vid", "pid", "serial", "espressif"}


def test_stream_parser_survives_console_noise():
    """Log lines (one containing the magic, plus a version-1 fake header that claims a long payload) between frames."""
    wire, want = b"", []
    for i in range(40):
        wire += b"I (%d) link: ZLink USB host active\r\n" % (1000 + i)
        if i % 9 == 4 and i < 25:
            wire += bytes([0x5A, 0x4C, 0x01, 0x03, 0x00, 0x00, 0xB0, 0x02])
        pl = bytes((i * 7 + k) & 0xFF for k in range(4 + i % 30))
        wire += Z.frame(Z.PING, pl, i)
        want.append((Z.PING, i, pl))
    parser, got, pos = Z.StreamParser(), [], 0
    rng = np.random.default_rng(1)
    while pos < len(wire):
        k = int(rng.integers(1, 24))
        got += parser.feed(wire[pos:pos + k])
        pos += k
    assert got == want


@pytest.fixture()
def pty_robot():
    """An emulated demo robot behind a pseudo-terminal; yields the path to connect to."""
    from zang_ai.link.emulator import Emulator
    robot = RobotModel()
    emu = Emulator(robot, 0, demo=True)
    emu.noise = True
    master, slave = os.openpty()
    stop = threading.Event()
    th = threading.Thread(target=emu.serve_serial, args=(master, stop), daemon=True)
    th.start()
    try:
        yield os.ttyname(slave), robot
    finally:
        stop.set()
        th.join(2)
        emu.sock.close()
        os.close(master)
        os.close(slave)


def test_usb_session_over_pty(pty_robot):
    path, robot = pty_robot
    link = RobotLink("serial:" + path)
    assert link.transport == "usb"
    try:
        info = link.connect()
        assert info["name"].startswith("zang") and link.is_demo
        assert link.demo_style(7) == 0 and link.demo_style(200) == 2        # ACKs come back through the noisy stream
        assert link.demo_play(2) == 0                                         # routine 2 = "scan": the torso turns
        time.sleep(1.5)
        assert link.state is not None                                         # STATE arrives (host has spoken: active)
        assert abs(np.degrees(link.state.q_cmd[robot.idx["waist_yaw"]])) > 3.0
        assert link.state.display_mode == Z.DISPLAY_COCKPIT
        n0 = link.stats["rx_frames"]
        time.sleep(4.0)                                                       # idle > the robot's 3 s activity window
        assert link.stats["rx_frames"] - n0 > 100, "STATE must keep flowing: the keepalive PING holds the port active"
        link.estop()
        time.sleep(0.2)
        assert link.demo_play(0) == 1                                         # refused while e-stopped
    finally:
        link.close()


def test_connect_reports_a_missing_port():
    with pytest.raises(OSError, match="cannot open"):
        RobotLink("serial:/dev/ttyACM_nonexistent").connect()


def test_connect_times_out_on_a_silent_port():
    """A port that opens but never answers (wrong firmware): a clear timeout, not a hang."""
    master, slave = os.openpty()
    try:
        link = RobotLink("serial:" + os.ttyname(slave))
        t0 = time.time()
        with pytest.raises(TimeoutError, match="HELLO_ACK"):
            link.connect(timeout=1.0)
        assert time.time() - t0 < 4
    finally:
        os.close(master)
        os.close(slave)
