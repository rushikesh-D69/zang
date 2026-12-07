"""DS-R003G pendulum bench recorder (BAM protocol) over ZLink. Writes BAM raw logs.

    # show the protocol (loads, kp sweep, trajectories) and the torque margins
    rl/.venv/bin/python tools/servo_bench.py plan
    # one recording (robot or `make emulator`)
    rl/.venv/bin/python tools/servo_bench.py record --host zang.local --joint left_elbow --mass 0.5 --length 0.10 \
        --arm-mass 0.03 --kp 32 --trajectory sin_sin --logdir sysid/data_raw
    # a whole session for one load (kp x trajectory, BAM all_record order)
    rl/.venv/bin/python tools/servo_bench.py session --host zang.local --joint left_elbow --mass 0.5 --length 0.10 ...
    # exercise the pipeline against an in-process emulator (NOT real data)
    rl/.venv/bin/python tools/servo_bench.py emulate --logdir sysid/data_raw_emulator

Use the interpreter of ai_stack/rl/.venv (BAM, mujoco, torch are installed there; zang_ai needs only numpy + mujoco).
See ai_stack/rl/sysid/README.md for the physical bench and the safety rules.
"""
import argparse
import os
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
AI = os.path.dirname(HERE)
sys.path[:0] = [AI, os.path.join(AI, "rl")]

from sysid import ds_actuator, protocol  # noqa: E402

ds_actuator.register()


def _bench(a):
    from sysid.record import SingleJointBench
    return SingleJointBench(a.host, a.port, a.joint, sign=a.sign, zero_deg=a.zero_deg, amp_scale=a.amp_scale,
                            cmd_dt=a.cmd_dt, state_hz=a.state_hz, rest_s=a.rest_s)


def cmd_plan(a):
    print(f"BAM protocol for the DS-R003G (BAM all_record scheme): {len(protocol.session_plan())} logs, "
          f"{protocol.DURATION_S:.0f} s each, processed at dt = {protocol.DT_PROCESSED * 1000:.0f} ms")
    print(f"trajectories: {protocol.TRAJECTORIES}")
    print(f"kp sweep (firmware P gain labels): {protocol.KPS}   [BAM: kp/6, kp/4, kp/2, kp of the vendor default]")
    print("loads (tip mass kg, length m) -> gravity torque at horizontal, share of the 3.43 N.m stall (DS-R003D datasheet):")
    for m, l in protocol.LOADS:
        t = protocol.gravity_torque(m, l)
        print(f"  {m:4.2f} kg x {l:4.2f} m: {t:5.2f} N.m ({100 * t / ds_actuator.STALL_TORQUE_NM:3.0f} %), "
              f"I = {m * l * l + protocol.ARM_MASS_KG / 3 * l * l:.4f} kg.m^2")
    print("trajectory peaks (amp_scale 0.9): max |angle| rad, max |speed| rad/s")
    for n in protocol.TRAJECTORIES:
        print(f"  {n:16s} {protocol.trajectory_stats(n, a.amp_scale)}")


def _one(b, a, traj, kp, mass, length):
    p, meta = b.record(traj, mass, length, a.arm_mass, kp, vin=a.vin, logdir=a.logdir, note=a.note)
    print(f"  {os.path.basename(p)}  {meta['samples']} samples @ {meta['state_rate_hz']} Hz")
    return p


def cmd_record(a):
    b = _bench(a)
    print("connected:", b.connect())
    try:
        _one(b, a, a.trajectory, a.kp, a.mass, a.length)
    finally:
        b.link.hold()
        b.close()


def cmd_session(a):
    b = _bench(a)
    print("connected:", b.connect())
    try:
        for kp in a.kps:
            for tr in a.trajectories:
                if a.skip_drop and tr == "lift_and_drop":
                    continue
                print(f"kp {kp}, {tr}")
                _one(b, a, tr, kp, a.mass, a.length)
    finally:
        b.link.hold()
        b.close()


def cmd_emulate(a):
    """In-process kinematic emulator + the recorder. Output is NOT servo data: the emulator is a first-order lag."""
    from zang_ai.link.emulator import Emulator
    from zang_ai.robot import RobotModel
    emu = Emulator(RobotModel(), a.port, physics=False)
    stop = threading.Event()
    th = threading.Thread(target=emu.serve, args=(stop,), daemon=True)
    th.start()
    a.host = "127.0.0.1"
    b = _bench(a)
    print("connected to the in-process emulator:", b.connect())
    paths = []
    try:
        for (mass, length) in a.loads:
            for kp in a.kps:
                for tr in a.trajectories:
                    print(f"load {mass} kg x {length} m, kp {kp}, {tr}")
                    paths.append(_one(b, a, tr, kp, mass, length))
    finally:
        b.close()
        stop.set()
    print(f"{len(paths)} logs in {a.logdir}  (EMULATOR DATA, not servo data)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, emu=False):
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=4210 if not emu else 4310)
        p.add_argument("--joint", default="left_elbow")
        p.add_argument("--sign", type=int, default=1, choices=[1, -1], help="-1 if + model angle LOWERS the arm")
        p.add_argument("--zero-deg", type=float, default=0.0, help="model angle (deg) at which the arm hangs vertical")
        p.add_argument("--amp-scale", type=float, default=0.9, help="scale BAM's +-pi/2 trajectories (stay off the stops)")
        p.add_argument("--cmd-dt", type=float, default=0.01, help="goal update period (s)")
        p.add_argument("--state-hz", type=int, default=100, help="STATE rate requested with SET_RATE (firmware max 100)")
        p.add_argument("--rest-s", type=float, default=2.0)
        p.add_argument("--arm-mass", type=float, default=protocol.ARM_MASS_KG)
        p.add_argument("--vin", type=float, default=None, help="supply V (default: median STATE vbat)")
        p.add_argument("--note", default="")
        p.add_argument("--logdir", default=os.path.join(AI, "rl", "sysid", "data_raw"))
    p = sub.add_parser("plan")
    p.add_argument("--amp-scale", type=float, default=0.9)
    p.set_defaults(f=cmd_plan)
    p = sub.add_parser("record")
    common(p)
    p.add_argument("--mass", type=float, required=True)
    p.add_argument("--length", type=float, required=True)
    p.add_argument("--kp", type=int, default=32)
    p.add_argument("--trajectory", default="sin_sin", choices=protocol.TRAJECTORIES)
    p.set_defaults(f=cmd_record)
    p = sub.add_parser("session")
    common(p)
    p.add_argument("--mass", type=float, required=True)
    p.add_argument("--length", type=float, required=True)
    p.add_argument("--kps", type=int, nargs="+", default=protocol.KPS)
    p.add_argument("--trajectories", nargs="+", default=protocol.TRAJECTORIES)
    p.add_argument("--skip-drop", action="store_true", help="skip lift_and_drop (it releases torque with ESTOP)")
    p.set_defaults(f=cmd_session)
    p = sub.add_parser("emulate")
    common(p, emu=True)
    p.add_argument("--loads", type=lambda s: [tuple(map(float, x.split("x"))) for x in s.split(",")],
                   default=[(0.5, 0.10), (1.0, 0.15)], help="mass x length list, e.g. 0.5x0.10,1.0x0.15")
    p.add_argument("--kps", type=int, nargs="+", default=[8, 32])
    p.add_argument("--trajectories", nargs="+", default=protocol.TRAJECTORIES)
    p.set_defaults(f=cmd_emulate, rest_s=0.4)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
