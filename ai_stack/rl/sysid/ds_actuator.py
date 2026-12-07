"""BAM actuator model for the DS-R003G, registered under the name "ds_r003g".

BAM (better-actuator-models 1.0.3) only knows the servos it ships. Its fitter (`bam.fit`) and the loader
(`bam.model.load_model`) look the actuator class up by name in the dict `bam.actuators.actuators`, so we add ours to
that dict at run time; the installed package is not modified. Import `sysid.ds_actuator` and call `register()`
(everything in `sysid/` and `tools/servo_bench*.py` does).

Which BAM class? The DS-R003G has no datasheet (firmware/docs/datasheets/INDEX.md). Its bus protocol is Feetech
SCS-style (firmware/zang_p4/components/servo_bus/include/ds_proto.h) and the nearest public sibling, DS-R003D, is a
7.4 V brushed servo with an internal position loop. The closest BAM model is therefore the Feetech STS3215 one: a
VOLTAGE-controlled DC motor, duty = clip(kp * error_gain * (target - q)), with the firmware rate-limiting its internal
target to `max_velocity`. We subclass it and only change the starting guesses and search ranges, taken from the
DS-R003D product page (35 kgf.cm stall = 3.43 N.m, 0.23 s / 60 deg no load = 4.55 rad/s, 6-8.4 V).

ASSUMED (unverifiable without the real servo): the firmware P gain `kp` and its unit. BAM wants it in firmware units.
The P coefficient register of the DS-R003G is unknown and ZLink has no command to write it, so the bench logs a
nominal label (DEFAULT_KP = 32, the Feetech SCS default) and the parameter `error_gain_ratio` absorbs the unknown scale.
"""
import numpy as np

from bam.actuators import actuators
from bam.feetech.actuator import STS3215Actuator
from bam.parameter import Parameter
from bam.testbench import Pendulum

NAME = "ds_r003g"
DEFAULT_KP = 32          # nominal firmware P gain label (ASSUMED, SCS default)
VIN = 7.4                # V, bench supply; the recorder logs the real STATE vbat per sample
# DS-R003D datasheet anchors (closest public reference)
STALL_TORQUE_NM = 35 * 0.0980665          # 3.43 N.m
NOLOAD_SPEED = np.radians(60) / 0.23      # 4.55 rad/s


class DSR003GActuator(STS3215Actuator):
    """Voltage-controlled position servo with a rate-limited internal target (see module doc)."""

    def __init__(self, testbench_class):
        super().__init__(testbench_class)
        self.vin = VIN
        self.kp = DEFAULT_KP
        self.default_max_velocity = NOLOAD_SPEED

    def initialize(self):
        # kt [V/(rad/s) = N.m/A]: no-load speed -> V / omega ~ 1.6; R from stall torque: kt * V / tau_stall ~ 3.5 ohm
        self.model.kt = Parameter(1.6, 0.3, 4.0)
        self.model.R = Parameter(3.5, 0.5, 12.0)
        self.model.error_gain_ratio = Parameter(1.0, 0.05, 20.0)
        self.model.armature = Parameter(0.002, 1e-5, 0.04)
        self.model.q_offset = Parameter(0.0, -0.2, 0.2)
        self.model.max_velocity = Parameter(NOLOAD_SPEED, 0.2 * NOLOAD_SPEED, 3.0 * NOLOAD_SPEED)


def register():
    """Add "ds_r003g" to bam.actuators.actuators (idempotent). Returns the name."""
    actuators.setdefault(NAME, lambda: DSR003GActuator(Pendulum))
    return NAME


register()
