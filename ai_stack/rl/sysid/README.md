# DS-R003G servo identification with BAM

Goal: replace the placeholder servo in `assets/servo_ds_r003g.json` (kp, force limit, damping, armature, frictionloss,
vmax, latency) with numbers measured on the real DS-R003G, using **BAM, Better Actuator Models** (Rhoban,
Duclusaud et al., ICRA 2025; docs <https://bam.readthedocs.io>, code <https://github.com/Rhoban/bam>).

Status of this folder: the whole pipeline is built and exercised end to end, **against the ZLink emulator and against
synthetic data only. No real servo data exists yet.** Emulator logs are a first-order lag with no pendulum and no
friction; the numbers they produce say nothing about the DS-R003G. Nothing here writes `identified: true` unless you
pass `--source real`.

```
pendulum bench ──ZLink──> tools/servo_bench.py (record) ──> BAM raw logs (JSON)
   ──> bam.process (5 ms) ──> bam.fit (CMA-ES, per model m1..m6) ──> BAM params (JSON)
   ──> sysid/export.py ──> assets/servo_ds_r003g.json (ServoCfg) + loss report
```

## BAM, as installed (verified against the package, not from memory)

`better-actuator-models` **1.0.3** from PyPI (`pip install better-actuator-models`, Python 3.12 only; installed into
`ai_stack/rl/.venv` with `--no-deps`, plus `colorama optuna cmaes`; the `[mujoco]` extra is `mujoco`, already there).
Public pieces used:

| piece | what |
|---|---|
| `bam.trajectory.trajectories` | `lift_and_drop, sin_time_square, up_and_down, sin_sin, half_sine, steps, nothing`; each `t -> (angle rad, torque_enable)`, 6 s |
| raw log JSON | keys `mass, arm_mass, length, kp, vin, motor, trajectory, entries[]`; entry: `timestamp, position, speed, load, input_volts, temp, goal_position, torque_enable` |
| `python -m bam.process --raw --logdir --dt 0.005` | resamples to a fixed step (linear interpolation) |
| `python -m bam.fit --actuator --model m1..m6 --logdir --output --trials --method cmaes --validation_kp --workers` | optuna CMA-ES on position MAE of the batch rollout |
| `bam.model.load_model / load_model_from_dict`, `bam.logs.Logs(...).make_batch()/split(kp)` | model and data API |
| `bam.simulate.Simulator(model).rollout_log(log, simulate_control=True)` | reference simulator (Euler, stop-torque friction clipping) |
| `bam.mujoco.Simulator`, `bam.mujoco.MujocoController(model, actuators, mj_model, mj_data)` | MuJoCo **CPU** implementation (needs `motor` actuators) |
| `bam.to_mujoco` | deprecated position-actuator export (kp, damping, frictionloss, armature, forcerange) |
| model variants | m1 Coulomb+viscous; m2 +Stribeck; m3 load-dependent; m4 +Stribeck; m5 +directional; m6 +quadratic. Always fitted: `q_offset`, `command_delay` |

Gotchas found while using it: `bam.fit` imports `wandb` at module level (stubbed in `sysid/bam_cli.py` when absent);
`bam.fit --eval` reads a hard-coded `params.json` and ignores `--output` (we score with our own code instead); the best
parameters on disk can lag the optimiser by 0.2 s.

**The DS-R003G is not a BAM actuator.** `sysid/ds_actuator.py` adds `ds_r003g` to `bam.actuators.actuators` at run time
(no package edit): the Feetech STS3215 structure, which is the closest BAM class to a SCS-protocol 7.4 V brushed servo
with an internal position loop: duty = clip(error_gain * kp * (rate-limited target - q)), torque = kt * V * duty / R -
kt^2 / R * dq, parameters `kt, R, armature, error_gain_ratio, max_velocity` with starting values and ranges from the
DS-R003D datasheet (stall 3.43 N.m, no load 4.55 rad/s). If the real servo is current-controlled or has a different
structure, the fit will show it as a large residual: subclass `CurrentControlledActuator` instead.

## The physical bench

* **Pendulum.** A rigid arm on the servo horn, a weight clamped at its tip, swinging in a vertical plane. BAM's model is a
  point mass `m` at the tip of a uniform rod (`arm_mass`, `length`): inertia `m L^2 + arm_mass L^2 / 3`, gravity torque
  `(m + arm_mass / 2) g L sin(q)`. `L` is the distance from the output-shaft axis to the centre of the tip mass.
* **Loads** (`protocol.LOADS`): 0.2 / 0.5 / 0.5 / 1.0 / 1.0 kg at 0.10 / 0.10 / 0.15 / 0.10 / 0.15 m. Gravity torque at
  horizontal 0.21 to 1.49 N.m, at most 43 % of the 3.43 N.m stall of the DS-R003D (the closest datasheet; the DS-R003G has
  none) and below its 2.06 N.m dynamic rating. Arm: a 3 mm aluminium flat bar, about 30 g (weigh it: `--arm-mass`),
  stiff enough that it does not flex; tip mass: steel or brass discs on a bolt, weighed to 1 g, length measured to 0.5 mm.
  Choose different masses if you like, but keep a spread in inertia and gravity torque; the fit needs both.
* **Fixing the servo.** Bolt the servo body by its mounting ears (4 screws) to a rigid bracket clamped to a table or a
  3 kg+ base. Anything that flexes shows up as friction and delay in the fit. Horn on the output spline with its centre screw
  and the arm bolted to the horn with all its holes; check there is no play by hand. The arm must swing +-100 degrees from
  hanging with clearance (nothing within 20 cm), and nothing may touch it.
* **Power and wiring.** Servo bus on the P4 (the v0.0.1 board has no wire from the bus to the P4: GPIO47/48 rework first,
  `firmware/docs/HARDWARE_REVIEW.md`). Regulated 7.4 V supply, at least 5 A, with a 4 A current limit (stall protection),
  or a 2S pack; never let the supply sag below 6 V (the recorder logs `vbat` from STATE; BAM's `vin` is its median).
  Only the identified joint needs to be present. The recorder addresses it with the JOINT_TARGETS mask.
* **Zero and sign.** BAM's zero is the arm hanging straight down and positive angles lift it. Hang the arm and read the model
  angle (`link.state.q_meas[joint]`): that is `--zero-deg`. If a positive model angle lowers the arm, pass `--sign -1`
  (or flip the sign in the servo calibration).

### Safety

1. **Guard**: an acrylic shield or a 1 m clear zone. A 1 kg weight on a 15 cm arm swings at up to 4 rad/s.
2. First run of any new load or fixing: `--amp-scale 0.3` and the 0.2 kg load, hand off the table.
3. **`lift_and_drop` and torque release.** ZLink has no torque-off command. The recorder releases torque with `CMD ESTOP`
   (latched) and restores it with `CMD TORQUE_ON`, then re-sends the measured position as the target. The arm falls and
   swings during the drop. **Before the first `lift_and_drop`, check what the firmware does on TORQUE_ON** (does it hold the
   stale `q_cmd` or the measured angle?): do it with the light load and `--amp-scale 0.3`. If it jumps to the stale target,
   use `--skip-drop` until the firmware is fixed.
4. Watch `temp_max_c` (STATE): stop above 60 degC, and rest the servo 60 s every 4 logs. `rest_s` waits 2 s after each log.
5. The firmware clamps targets to `robot.json` limits (placeholder +-90 deg) and rate limits (arm 4 rad/s). `sin_sin` peaks at
   1.58 rad and `lift_and_drop` at 1.41 rad with `--amp-scale 0.9`, so keep the placeholder limits or widen them on purpose;
   the recorder logs the firmware's `q_cmd` as `goal_position` (the goal the servo really got), so clipped goals stay consistent.
6. ESTOP (`CMD_ESTOP`, or the supply switch) at any time.

## Recording protocol (BAM's)

`python tools/servo_bench.py plan` prints it. Per load: for every Kp in `[4, 8, 16, 32]` run the four trajectories
`sin_sin, lift_and_drop, up_and_down, sin_time_square`, 6 s each (BAM's `all_record` for MX, XL320 and Feetech servos). The
recorder holds the first goal for 1 s, plays the trajectory, rests, and returns the arm to hanging. 5 loads x 4 Kp x 4
trajectories = 80 logs, about 25 minutes. Fewer loads still work (BAM used several mass/length pairs); do at least 2 loads
and 2 Kp values, because `--validation-kp` holds one Kp out.

**Kp.** BAM wants the firmware P gain (`kp`) per log and recommends `[kp/6, kp/4, kp/2, kp]` of the vendor default. Neither the
DS-R003G's P register nor its default is known (`ds_proto.h` marks the SCS map ASSUMED), and **ZLink has no command to write
it**. So `--kp` is a label: set the P gain on the bench by another route (the vendor tool, or a direct servo-bus write) and
pass the same number. The default 32 is the assumed SCS default; `error_gain_ratio` in the fit absorbs the unknown unit.
If you cannot change the gain, record at one Kp and skip `--validation-kp`; kt, R and the gain are then less well separated
(the fit reports parameters at bounds). Adding a P-gain command to ZLink is a contract change (`ZLINK.md` first, then both sides).

**Rate.** STATE is the only read-back. The firmware accepts `CMD SET_RATE` up to **100 Hz** (default 50): the recorder asks for 100.
Goals are sent every 10 ms with `move_ms = 10`. The emulator ignores SET_RATE and stays at 50 Hz (its logs have 300 samples).
At 100 Hz the sampling covers `sin_time_square` (peak 10.6 rad/s of speed, about 2 Hz) with 50 samples per cycle at the end.
Check jitter with `python -m sysid.bam_cli jitter --logdir data_raw`.

**Log format.** Exactly BAM's raw format (`bam.process`, `bam.fit` read it unchanged), one JSON per recording plus a sidecar
`.meta.txt` (joint, sign, zero, STATE rate). Per sample: `timestamp` (robot clock, starts at 0), `position`, `speed`
(finite difference), `load` (0, not available), `input_volts` (STATE vbat), `temp`, `goal_position` (firmware `q_cmd`),
`goal_requested` (what we asked for), `torque_enable` (STATE torque flag).

## Commands

All from `ai_stack/`, with the rl venv: `PY=rl/.venv/bin/python`.

```bash
$PY tools/servo_bench.py plan
# one load, whole Kp x trajectory sweep (robot; use --host 127.0.0.1 for `make emulator`)
$PY tools/servo_bench.py session --host zang.local --joint left_elbow --mass 0.5 --length 0.10 --arm-mass 0.03 \
    --zero-deg 0 --sign 1 --logdir rl/sysid/data_raw
# ...repeat for every load, then:
$PY tools/servo_bench_fit.py process --raw rl/sysid/data_raw --logdir rl/sysid/data_processed
$PY tools/servo_bench_fit.py fit --logdir rl/sysid/data_processed --models m1 m2 m4 --trials 5000 --validation-kp 8
$PY tools/servo_bench_fit.py check --params rl/sysid/params/m2.json --logdir rl/sysid/data_processed --png rl/sysid/fit.png
$PY tools/servo_bench_fit.py export --params rl/sysid/params/m2.json --logdir rl/sysid/data_processed --source real
$PY tools/servo_bench_fit.py export ... --source real --write-assets      # only after you are happy with check
# no hardware: the same pipeline against an in-process emulator (NOT servo data), and a recovery test with known truth
$PY tools/servo_bench.py emulate --logdir rl/sysid/out/emulator/data_raw
$PY tools/servo_bench_fit.py pipeline --raw rl/sysid/out/emulator/data_raw --source emulator
$PY tools/servo_bench_fit.py selftest
```

`fit` is BAM's own `bam.fit` run through `python -m sysid.bam_cli fit` (registers `ds_r003g`, then `runpy`), once per model,
about 0.2 s per trial for 40 logs on one core; 3000 to 5000 trials per model is a reasonable start (BAM's default of 100 000 is
for publication-grade runs). Models m3 to m6 need more trials. The summary picks the best held-out model (`fit_summary.json`).
The BAM CLI is also available directly: `python -m sysid.bam_cli {process,fit,jitter,mae,plot,to_mujoco} ...`.

## From the BAM model to the sims' servo JSON

All backends read `assets/servo_ds_r003g.json` through `ServoCfg`: `kp, force_limit, damping, armature, frictionloss, vmax`
(plus `interp`, `identified`). BAM's model is richer, so `sysid/export.py` maps it, then re-fits:

| ServoCfg field | analytic map from the BAM model |
|---|---|
| `kp` (N.m/rad) | `kt * vin * (kp_fw * error_gain * error_gain_ratio) / R`: small-signal torque per rad of target error, at the firmware gain `kp_fw` the robot runs (`--robot-kp`, default 32) |
| `force_limit` (N.m) | `kt * vin * max_pwm / R`: stall torque at the supply voltage |
| `damping` (N.m.s/rad) | `friction_viscous + kt^2 / R`: back-EMF linearised as viscous |
| `frictionloss` (N.m) | time average of BAM's Coulomb + Stribeck + load-dependent term over the logs |
| `armature` (kg.m^2) | `armature` |
| `vmax` (rad/s) | `max_velocity`: the servo's internal target rate limit |
| `latency_s` | `command_delay` (see below) |

This is `bam.to_mujoco.voltage_controlled_to_mujoco` with two differences: the friction average, and `kp` without its extra
`max_pwm` factor (a P law with duty clipping has slope `kt vin gain / R`; `max_pwm` only bounds the force). BAM marks its own
export deprecated for the same reason: the load-dependent and Stribeck friction cannot be a constant.

Step B re-fits `kp, damping, armature, frictionloss, force_limit` by least squares (soft L1, log-parameters, +-30x box) on the
same logs with `vmax` and the latency held, starting from step A, in a rollout of the ServoCfg model
(`sysid/servo_model.py`: position actuator, forcerange clip, damping, armature, Coulomb friction, slew cap, latency). The
result is checked in real MuJoCo too (`rollout_mujoco`: BAM's pendulum spec with a position actuator).
**Torque-off samples (the drop phase of `lift_and_drop`) are excluded from every number below**: the Zang sims never unpower a
servo, and an unpowered servo has no back-EMF damping.

`export` prints and stores (`export_report.json`) the position MAE in rad of: the BAM model (reference simulator and BAM's
MuJoCo backend), step A, step B (both in the numpy ServoCfg rollout and in real MuJoCo), and the **mapping cost** = step B
minus BAM (also in % of BAM's MAE). A small cost means a constant-parameter position servo is a good enough model; a large
cost says the friction is load- or speed-dependent enough that BAM's actuator should go in the sim (next section).

**What the sims cannot hold.** `latency_s` has no field in `ServoCfg` yet: the envs draw the command latency from
`RandomizationCfg.latency_s` (2 to 24 ms). The JSON now carries `latency_s` (a placeholder 0.013 until identified) so the env
owner can centre the range on it. BAM's `command_delay` here is the firmware + servo transport delay *as seen from STATE*
(the goal is the firmware's `q_cmd`), so the host-to-firmware part comes from `tools/servo_id.py` and `asap/collect.py`
(`cmd_to_motion_latency_ms_median`), not from this fit.

`assets/servo_ds_r003g.json` schema v2: the old keys unchanged (so `ServoCfg.load` is unaffected; it ignores extra keys), plus
`schema_version`, `latency_s`, and, after a real export, a `bam` block (source, date, BAM version, model, parameters, MAEs,
mapping cost). `--write-assets` refuses any `--source` except `real`.

## How to check a result

1. `check` prints the parameters that sit within 2 % of a search bound (a fit pinned to a bound is not identified: widen the
   range, add loads or Kp values), compares the implied stall torque and no-load speed with the DS-R003D datasheet (ratio
   0.6 to 1.6 is plausible; outside it suspect supply sag, a slipping horn or a wrong mass/length), and writes an overlay plot
   (measured, goal, BAM model, exported ServoCfg) for four logs. Look at the plot first.
2. Held-out Kp: `--validation-kp 8` trains without those logs and reports their MAE. A held-out MAE within about 1.5x the training MAE
   means the model generalises over gain; much worse means overfitting to the loads you had.
3. The exported model should beat what the sims use now: the report's `asset_current_numpy` is the MAE of the current
   `assets/servo_ds_r003g.json` (the placeholder before the first real export) on the same logs; `refit_numpy` must be far below it. The mapping cost should stay below about 20 % of BAM's MAE; otherwise use the BAM actuator.
4. On the robot: `make sim2real HOST=<robot>` (tools/sim2real_replay.py) and compare real-vs-sim RMS before and after
   copying the JSON in; target below 2 deg on arm motions (docs/SIM2REAL.md step 5).
5. Re-run `selftest` after changing anything in `sysid/`: it must still recover the synthetic truth.

## Results so far (no real data: emulator and synthetic only)

**Emulator end to end** (`tools/servo_bench.py emulate`, then `servo_bench_fit.py pipeline --source emulator`; files in
`out/emulator/`): the recorder drove one joint through BAM's four trajectories x 2 loads x Kp {8, 32} = 16 logs of 6 s (the
loads and Kp are only labels: the emulator is a kinematic first-order lag with a 4 rad/s rate limit, no pendulum, no
gravity, no friction, no Kp), 300 samples per log at the emulator's fixed 50 Hz. `bam.process` -> `bam.fit` (m1 and m2, 2000
trials each, validation Kp 8) -> export all ran. **This data is not servo data**, so the fitted numbers (kp 2605 N.m/rad,
force limit 19.7 N.m) are meaningless; they only show the plumbing: BAM m2 reproduces the lag to 8.7 mrad (torque-on
samples), the ServoCfg mapping keeps 8.7 mrad (analytic) / 7.5 mrad (re-fit), and BAM's own MuJoCo backend agrees with its
reference simulator (8.77 vs 8.70 mrad). The emulator freezes the joint when torque is released, which no pendulum model
explains: BAM's own fit loss (all samples) is 88.9 mrad, 8.7 mrad when the torque-off samples are masked.

**Synthetic recovery test** (`servo_bench_fit.py selftest`, `out/selftest/`): logs generated from a known BAM m2 model
(`synth.TRUTH`, jittered ~100 Hz timestamps, quantisation, noise), 40 logs, then process, fit (m1 and m2, 2000 trials each,
about 10 to 20 minutes on one core), export. Held-out Kp 8 MAE (BAM score, all samples): m1 32.2 mrad, m2 28.9 mrad (training 5.5 and
4.6 on Kp 32); m2 is chosen. Mapping, torque-on samples, all 40 logs, MAE in mrad:

| model | MAE (numpy / MuJoCo) |
|---|---|
| BAM m2 (reference simulator / BAM MuJoCo backend) | 18.77 / 18.74 |
| mapped to ServoCfg, analytic | 18.64 / 18.30 |
| mapped to ServoCfg, re-fit | 14.68 / 15.87 |
| placeholder servo now in assets/ | 142.47 |

So for this truth the constant-parameter position servo loses nothing against BAM (cost -0.1 mrad analytic; the re-fit is better
because 2000 CMA-ES trials did not converge BAM). The mapping is lossless here because the truth has weak Stribeck friction and no
load-dependent terms; on a real servo with load-dependent friction expect a positive cost, which the report shows.
Parameter recovery (truth -> fit, 2000 trials): `kt` 1.70 -> 1.73, `armature` 0.0040 -> 0.0040, `friction_base` 0.040 -> 0.039,
`friction_viscous` 0.030 -> 0.030 (all within 3 %); `R` 3.2 -> 4.1 and `error_gain_ratio` 1.4 -> 1.8 move together (their ratio, the
identifiable quantity, is within 1 %); `max_velocity` 4.2 -> 9.2, `command_delay` 12 -> 19 ms and the Stribeck terms are **not**
recovered (2000 trials; the servo rarely saturates its rate limit in these logs). Treat `vmax`, latency and Stribeck as weakly
identified until a real fit shows them stable across restarts, and use more trials and the `check` bounds report.
The exported `kp` is the position gain at the firmware gain the robot runs (`--robot-kp`, default 32); a bench log recorded at
another firmware gain is scaled by `log_kp / robot_kp` in the comparison (a single ServoCfg cannot fit all gains at once; without
this scaling the Kp 8 logs gave 100 to 170 mrad).

## Using BAM's MuJoCo CPU actuator in the sims (optional, for the env owner)

BAM's `MujocoController` replaces the position actuator with the identified torque model, evaluated every substep
(`sysid/bam_mujoco.py` has the glue; it is not wired into any env file). It runs only where Python can act each substep:
`zang_rl/gym_env.py` and `sim2sim.py`. It cannot run in `zang_rl/env.py` (`mujoco.rollout` runs C threads) or in the MJX env.

Change to make, in `gym_env.py` (and the same in `sim2sim.py`):

```python
from sysid.bam_mujoco import BamServoBank
# __init__, when cfg.servo_backend == "bam" (new field, default "position"):
self.bank = BamServoBank(self.model, self.data, self.zm.joint_names, cfg.bam_params_path)   # makes the actuators `motor`s
# step(): inside the substep loop, replace   d.ctrl[zm.act_ids] = prof[k] + self.calib[0]   by
self.bank.set_targets(prof[k] + self.calib[0]); self.bank.update()
# reset_model(): self.bank.reset(); do NOT write kp / force_limit / damping / frictionloss from ServoCfg (BAM sets damping
# and frictionloss every substep; armature once). Randomise bank.model.actuator.kp, bank.model.error_gain_ratio.value,
# kt, R, armature instead. core.servo_profile (latency, ramp, vmax) stays.
```

Measured on this PC (15 joints, home pose, controller plus `mj_step`): 2.2 ms per 50 Hz control step, about 0.2 ms per substep. The robot held the home pose
and stepped to +0.1 rad with the synthetic model, so the glue is mechanically sound; whether the identified model improves
sim2real is for the real data to say.

## Files

| file | what |
|---|---|
| `ds_actuator.py` | `ds_r003g` BAM actuator + registration |
| `protocol.py` | loads, Kp list, trajectories, session plan |
| `record.py` | ZLink single-joint recorder, BAM raw logs |
| `bam_cli.py` | `python -m sysid.bam_cli <bam tool>` |
| `servo_model.py` | the ServoCfg-style servo on the pendulum (numpy and MuJoCo rollouts) |
| `export.py` | BAM -> ServoCfg mapping, re-fit, loss report, `check_fit`, assets writer |
| `synth.py` | known-truth synthetic logs for the recovery test |
| `bam_mujoco.py` | optional BAM controller glue for the CPU sim |
| `../../tools/servo_bench.py`, `../../tools/servo_bench_fit.py` | recorder / offline CLI |
