# ASAP delta-action model for Zang

ASAP (Aligning Simulation and Real Physics, arXiv 2502.01143) closes the sim-to-real gap in two stages: train a policy in
simulation, run it on the robot and log what happens, learn a small **delta-action network** that makes the *simulator*
reproduce those logs (the simulator sees `action + delta(obs, action)`), then fine-tune the policy in the corrected
simulator and **deploy it without the delta**. This folder builds the log, the fit and the check. The model format is the
contract in `zang_rl/delta_action.py` (do not change it without the env owner).

Status: the loop is built and checked on a **synthetic gap** (below). It has not seen a real robot: hardware v0.0.1 has no
servo bus wire and no IMU, so there is no real data yet.

## The loop

```
1. collect   robot (ZLink) or emulator  ──>  asap/runs/*.npz       python -m asap.collect
2. train     sim(state, a + delta) ~ real next q  ──>  delta.npz   python -m asap.train_delta
3. fine-tune policy in sim with EnvCfg.delta_action_path=delta.npz      (train.py, see below)
4. deploy    export_policy.py  ──>  policy.onnx / P4 header: NO delta on the robot
5. repeat    collect again with the new policy (the gap is policy dependent): delta_2 from runs of policy_1
```

Everything below runs from `ai_stack/rl/` with `.venv/bin/python`.

### 1. Collect (`asap/collect.py`)

```bash
# robot on the stand, then on a slack safety string. Excitation makes the data informative; 0.3 = targets move about +-0.09 rad
.venv/bin/python -m asap.collect --host zang.local --policy home --excite 0.3 --episodes 20 --episode-s 8 --out asap/runs/robot_home.npz
.venv/bin/python -m asap.collect --host zang.local --policy logs/ZangStand/<run>/policy.onnx --excite 0.2 --out asap/runs/robot_p1.npz
# no hardware: in-process emulator (--physics = the MuJoCo twin). This is a stand-in, not robot data
.venv/bin/python -m asap.collect --emulate --physics --policy home --excite 0.3 --out asap/runs/emu_twin.npz
```

Every 20 ms tick (the P4 loop): latest STATE -> the 50-value IMU-free observation from two successive bus reads
(`obs.py`) -> policy (ONNX: obs 50 -> action 15, or `home` = zero) + optional OU excitation -> `JOINT_TARGETS`
(target = home + 0.3 a, `move_ms` = 20) -> log. The file holds `obs, action, q_meas, q_next (next tick), q_cmd, t, episode`
and the meta (STATE rate, tick lateness, command-to-motion latency per `tools/servo_id.py`'s method). The command-to-motion
latency it prints is the number to compare with the sim's 2 to 24 ms latency range.
`action` is what was sent (policy + excitation): the delta is fitted to correct exactly that.

Collect enough variety: pure policy rollouts show the gap where the policy lives, excitation shows it elsewhere. Rule of thumb
from the synthetic test: 40 episodes x 8 s (a few minutes of robot time) is enough for a visible gain.
No IMU on v0.0.1, so there is no fall detector: stay on the stand or the safety string, `Ctrl-C` sends HOLD.

### 2. Train (`asap/train_delta.py`)

```bash
.venv/bin/python -m asap.train_delta --runs asap/runs/robot_home.npz asap/runs/robot_p1.npz --out asap/delta.npz \
    --latency-ms 13 --read-delay-ms 6 --horizon 4 --iters 6
```

Needs a measured sim servo (`assets/servo_ds_r003g.json`, ideally from `sysid/`) and the measured bus read delay; both are
inputs of the sim, and anything they get wrong ends up in the delta.

What it does. The sim is Zang's CPU MuJoCo model with the envs' command path (latency, DS ramp, speed cap), no randomisation,
no sensor noise, started from each logged window's **joint** state (the robot has no IMU: the base is put standing, feet flat,
zero velocity; see `sim.py`). That start is the main error of the one-step predictor and is the same with and without the
delta. MuJoCo is not differentiable, so the network is fitted with **Gauss-Newton on finite-difference sensitivities**:
each iteration takes a minibatch of windows (H = 4 consecutive control steps by default), rolls the sim from the logged state with
`action + delta`, gets `d(predicted q)/d(actions)` by forward differences (`mujoco.rollout` in C threads), and minimises the
linearised error + a proximal and a size penalty over the network weights with Adam. After every iteration the **true** sim
(no linearisation) is evaluated on held-out episodes and the best network is kept. About 30 s per iteration with 400 windows of 4 steps on 3 threads.

Model: input `concat(obs, action)` (65), two tanh layers of 64, output 15, `delta = out_scale * mlp((x - in_mean) / in_std)`
with `out_scale = 0.5` (|delta| at most half an action unit = 0.15 rad). The output layer starts at about zero, so the
untrained network is the identity. The `.npz` has exactly `W0, b0, W1, b1, W2, b2, in_mean, in_std, out_scale, n_obs, meta_json`
(float32, `x @ W + b`). The script then loads it with `delta_action.load` and compares `delta_action.apply` (numpy and
jax.numpy) with the torch forward pass: the printed max difference is the check (below, 5e-7 in float32).
A report `<out>_report.json` has the held-out error per step before and after and the per-iteration history.

### 3. Fine-tune the policy in the corrected sim

`EnvCfg.delta_action_path` (added by the env owner, `zang_rl/config.py`) makes every backend apply
`action_used = clip(delta_action.apply(obs, action), -10, 10)` before the servo command path; observations and the
`last_action` still carry the policy's own output. In code:

```python
env_cfg, runner_cfg = make("ZangStand")
env_cfg.delta_action_path = "asap/delta.npz"        # rsl_rl env, Gymnasium env and MJX env all read it
```

then `train.py --resume logs/ZangStand/<run>/model_<it>.pt` from the policy you collected with (train.py has no flag for the
path yet: set it in `registry.make` or add one; this folder does not edit the env files). Keep domain randomisation on: the delta
removes the *systematic* gap, not the spread. `n_obs` must equal the env's observation size (50, IMU-free), `core.load_delta` checks it.

### 4. Deploy without the delta

`export_policy.py` as before. The delta lives only in the simulator: the robot runs `policy.onnx` / `policy_weights.h` and nothing
else. Never put `delta.npz` on the P4.

### 5. Iterate

The delta is conditioned on the policy that produced the data. After fine-tuning, collect again with the new policy, train a new
delta on the new runs (optionally pooled with the old ones), and fine-tune again. Stop when real-vs-sim joint RMS no longer drops
(`tools/sim2real_replay.py`).

## Validation on a synthetic gap

`asap/synthetic_gap.py` makes "fake real" data from the same Gymnasium env code with a **known perturbation** and checks the
fit recovers part of it:

* fake real: servo `kp` x 0.6 and **+16 ms** command latency (8 physics steps of 2 ms: the grid point nearest 15 ms), fixed 6 ms bus
  read delay, bus noise and quantisation on, no randomisation, no pushes, OU excitation 0.3 around home;
* nominal sim: unperturbed servo model, zero latency, the same 6 ms read delay;
* 40 episodes x 8 s; 3/4 of the episodes train, 1/4 are held out; the numbers are open-loop predictions in the true sim from the
  logged joint state, RMS over the 15 joints, degrees.

Command (about 4 minutes on 3 threads, 1 GB): `.venv/bin/python -m asap.synthetic_gap --out-dir asap/out/synth`

Held-out episodes (10 episodes, 1970 windows; train 30 episodes, 5838 windows), RMS over 15 joints, degrees:

| steps ahead | no delta | with delta | reduction |
|---|---|---|---|
| 1 (20 ms) | 0.567 | 0.520 | 8 % |
| 2 | 1.769 | 0.917 | 48 % |
| 3 | 3.081 | 1.036 | 66 % |
| 4 | 3.779 | 1.082 | 71 % |
| 5 (100 ms) | 3.828 | 1.321 | 66 % |

Mean absolute error (deg): 0.446 / 1.353 / 2.366 / 2.930 / 2.988 before, 0.412 / 0.697 / 0.778 / 0.821 / 0.998 after.
The one-step gain is small because the one-step error is dominated by the measurement floor (bus noise 0.23 deg, quantisation
0.07 deg, plus the standing-base assumption); the gap shows in the multi-step error, where the delta removes about two thirds of it.
`delta.npz` was checked against the contract: `delta_action.apply` (numpy and jax.numpy) vs the torch forward pass, max
difference 3.6e-7 and 4.2e-7, and `apply(np, None, ...)` returns the action object unchanged. Outputs are in `asap/out/synth/`
(`fake_real.npz`, `delta.npz`, `delta_report.json` with the per-iteration history).

## Limits (read before trusting it on the robot)

* The fit predicts **joint angles only**. With no IMU the base state is unobserved, so contact and balance dynamics enter the delta
  only through their effect on the joints. Add the IMU (v0.0.2) and extend the state (gravity, gyro) to fit them.
* The delta changes what the sim does for a given action, so it can hide the real servo's latency and kp error but also a
  wrong mass or friction. It is not an identification: use `sysid/` for the servo and measure the masses (`rl/README.md`).
* The synthetic gap is a pure servo gap with the same model structure on both sides. A real gap has unmodelled terms (backlash, loop
  flex, battery sag); expect a smaller gain and run `sim2real_replay.py` before and after.
* `q_next` is the measurement, including bus delay, quantisation and noise; the sim predicts the angle `read_delay_ms` before the
  end of the step. A wrong `--read-delay-ms` is absorbed into the delta as a fake latency.
* Horizon: train with H >= 4. With H = 2 the 1- and 2-step errors improve but the 5-step error got worse with more iterations
  (best iteration 1: 3.83 -> 2.55 deg, iteration 10: 3.45 deg); H = 4 gives 3.83 -> 1.32 deg. The evaluation runs 5 steps open loop
  with logged observations (the delta is evaluated on real observations, as it will be on sim ones).

## Files

| file | what |
|---|---|
| `collect.py` | run a policy over ZLink (robot or `--emulate`) and log the transitions |
| `common.py` | log format, observation and action-to-target maths, excitation |
| `sim.py` | CPU MuJoCo predictor and finite-difference Jacobians (`mujoco.rollout`) |
| `train_delta.py` | Gauss-Newton fit, `.npz` export and the contract check |
| `synthetic_gap.py` | the synthetic validation |
