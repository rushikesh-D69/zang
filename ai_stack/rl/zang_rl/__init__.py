"""Zang RL. Importing the package registers the Gymnasium envs (no torch import here).

  import gymnasium as gym, zang_rl
  env = gym.make("ZangStand-v0")                 # IMU-free observation (hardware v0.0.1)
  env = gym.make("ZangStand-v0", imu=True)       # future board with an IMU
  env = gym.make("ZangWalk-v0")                  # velocity-tracking walk (reward shaped)
  env = gym.make("ZangTrack-v0", ref_clip="march")   # imitate a reference clip (gaits.py), IMU-free or imu=True
  env = gym.make("ZangWalkRef-v0", imu=True)     # velocity command -> interpolated reference gait
"""
try:
    import gymnasium as _gym

    _EPISODE_STEPS = 1000            # 20 s at 50 Hz (EnvCfg.episode_s / ctrl_dt)
    for _id, _kw in (("ZangStand-v0", {"task": "stand"}), ("ZangWalk-v0", {"task": "joystick"}),
                     ("ZangTrack-v0", {"task": "track", "ref_mode": "clip"}),      # track assets/clip_<ref_clip>.npz
                     ("ZangWalkRef-v0", {"task": "track", "ref_mode": "grid"})):   # command -> interpolated gait clip
        if _id not in _gym.registry:
            _gym.register(id=_id, entry_point="zang_rl.gym_env:ZangGymEnv", kwargs=_kw,
                          max_episode_steps=_EPISODE_STEPS)
except ImportError:  # gymnasium is optional for the rsl_rl path
    pass
