"""Reset modes for parallel envs.

continuous: each instance restarts on its own as soon as its episode ends (SB3's normal auto-reset).
sync:       an instance whose episode ends freezes on its last frame; once every instance has ended,
            all restart together.

Sync works with any VecEnv (subprocess or not): each env is wrapped in `HoldOnDone`, which turns the
VecEnv's automatic reset into a hold, and `SyncResetVecEnv` releases them all at once. Steps taken
while frozen are no-ops (reward 0, obs unchanged) and are flagged with info["frozen"] so training can
drop them from the PPO batch (see src/agents/masked_buffer.py).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper

RESET_MODES = ("continuous", "sync")


class HoldOnDone(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._ended = False   # episode just ended; the next reset() becomes a hold
        self.held = False
        self._last_obs = None

    def reset(self, **kwargs):
        if self._ended:
            self._ended, self.held = False, True
            return self._last_obs, {"frozen": True}
        self.held = False
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        if self.held:
            return self._last_obs, 0.0, False, False, {"frozen": True}
        obs, rew, term, trunc, info = self.env.step(action)
        self._last_obs = obs
        if term or trunc:
            self._ended = True
        return obs, rew, term, trunc, info

    def clear_hold(self):
        self._ended = self.held = False

    def release(self):
        """Really reset a held env. Returns its new first observation."""
        self._ended = self.held = False
        obs, _ = self.env.reset()
        self._last_obs = obs
        return obs


class SyncResetVecEnv(VecEnvWrapper):
    """Releases every held env once all of them have finished. `held[i]` says env i is waiting.

    Every info dict gets "held" (env i is frozen after this step); infos of no-op steps also get
    "frozen" (the transition did nothing and must not be trained on).
    """

    def __init__(self, venv: VecEnv):
        super().__init__(venv)
        self.held = np.zeros(self.num_envs, dtype=bool)

    def reset(self):
        self.venv.env_method("clear_hold")  # the reset below then really resets every env
        self.held[:] = False
        return self.venv.reset()

    def step_wait(self):
        obs, rews, dones, infos = self.venv.step_wait()
        self.held = np.array([bool(d or info.get("frozen")) for d, info in zip(dones, infos)])
        if self.held.all():
            for i, o in enumerate(self.venv.env_method("release")):
                obs[i] = o
            self.held[:] = False
        for i, info in enumerate(infos):
            info["held"] = bool(self.held[i])
        return obs, rews, dones, infos
