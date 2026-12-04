"""Parallel envs: 1..16 emulator instances, each in its own process (Stable-Retro allows one per process)."""
from __future__ import annotations

from functools import partial

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from .base_env import RetroMLGEnv

MAX_ENVS = 16


def _make(cfg: dict, seed: int, monitor_path: str | None, **env_kwargs):
    env = RetroMLGEnv(cfg, **env_kwargs)
    env.reset(seed=seed)
    return Monitor(env, filename=monitor_path)


def make_vec_env(cfg: dict, n_envs: int = 1, seed: int = 0, monitor_dir: str | None = None,
                 **env_kwargs) -> VecEnv:
    if not 1 <= n_envs <= MAX_ENVS:
        raise ValueError(f"n_envs must be 1..{MAX_ENVS}")
    fns = [partial(_make, cfg, seed + i, f"{monitor_dir}/{i}" if monitor_dir else None, **env_kwargs)
           for i in range(n_envs)]
    # One emulator per process: use subprocesses unless there is a single env.
    return SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
