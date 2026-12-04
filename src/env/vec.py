"""Parallel envs: 1..16 emulator instances, each in its own process (Stable-Retro allows one per process)."""
from __future__ import annotations

from functools import partial

from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from .base_env import RetroMLGEnv
from .sync import RESET_MODES, HoldOnDone, SyncResetVecEnv

MAX_ENVS = 16


def _make(cfg: dict, seed: int, monitor_path: str | None, hold: bool, **env_kwargs):
    env = RetroMLGEnv(cfg, **env_kwargs)
    env.reset(seed=seed)
    env = Monitor(env, filename=monitor_path)
    return HoldOnDone(env) if hold else env


def make_vec_env(cfg: dict, n_envs: int = 1, seed: int = 0, monitor_dir: str | None = None,
                 reset_mode: str = "continuous", **env_kwargs) -> VecEnv:
    """reset_mode: "continuous" (each env restarts when it ends) or "sync" (all restart together)."""
    if not 1 <= n_envs <= MAX_ENVS:
        raise ValueError(f"n_envs must be 1..{MAX_ENVS}")
    if reset_mode not in RESET_MODES:
        raise ValueError(f"reset_mode must be one of {RESET_MODES}")
    sync = reset_mode == "sync"
    fns = [partial(_make, cfg, seed + i, f"{monitor_dir}/{i}" if monitor_dir else None, sync, **env_kwargs)
           for i in range(n_envs)]
    # One emulator per process: use subprocesses unless there is a single env.
    venv = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)
    return SyncResetVecEnv(venv) if sync else venv
