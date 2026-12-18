"""Console-agnostic Gymnasium env. Backends (retro, pyboy, ...) plug in behind `Backend`.

Agent mode and manual mode both use RetroMLGEnv:
  action_mode="discrete"  -> Discrete(len(config["actions"])) button combos (for RL)
  action_mode="buttons"   -> MultiBinary(n_buttons) raw pad state (for humans)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

import gymnasium as gym
import numpy as np

from src.config import load_config
from src.rewards.from_ram import RamReward


class Backend(ABC):
    buttons: list[str]

    @abstractmethod
    def reset(self, rng: np.random.Generator | None = None) -> None:
        """Back to the start state (rng picks one when several start states are configured)."""

    @abstractmethod
    def step(self, buttons: np.ndarray) -> None:
        """Advance exactly one emulator frame with the given pad state."""

    @abstractmethod
    def frame(self) -> np.ndarray:
        """Current screen, HxWx3 uint8."""

    @abstractmethod
    def ram(self) -> np.ndarray: ...

    def info(self) -> dict:
        return {}

    def save_state(self) -> bytes:
        raise NotImplementedError(f"{type(self).__name__} can't save states yet")

    def load_state(self, data: bytes) -> None:
        raise NotImplementedError(f"{type(self).__name__} can't load states yet")

    def done(self) -> bool:
        """The emulator's own game-over signal, if it has one (used when config done.use_backend)."""
        return False

    def close(self) -> None:
        pass


def make_backend(cfg: dict) -> Backend:
    name = cfg["backend"]
    if name == "retro":
        from .retro_backend import RetroBackend
        return RetroBackend(cfg["game"], cfg.get("state"), power_on=cfg.get("_power_on", False))
    if name == "pyboy":
        from .pyboy_backend import PyBoyBackend
        return PyBoyBackend(cfg)
    raise ValueError(f"unknown backend '{name}'")


class RetroMLGEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, config: dict | str, action_mode: str = "discrete",
                 frame_skip: int | None = None, render_mode: str | None = "rgb_array"):
        self.cfg = load_config(config) if isinstance(config, str) else config
        self.backend = make_backend(self.cfg)
        self.reward_fn = RamReward(self.cfg)
        if self.reward_fn.platform:
            self.set_practice(.65)
        self.render_mode = render_mode
        self.frame_skip = frame_skip or self.cfg["frame_skip"]
        self.max_steps = self.cfg["max_episode_steps"]
        self.action_mode = action_mode
        self._backend_done = bool(self.cfg["done"].get("use_backend"))

        buttons = self.backend.buttons
        if action_mode == "discrete":
            combos = self.cfg["actions"] or [[]] + [[b] for b in buttons if not b.startswith("_")]
            unknown = {b for c in combos for b in c} - set(buttons)
            if unknown:
                raise ValueError(f"actions use buttons {unknown} not on this console: {buttons}")
            self._combos = np.array([[b in c for b in buttons] for c in combos], dtype=np.int8)
            self.action_space = gym.spaces.Discrete(len(combos))
        elif action_mode == "buttons":
            self.action_space = gym.spaces.MultiBinary(len(buttons))
        else:
            raise ValueError(action_mode)

        o = self.cfg["obs"]
        self._gray, (self._h, self._w), self._stack = o["grayscale"], o["size"], o["frame_stack"]
        ch = (1 if self._gray else 3) * self._stack
        self.observation_space = gym.spaces.Box(0, 255, (ch, self._h, self._w), np.uint8)
        self._frames: deque = deque(maxlen=self._stack)
        self._rows = self._cols = None
        self._steps = 0
        self.vars: dict[str, float] = {}
        self.keep_sub_frames = False  # watch window: keep every frame inside a frame-skip step
        self._sub: list[np.ndarray] = []

    # --- observation preprocessing -------------------------------------------------
    def _process(self, frame: np.ndarray) -> np.ndarray:
        if self._rows is None:
            H, W = frame.shape[:2]
            self._rows = (np.arange(self._h) * H / self._h).astype(int)
            self._cols = (np.arange(self._w) * W / self._w).astype(int)
        f = frame[self._rows][:, self._cols]
        if self._gray:
            f = (f @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).astype(np.uint8)[None]
        else:
            f = f.transpose(2, 0, 1)
        return f

    def _obs(self) -> np.ndarray:
        return np.concatenate(list(self._frames), axis=0)

    # --- gym API -------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.backend.reset(self.np_random)
        self.vars = self.reward_fn.reset(self.backend.ram(), self.backend.info())
        f = self._process(self.backend.frame())
        for _ in range(self._stack):
            self._frames.append(f)
        self._steps = 0
        return self._obs(), {"vars": dict(self.vars)}

    def to_buttons(self, action) -> np.ndarray:
        if self.action_mode == "discrete":
            return self._combos[int(action)]
        return np.asarray(action, dtype=np.int8)

    def step(self, action):
        pad = self.to_buttons(action)
        total, terminated = 0.0, False
        if self.keep_sub_frames:
            self._sub = []
        for _ in range(self.frame_skip):
            self.backend.step(pad)
            if self.keep_sub_frames:
                self._sub.append(self.backend.frame())
            r, done, self.vars = self.reward_fn.step(self.backend.ram(), self.backend.info())
            done = done or (self._backend_done and self.backend.done())
            total += r
            if done:
                terminated = True
                break
        self._frames.append(self._process(self.backend.frame()))
        self._steps += 1
        truncated = not terminated and self._steps >= self.max_steps
        info = {"vars": dict(self.vars), "start_index": getattr(self.backend, "start_index", 0)}
        if terminated or truncated:
            info["ended"] = bool(terminated)
            if self.reward_fn.platform:
                report = self.reward_fn.platform.report()
                if terminated and report["reason"] == "timeout":
                    report["reason"] = "game_over"
                info["platform"] = report
        if self.reward_fn.objective and (terminated or truncated):
            info["goal"] = self.reward_fn.objective.report()
        return self._obs(), total, terminated, truncated, info

    def save_state(self) -> bytes:
        return self.backend.save_state()

    def load_state(self, data: bytes) -> None:
        """Jump to a saved state mid-episode (manual mode). Reward deltas restart from there."""
        self.backend.load_state(data)
        self.vars = self.reward_fn.reset(self.backend.ram(), self.backend.info())
        f = self._process(self.backend.frame())
        for _ in range(self._stack):
            self._frames.append(f)

    def ram(self) -> np.ndarray:
        """RAM as the config sees it (Genesis words byte-swapped back when ram.byteswap16 is set)."""
        return self.reward_fn.view(self.backend.ram())

    def render(self):
        return self.backend.frame()

    def set_practice(self, probability):
        self.backend.practice = probability

    def set_smooth(self, on: bool) -> None:
        """Keep every emulator frame of a step (not just the last) so a watch window can show
        all of them. Costs a screen copy per frame, so only the instances drawn large turn it on."""
        self.keep_sub_frames = bool(on)
        self._sub = []

    def take_frames(self) -> list[np.ndarray]:
        """Frames to show since the last call: every frame of the last step when smooth, else the
        current screen. Consumed by the call, so a frozen (held) instance just shows its screen."""
        sub, self._sub = self._sub, []
        return sub or [self.backend.frame()]

    def button_table(self) -> tuple[list[str], list | None]:
        """(button names, action -> 0/1 per button table) so a viewer in another process can show which
        buttons an action holds. The table is None for raw button actions (they are the pad already)."""
        return list(self.buttons), (self._combos.tolist() if self.action_mode == "discrete" else None)

    @property
    def buttons(self) -> list[str]:
        return self.backend.buttons

    def close(self):
        self.backend.close()
