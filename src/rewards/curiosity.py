"""Curiosity reward (Random Network Distillation) so games without a tuned reward config can still train.

RND (Burda et al. 2018): a fixed, randomly initialised CNN (the target) embeds each screen; a second CNN
(the predictor) is trained to match it. Screens the agent has seen often are predicted well, new ones
are not, so the prediction error is a novelty bonus that pushes the agent to reach new parts of the game.

Modes (CLI --curiosity, or "reward": {"curiosity": ...} in a config):
  auto  only when the config has no reward rules (an untuned game), otherwise off   [default]
  off   config reward only
  mix   config reward + curiosity_coef * novelty
  only  novelty only (the config reward is still logged by Monitor, so you can see if it helps)

`VecRND` wraps the training VecEnv. Episode returns in monitor/ and the live view's "last" stay the
game's own (config) reward; the intrinsic part is logged as rnd/* in logs/progress.csv.
"""
from __future__ import annotations

from pathlib import Path
from typing import BinaryIO

import numpy as np
import torch
from stable_baselines3.common.running_mean_std import RunningMeanStd
from stable_baselines3.common.vec_env import VecEnv, VecEnvWrapper
from torch import nn

CURIOSITY_MODES = ("auto", "off", "mix", "only")


def has_reward_rules(cfg: dict) -> bool:
    r = cfg["reward"]
    return bool(r.get("rules")) or bool(r.get("step_penalty"))


def resolve_mode(cfg: dict, cli_mode: str | None = None) -> str:
    """CLI wins over config; True/False in the config mean mix/off; auto picks by whether rules exist."""
    mode = cli_mode or cfg["reward"].get("curiosity", "auto")
    if mode is True:
        mode = "mix"
    elif mode is False or mode is None:
        mode = "off"
    if mode not in CURIOSITY_MODES:
        raise ValueError(f"curiosity mode must be one of {CURIOSITY_MODES}, got {mode!r}")
    if mode == "auto":
        mode = "off" if has_reward_rules(cfg) else "only"
    return mode


def _cnn(c: int, h: int, w: int) -> tuple[nn.Sequential, int]:
    body = nn.Sequential(
        nn.Conv2d(c, 32, 8, 4), nn.LeakyReLU(),
        nn.Conv2d(32, 64, 4, 2), nn.LeakyReLU(),
        nn.Conv2d(64, 64, 3, 1), nn.LeakyReLU(),
        nn.Flatten(),
    )
    with torch.no_grad():
        n = body(torch.zeros(1, c, h, w)).shape[1]
    return body, n


class RND(nn.Module):
    def __init__(self, c: int, h: int, w: int, out: int = 512):
        super().__init__()
        tb, n = _cnn(c, h, w)
        self.target = nn.Sequential(tb, nn.Linear(n, out))
        pb, _ = _cnn(c, h, w)
        self.predictor = nn.Sequential(pb, nn.Linear(n, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                       nn.Linear(512, out))
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, np.sqrt(2))
                nn.init.zeros_(m.bias)
        for p in self.target.parameters():
            p.requires_grad_(False)

    def error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample squared prediction error."""
        with torch.no_grad():
            t = self.target(x)
        return ((self.predictor(x) - t) ** 2).mean(dim=1)


class VecRND(VecEnvWrapper):
    """Adds an RND novelty bonus to the rewards of a VecEnv of stacked-frame image observations.

    Only the newest frame of each stack is used (`frame_channels` = 1 for grayscale, 3 for RGB).
    Observations are normalised with a running per-pixel mean/std; the bonus is divided by the running
    std of its discounted (non-episodic) return, as in the paper, so its scale is game-independent.
    The predictor trains online every `train_every` collected frames.
    """

    def __init__(self, venv: VecEnv, mode: str = "only", coef: float = 1.0, frame_channels: int = 1,
                 lr: float = 1e-4, train_every: int = 1024, batch_size: int = 256, epochs: int = 2,
                 gamma: float = 0.99, device: str = "auto", seed: int = 0):
        super().__init__(venv)
        if mode not in ("mix", "only"):
            raise ValueError("VecRND mode must be 'mix' or 'only'")
        self.mode, self.coef = mode, float(coef)
        self.fc = frame_channels
        _, h, w = venv.observation_space.shape
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        torch.manual_seed(seed)
        self.net = RND(self.fc, h, w).to(self.device)
        self.opt = torch.optim.Adam(self.net.predictor.parameters(), lr=lr)
        self.obs_rms = RunningMeanStd(shape=(self.fc, h, w))
        self.ret_rms = RunningMeanStd(shape=())
        self.ret = np.zeros(self.num_envs)
        self.train_every, self.batch_size, self.epochs, self.gamma = train_every, batch_size, epochs, gamma
        self._buf: list[np.ndarray] = []
        self._n_buf = 0
        self.stats = {"int_raw": [], "int": [], "loss": []}

    # --- helpers -------------------------------------------------------------------
    def _norm(self, frames: np.ndarray) -> torch.Tensor:
        x = (frames.astype(np.float32) - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + 1e-8)
        return torch.as_tensor(np.clip(x, -5, 5), dtype=torch.float32, device=self.device)

    def intrinsic(self, frames: np.ndarray) -> np.ndarray:
        """Raw novelty of a batch of newest frames (N, frame_channels, H, W) uint8."""
        with torch.no_grad():
            return self.net.error(self._norm(frames)).cpu().numpy()

    def _train(self):
        data = np.concatenate(self._buf)
        self._buf, self._n_buf = [], 0
        losses = []
        for _ in range(self.epochs):
            for idx in np.array_split(np.random.permutation(len(data)), max(1, len(data) // self.batch_size)):
                loss = self.net.error(self._norm(data[idx])).mean()
                self.opt.zero_grad()
                loss.backward()
                self.opt.step()
                losses.append(loss.item())
        self.stats["loss"].append(float(np.mean(losses)))

    # --- VecEnv API ----------------------------------------------------------------
    def reset(self):
        obs = self.venv.reset()
        self.obs_rms.update(obs[:, -self.fc:].astype(np.float64))
        return obs

    def step_wait(self):
        obs, rews, dones, infos = self.venv.step_wait()
        # The transition's next screen: for finished episodes `obs` already holds the reset screen.
        nxt = obs[:, -self.fc:].copy()
        for i, (d, info) in enumerate(zip(dones, infos)):
            if d and "terminal_observation" in info:
                nxt[i] = info["terminal_observation"][-self.fc:]
        live = np.array([not info.get("frozen", False) for info in infos])
        r_int = np.zeros(self.num_envs, dtype=np.float32)
        if live.any():
            frames = nxt[live]
            self.obs_rms.update(frames.astype(np.float64))
            raw = self.intrinsic(frames)
            r_int[live] = raw
            self._buf.append(frames)
            self._n_buf += len(frames)
            self.stats["int_raw"].append(float(raw.mean()))
        # Non-episodic discounted return of the bonus, used only to scale it.
        self.ret = self.ret * self.gamma + r_int
        if live.any():
            self.ret_rms.update(self.ret[live])
        r_int = r_int / np.sqrt(self.ret_rms.var + 1e-8)
        if live.any():
            self.stats["int"].append(float(r_int[live].mean()))
        if self._n_buf >= self.train_every:
            self._train()
        ext = rews.astype(np.float32)
        out = (ext if self.mode == "mix" else 0.0) + self.coef * r_int
        for i, info in enumerate(infos):
            info["r_int"], info["r_ext"] = float(r_int[i]), float(ext[i])
        return obs, out.astype(np.float32), dones, infos

    def pop_stats(self) -> dict[str, float]:
        out = {k: float(np.mean(v)) for k, v in self.stats.items() if v}
        self.stats = {k: [] for k in self.stats}
        return out

    # --- persistence ---------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        torch.save({"net": self.net.state_dict(), "opt": self.opt.state_dict(),
                    "obs_rms": (self.obs_rms.mean, self.obs_rms.var, self.obs_rms.count),
                    "ret_rms": (self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count)}, path)

    def load(self, path: str | Path | BinaryIO) -> None:
        s = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(s["net"])
        self.opt.load_state_dict(s["opt"])
        self.obs_rms.mean, self.obs_rms.var, self.obs_rms.count = s["obs_rms"]
        self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count = s["ret_rms"]


def find_rnd(env) -> VecRND | None:
    while env is not None:
        if isinstance(env, VecRND):
            return env
        env = getattr(env, "venv", None)
    return None
