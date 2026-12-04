"""Stable-Retro backend. Only the raw emulator is used: reward/done come from our own RAM config."""
from __future__ import annotations

import numpy as np

from .base_env import Backend


class RomMissingError(RuntimeError):
    pass


def _retro():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import stable_retro
    return stable_retro


class RetroBackend(Backend):
    def __init__(self, game: str, state: str | None = None):
        retro = _retro()
        kwargs = {"use_restricted_actions": retro.Actions.ALL, "render_mode": None}
        if state:
            kwargs["state"] = state
        try:
            self.env = retro.make(game, **kwargs)
        except FileNotFoundError as e:  # ROM not imported
            raise RomMissingError(
                f"No ROM for '{game}'. Put your own ROM file in roms/ and run:\n"
                f"    python -m src.tools.import_roms roms/\n({e})"
            ) from e
        self.buttons = [b if b is not None else f"_{i}" for i, b in enumerate(self.env.buttons)]
        self._frame: np.ndarray | None = None
        self._info: dict = {}

    def reset(self) -> None:
        self._frame, self._info = self.env.reset()

    def step(self, buttons: np.ndarray) -> None:
        self._frame, _r, _term, _trunc, self._info = self.env.step(buttons)

    def frame(self) -> np.ndarray:
        return self._frame

    def ram(self) -> np.ndarray:
        return self.env.get_ram()

    def info(self) -> dict:
        return self._info

    def close(self) -> None:
        self.env.close()
