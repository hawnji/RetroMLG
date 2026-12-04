"""Stable-Retro backend. Only the raw emulator is used: reward/done come from our own RAM config."""
from __future__ import annotations

import os
import sys

import numpy as np

from .base_env import Backend


class RomMissingError(RuntimeError):
    pass


def _retro():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        import stable_retro
    if sys.platform == "win32":
        # Emulator cores are DLLs loaded by full path; their own dependencies (libwinpthread-1.dll in the
        # Windows build) sit beside them, and Windows only finds those through PATH.
        cores = os.path.join(os.path.dirname(stable_retro.__file__), "cores")
        if cores not in os.environ.get("PATH", ""):
            os.environ["PATH"] = cores + os.pathsep + os.environ.get("PATH", "")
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
        self._done = False

    def reset(self) -> None:
        self._frame, self._info = self.env.reset()
        self._done = False

    def step(self, buttons: np.ndarray) -> None:
        self._frame, _r, term, trunc, self._info = self.env.step(buttons)
        self._done = bool(term or trunc)

    def done(self) -> bool:
        return self._done

    def frame(self) -> np.ndarray:
        return self._frame

    def ram(self) -> np.ndarray:
        return self.env.get_ram()

    def info(self) -> dict:
        return self._info

    def close(self) -> None:
        self.env.close()
