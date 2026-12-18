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
    from src.tools.custom_games import register
    register(stable_retro)  # ROMs Stable-Retro doesn't know, added as custom games (custom_games/)
    return stable_retro


class RetroBackend(Backend):
    def __init__(self, game: str, state=None, power_on=False):
        """`state`: None (game's default start), a name/path, or a list to pick from at random per reset."""
        from .states import as_list, find_state, read_state
        retro = _retro()
        kwargs = {"use_restricted_actions": retro.Actions.ALL, "render_mode": None}
        try:
            if power_on:
                kwargs["state"] = retro.State.NONE
            self.env = retro.make(game, **kwargs)
        except FileNotFoundError as e:  # ROM not imported
            raise RomMissingError(
                f"No ROM for '{game}'. In the launcher click 'Add ROMs...' (or drag the ROM file onto it).\n"
                f"From a terminal: python -m src.tools.import_roms roms/\n({e})"
            ) from e
        self.buttons = [b if b is not None else f"_{i}" for i, b in enumerate(self.env.buttons)]
        self.game = game
        self.start_states = [read_state(find_state(game, n)) for n in as_list(state)]
        self._frame: np.ndarray | None = None
        self._info: dict = {}
        self._done = False

    def reset(self, rng: np.random.Generator | None = None) -> None:
        if self.start_states:
            rng = rng or np.random.default_rng()
            probability = getattr(self, "practice", None)
            if probability is not None and len(self.start_states) > 1:
                i = rng.integers(1, len(self.start_states)) if rng.random() < probability else 0
            else:
                i = rng.integers(len(self.start_states))
            self.start_index = int(i)
            self.env.initial_state = self.start_states[i]
        self._frame, self._info = self.env.reset()
        self._done = False

    def save_state(self) -> bytes:
        return self.env.em.get_state()

    def load_state(self, data: bytes) -> None:
        e = self.env
        e.em.set_state(data)
        e.em.set_button_mask(np.zeros([e.num_buttons], np.uint8), 0)
        e.em.step()  # one frame so screen and RAM reflect the loaded state (as RetroEnv.reset does)
        e.data.reset()
        e.data.update_ram()
        self._frame, self._info = e.get_screen(), dict(e.data.lookup_all())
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
