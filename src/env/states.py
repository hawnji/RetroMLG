"""Save states: where they live, how names resolve, and reading/writing them.

A config's "state" (or --state on the command line) is a name, a list of names, or a path:
  "Level1-1"                  a state that ships with the game's Stable-Retro integration
  "boss-room"                 your own: states/<game>/boss-room.state (made with F5 in manual mode)
  ["save-01", "save-02"]      training picks one at random on every reset
  "C:/somewhere/x.state"      any state file

Files are gzip-compressed emulator snapshots, the same format Stable-Retro uses, so states from
either place work everywhere.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path

from src.config import STATES_DIR


def as_list(state) -> list[str]:
    """Config/CLI value -> list of names. Accepts None, a name, a list, or 'a,b,c'."""
    if not state:
        return []
    if isinstance(state, str):
        return [s.strip() for s in state.split(",") if s.strip()]
    return [str(s) for s in state]


def game_dir(game: str) -> Path:
    return STATES_DIR / game


def _builtin_path(game: str, name: str) -> Path | None:
    try:
        from src.env.retro_backend import _retro
        p = _retro().data.get_file_path(game, name if name.endswith(".state") else f"{name}.state")
    except Exception:  # noqa: BLE001  stable-retro missing or game unknown
        return None
    return Path(p) if p else None


def find_state(game: str, name: str) -> Path:
    """Path of state `name` for `game`: a file path, your states/ folder, then built-in states."""
    p = Path(name)
    if p.suffix == ".state" and p.is_file():
        return p
    own = game_dir(game) / (name if name.endswith(".state") else f"{name}.state")
    if own.is_file():
        return own
    builtin = _builtin_path(game, name)
    if builtin and builtin.is_file():
        return builtin
    have = ", ".join(list_states(game)) or "none"
    raise FileNotFoundError(f"save state '{name}' not found for {game}. Available: {have}. "
                            f"Make your own with F5 in manual mode (saved to {game_dir(game)}).")


def read_state(path: Path) -> bytes:
    with gzip.open(path, "rb") as f:
        return f.read()


def write_state(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb") as f:
        f.write(data)
    return path


def save_new(game: str, data: bytes) -> Path:
    """Reserve the next F5 slot exclusively, including when two players are open."""
    if not data:
        raise ValueError("The emulator returned an empty save.")
    payload = gzip.compress(data)
    while True:
        path = next_save_path(game)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("xb") as f:
                f.write(payload)
            return path
        except FileExistsError:
            continue


def list_states(game: str) -> list[str]:
    """Your own states first (newest first), then the game's built-in ones."""
    own = sorted(game_dir(game).glob("*.state"), key=lambda p: p.stat().st_mtime, reverse=True)
    names = [p.stem for p in own]
    try:
        from src.env.retro_backend import _retro
        builtin = _retro().data.list_states(game)
    except Exception:  # noqa: BLE001
        builtin = []
    return names + [b for b in builtin if b not in names]


def next_save_path(game: str, prefix: str = "save") -> Path:
    """states/<game>/save-01.state, save-02, ... (first free number above the highest used)."""
    used = [int(m.group(1)) for p in game_dir(game).glob(f"{prefix}-*.state")
            if (m := re.fullmatch(rf"{re.escape(prefix)}-(\d+)", p.stem))]
    return game_dir(game) / f"{prefix}-{max(used, default=0) + 1:02d}.state"
