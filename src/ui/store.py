"""Launcher memory: the last game, settings remembered per game, and your own presets.

Kept in launcher_settings.json next to configs/ (beside the exe in the Windows app). A damaged or
missing file just means starting from defaults.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.config import REPO_ROOT

SETTINGS_FILE = REPO_ROOT / "launcher_settings.json"


class Store:
    def __init__(self, path: Path | str = SETTINGS_FILE):
        self.path = Path(path)
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(self.data, dict):
                raise ValueError
        except (OSError, ValueError):
            self.data = {}
        self.data.setdefault("games", {})
        self.data.setdefault("presets", {})

    def save(self) -> None:
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=2), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass  # read-only folder: the launcher still works, it just won't remember

    # --- generic values (last game, last tab, window size, watch settings ...)
    def get(self, key: str, default=None):
        return self.data.get(key, default)

    def set(self, key: str, value) -> None:
        self.data[key] = value

    # --- per game
    def game(self, game: str) -> dict:
        """Remembered settings for `game`: {"train": {...}, "play": {...}, "state": [...]} (may be empty)."""
        return self.data["games"].get(game, {})

    def remember_game(self, game: str, **parts) -> None:
        if game:
            self.data["games"].setdefault(game, {}).update(parts)

    # --- user presets
    def presets(self, tab: str) -> dict[str, dict]:
        return self.data["presets"].get(tab, {})

    def save_preset(self, tab: str, name: str, settings: dict) -> None:
        self.data["presets"].setdefault(tab, {})[name] = dict(settings)

    def delete_preset(self, tab: str, name: str) -> bool:
        return self.data["presets"].get(tab, {}).pop(name, None) is not None
