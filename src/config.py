"""Load and validate per-game configs (configs/<console>/<game>.json)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

FROZEN = getattr(sys, "frozen", False)  # running as the packaged RetroMLG.exe
# Packaged: configs/, runs/ and roms/ sit next to the exe so users can add games and keep their runs.
REPO_ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
ROMS_DIR = REPO_ROOT / "roms"
STATES_DIR = REPO_ROOT / "states"  # your own save states: states/<game>/<name>.state

DEFAULTS: dict[str, Any] = {
    "backend": "retro",
    "state": None,
    "frame_skip": 4,
    "max_episode_steps": 4500,
    "obs": {"grayscale": True, "size": [84, 84], "frame_stack": 4},
    "actions": None,  # None -> every single button + no-op
    "ram": {"byteswap16": False, "vars": {}, "derived": {}},
    "reward": {"rules": [], "step_penalty": 0.0, "curiosity": "auto"},  # see src/rewards/curiosity.py
    # use_backend: also end the episode when the emulator's own scenario says so (Stable-Retro done.json)
    "done": {"any": [], "use_backend": False},
    "train": {},
}


class ConfigError(ValueError):
    pass


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def resolve_path(path_or_name: str | Path) -> Path:
    """Accept a path, or a short name like 'nes/SuperMarioBros-Nes'."""
    p = Path(path_or_name)
    if p.exists():
        return p
    for cand in (CONFIG_DIR / p, CONFIG_DIR / f"{p}.json"):
        if cand.exists():
            return cand
    raise ConfigError(f"config not found: {path_or_name}")


AUTO_PREFIX = "retro:"
# Stable-Retro game id suffix -> our configs/<console> folder
CONSOLES = {"Nes": "nes", "Snes": "snes", "Genesis": "genesis", "GameBoy": "gameboy", "GbColor": "gameboy",
            "GbAdvance": "gba"}


def console_of(game: str) -> str:
    suffix = game.rsplit("-v", 1)[0].rsplit("-", 1)[-1]
    return CONSOLES.get(suffix, suffix.lower())


def auto_config(game: str) -> dict:
    """Config for a game with no configs/ file: no RAM rules (so curiosity drives training), and the
    episode ends when Stable-Retro's bundled scenario says game over."""
    cfg = _merge(DEFAULTS, {"game": game, "console": console_of(game), "done": {"use_backend": True}})
    cfg["_slug"] = game.rsplit("-v", 1)[0]
    validate(cfg)
    return cfg


def load_config(path_or_name: str | Path) -> dict:
    """A config file/name, or `retro:<GameId>` for any installed Stable-Retro game without a config."""
    if str(path_or_name).startswith(AUTO_PREFIX):
        return auto_config(str(path_or_name)[len(AUTO_PREFIX):])
    path = resolve_path(path_or_name)
    with open(path) as f:
        raw = json.load(f)
    cfg = _merge(DEFAULTS, raw)
    cfg["_path"] = str(path)
    cfg.setdefault("_slug", path.stem if path.name != "config.json" else cfg["game"])
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    for key in ("game", "console"):
        if not cfg.get(key):
            raise ConfigError(f"config missing '{key}'")
    st = cfg.get("state")
    if st is not None and not isinstance(st, str) and not (
            isinstance(st, list) and st and all(isinstance(x, str) for x in st)):
        raise ConfigError("'state' must be a save-state name, a path, or a list of names")
    var_names = set(cfg["ram"]["vars"]) | set(cfg["ram"]["derived"])
    for name, spec in cfg["ram"]["vars"].items():
        if "address" not in spec and "info" not in spec:
            raise ConfigError(f"ram var '{name}' needs 'address' (or 'info')")
    for name, terms in cfg["ram"]["derived"].items():
        for t in terms:
            if t not in cfg["ram"]["vars"]:
                raise ConfigError(f"derived '{name}' references unknown var '{t}'")
    rules = cfg["reward"]["rules"] + cfg["done"]["any"]
    for r in rules:
        if r.get("var") not in var_names:
            raise ConfigError(f"rule references unknown var: {r}")
    if cfg["obs"]["frame_stack"] < 1 or cfg["frame_skip"] < 1:
        raise ConfigError("frame_stack and frame_skip must be >= 1")


def game_slug(cfg: dict) -> str:
    if cfg.get("_slug"):
        return cfg["_slug"]
    return Path(cfg["_path"]).stem if "_path" in cfg else cfg["game"]
