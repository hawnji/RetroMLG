"""Plain-language view of a game's reward config, used by the launcher's reward editor and wizard.

Works on the raw JSON of configs/<console>/<Game>.json (not the defaults-merged config) so saving keeps
every key the editor doesn't show (actions, obs, train ...).
"""
from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import src.config as _cfg
from src.config import AUTO_PREFIX, DEFAULTS, ConfigError, _merge, console_of, validate
from src.tools.ram_search import dumps_compact

# value type -> label shown in the editor
TYPES = {
    "u1": "1 byte (0 to 255)",
    "i1": "1 byte, can be negative (-128 to 127)",
    "<u2": "2 bytes, low byte first (NES, SNES, Game Boy)",
    ">u2": "2 bytes, high byte first (Genesis)",
    "<i2": "2 bytes, can be negative, low byte first",
    ">i2": "2 bytes, can be negative, high byte first",
    "<u4": "4 bytes, low byte first",
    ">u4": "4 bytes, high byte first",
    **{f"d{n}": f"{n} decimal digits, one per byte (scores, timers)" for n in range(1, 9)},
    "info": "Value from the game's built-in data (by name)",
}

# reward rule op -> how the editor says it
REWARD_OPS = {
    "delta": "changes (points for each unit it moves)",
    "record": "beats its best (points for each unit past it)",
    "increase": "goes up",
    "decrease": "goes down",
    "eq": "equals",
    "ne": "is not",
    "lt": "is below",
    "le": "is at most",
    "gt": "is above",
    "ge": "is at least",
    "in": "is one of",
}
DONE_OPS = {**{k: v for k, v in REWARD_OPS.items() if k not in ("delta", "record")},
            "stuck": "stops beating its best for (seconds)"}
NEEDS_VALUE = {"eq", "ne", "lt", "le", "gt", "ge", "stuck"}


def _num(x) -> str:
    return f"{float(x):g}"


def _pts(x) -> str:
    x = float(x)
    return f"{'+' if x >= 0 else ''}{x:g} point{'s' * (abs(x) != 1)}"


def describe_condition(rule: dict) -> str:
    op, var = rule["op"], rule["var"]
    if op in ("increase", "decrease"):
        return f"{var} {REWARD_OPS[op]}"
    if op == "in":
        return f"{var} is one of {', '.join(_num(v) for v in rule.get('values', []))}"
    if op == "stuck":
        return f"{var} stops beating its best for {_num(rule.get('value', 10))} seconds"
    if op in NEEDS_VALUE:
        return f"{var} {REWARD_OPS[op]} {_num(rule.get('value', 0))}"
    return f"{var} {op}"


def describe_rule(rule: dict) -> str:
    """Reward rule -> sentence, e.g. 'When lives goes down: -25 points'. Rules the reward finder picked by itself
    say so."""
    return _describe_rule(rule) + ("   [found automatically]" if rule.get("auto") else "")


def _describe_rule(rule: dict) -> str:
    if rule["op"] in ("delta", "record"):
        s = f"{rule['var']} changes: {_pts(rule.get('scale', 1.0))} per unit" if rule["op"] == "delta" else \
            f"{rule['var']} beats its best this try: {_pts(rule.get('scale', 1.0))} per unit past it"
        lo, hi = rule.get("clip") or (None, None)
        if lo is not None and hi is not None:
            s += f" (limited to {_num(lo)} .. {_num(hi)} per step)"
        elif lo is not None:
            s += f" (at least {_num(lo)} per step)"
        elif hi is not None:
            s += f" (at most {_num(hi)} per step)"
        return s
    return f"When {describe_condition(rule)}: {_pts(rule.get('reward', 1.0))}"


def describe_type(spec: dict) -> str:
    if "info" in spec:
        return f"game data '{spec['info']}'"
    return TYPES.get(spec.get("type", "u1"), spec.get("type", "u1")).split(" (")[0]


# ---- combined values: {"x_page": 256, "x_screen": 1} <-> "x_page * 256 + x_screen" -----------------------
def format_formula(terms: dict) -> str:
    parts = []
    for name, w in terms.items():
        w = float(w)
        parts.append(name if w == 1 else f"{name} * {w:g}")
    return " + ".join(parts).replace("+ -", "- ") if parts else ""


_TERM = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?:[*x×]\s*(-?[0-9.]+))?\s*$")


def parse_formula(text: str) -> dict[str, float]:
    """'x_page * 256 + x_screen' -> {'x_page': 256, 'x_screen': 1}. Raises ValueError."""
    text = text.strip().replace("−", "-")
    if not text:
        raise ValueError("formula is empty")
    text = re.sub(r"\s-\s*", " + -1 * ", " " + text).strip()
    out: dict[str, float] = {}
    for part in text.split("+"):
        part = part.strip()
        if not part:
            continue
        sign = 1.0
        while part.startswith("-1 *"):
            sign, part = -sign, part[4:].strip()
        m = _TERM.match(part)
        if not m:
            raise ValueError(f"can't read '{part}': write it like  x_page * 256 + x_screen")
        w = sign * (float(m.group(2)) if m.group(2) else 1.0)
        out[m.group(1)] = out.get(m.group(1), 0.0) + w
    return {k: (int(v) if float(v).is_integer() else v) for k, v in out.items()}


# ---- files ----------------------------------------------------------------------------------------------
def slug_of(game: str) -> str:
    return game.rsplit("-v", 1)[0]


def new_config(game: str) -> dict:
    """Starting config for a game with no file yet: no rewards (so curiosity trains it), episode ends on the
    game's own game over."""
    return {"game": game, "console": console_of(game), "done": {"any": [], "use_backend": True},
            "ram": {"vars": {}, "derived": {}}, "reward": {"step_penalty": 0.0, "rules": []}}


def config_path_for(game: str) -> Path:
    return _cfg.CONFIG_DIR / console_of(game) / f"{slug_of(game)}.json"


def ensure_config(name_or_auto: str) -> tuple[str, Path]:
    """Launcher game name -> (config name, file). `retro:<Game>` gets a new configs/ file (or the existing
    one for that game), so it can be edited."""
    if name_or_auto.startswith(AUTO_PREFIX):
        game = name_or_auto[len(AUTO_PREFIX):]
        path = config_path_for(game)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(dumps_compact(new_config(game)) + "\n")
    else:
        from src.config import resolve_path
        path = resolve_path(name_or_auto)
    root = _cfg.CONFIG_DIR
    return path.relative_to(root).with_suffix("").as_posix() if path.is_relative_to(root) else str(path), path


def load_raw(path: Path) -> dict:
    raw = json.loads(Path(path).read_text())
    raw.setdefault("ram", {}).setdefault("vars", {})
    raw["ram"].setdefault("derived", {})
    raw.setdefault("reward", {}).setdefault("rules", [])
    raw.setdefault("done", {}).setdefault("any", [])
    return raw


def check(raw: dict) -> None:
    """Raise ConfigError with a readable message if `raw` wouldn't load."""
    validate(_merge(DEFAULTS, copy.deepcopy(raw)))


def save_raw(path: Path, raw: dict) -> Path:
    """Validate, keep a one-time .bak of the original, then write."""
    check(raw)
    path = Path(path)
    bak = path.with_suffix(path.suffix + ".bak")
    if path.exists() and not bak.exists():
        shutil.copyfile(path, bak)
    path.write_text(dumps_compact(raw) + "\n")
    return path


def var_names(raw: dict) -> list[str]:
    return [*raw["ram"]["vars"], *raw["ram"]["derived"]]


def users_of(raw: dict, name: str) -> list[str]:
    """What refers to RAM value `name` (so the editor can warn before removing it)."""
    out = [f"reward: {describe_rule(r)}" for r in raw["reward"]["rules"] if r.get("var") == name]
    out += [f"ends when: {describe_condition(r)}" for r in raw["done"]["any"] if r.get("var") == name]
    out += [f"combined value {d}" for d, terms in raw["ram"]["derived"].items() if name in terms]
    return out


def rename_var(raw: dict, old: str, new: str) -> None:
    for section in (raw["ram"]["vars"], raw["ram"]["derived"]):
        if old in section:
            section[new] = section.pop(old)
    for terms in raw["ram"]["derived"].values():
        if old in terms:
            terms[new] = terms.pop(old)
    for r in raw["reward"]["rules"] + raw["done"]["any"]:
        if r.get("var") == old:
            r["var"] = new


__all__ = ["TYPES", "REWARD_OPS", "DONE_OPS", "NEEDS_VALUE", "ConfigError", "describe_rule", "describe_condition",
           "describe_type", "format_formula", "parse_formula", "new_config", "config_path_for", "ensure_config",
           "load_raw", "save_raw", "check", "var_names", "users_of", "rename_var", "slug_of"]
