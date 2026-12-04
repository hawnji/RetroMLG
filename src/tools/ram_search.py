"""Cheat-search style RAM finder, used by the RAM inspector in manual mode (src/manual/inspector.py).

Start a search, play a little, then narrow the candidates with what you know happened to the value
("lives went down", "coins went up by 1", "it's 3 now"). Repeat until a few addresses are left,
add them to the watch list, and export them into the game's config as ram vars.

Addresses are in the config's view of RAM (after ram.byteswap16), so exported vars just work.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

# name -> (label shown in the panel, test(cur, prev, value))
FILTERS = {
    "same":    ("unchanged",       lambda c, p, v: c == p),
    "changed": ("changed",         lambda c, p, v: c != p),
    "up":      ("increased",       lambda c, p, v: c > p),
    "down":    ("decreased",       lambda c, p, v: c < p),
    "up1":     ("increased by 1",  lambda c, p, v: c == p + 1),
    "down1":   ("decreased by 1",  lambda c, p, v: c == p - 1),
    "eq":      ("equals",          lambda c, p, v: c == v),
}


def size_types(console: str) -> list[str]:
    """Value types to search with: 1 byte, then 2 bytes in the console's byte order."""
    big = console.lower() in ("genesis", "megadrive", "sms", "gamegear", "32x")
    return ["u1", ">u2" if big else "<u2"]


def read_values(ram: np.ndarray, addrs: np.ndarray, typ: str) -> np.ndarray:
    """Value of type `typ` at each address (int64 so comparisons like p + 1 can't overflow)."""
    ram = np.asarray(ram, dtype=np.uint8)
    if typ == "u1":
        return ram[addrs].astype(np.int64)
    lo, hi = ram[addrs].astype(np.int64), ram[addrs + 1].astype(np.int64)
    return hi << 8 | lo if typ.startswith("<") else lo << 8 | hi


class RamSearch:
    def __init__(self, typ: str = "u1"):
        self.typ = typ
        self.addrs: np.ndarray | None = None  # remaining candidates; None = no search started
        self.prev: np.ndarray | None = None   # their values at the last step
        self.history: list[str] = []

    @property
    def active(self) -> bool:
        return self.addrs is not None

    def start(self, ram: np.ndarray, typ: str | None = None) -> int:
        """New search over every address, remembering current values."""
        self.typ = typ or self.typ
        n = len(ram) - (0 if self.typ == "u1" else 1)
        self.addrs = np.arange(n, dtype=np.int64)
        self.prev = read_values(ram, self.addrs, self.typ)
        self.history = ["start"]
        return len(self.addrs)

    def filter(self, ram: np.ndarray, name: str, value: int | None = None) -> int:
        """Keep candidates whose change since the last step matches `name`. Returns how many remain."""
        if not self.active:
            self.start(ram)
        if name == "eq" and value is None:
            raise ValueError("'eq' needs a value")
        cur = read_values(ram, self.addrs, self.typ)
        keep = FILTERS[name][1](cur, self.prev, value)
        self.addrs, self.prev = self.addrs[keep], cur[keep]
        self.history.append(FILTERS[name][0] + (f" {value}" if name == "eq" else ""))
        return len(self.addrs)

    def candidates(self, ram: np.ndarray, limit: int = 200) -> list[tuple[int, int, int]]:
        """(address, current value, value at last step) for the first `limit` candidates."""
        if not self.active:
            return []
        a = self.addrs[:limit]
        return list(zip(a.tolist(), read_values(ram, a, self.typ).tolist(), self.prev[:limit].tolist()))


def var_spec(addr: int, typ: str) -> dict:
    return {"address": f"0x{addr:04X}", "type": typ}


def export_vars(config_path: str | Path, new_vars: dict[str, dict]) -> Path:
    """Add/replace `new_vars` in the config file's ram.vars. Keeps a .bak of the original once.
    Rules are left to you: the vars show up live in manual mode (F1) to write rules against."""
    path = Path(config_path)
    raw = json.loads(path.read_text())
    bak = path.with_suffix(path.suffix + ".bak")
    if not bak.exists():
        shutil.copyfile(path, bak)
    ram = raw.setdefault("ram", {})
    ram.setdefault("vars", {}).update(new_vars)
    path.write_text(dumps_compact(raw) + "\n")
    return path


def dumps_compact(obj, indent: int = 2, width: int = 100, _level: int = 0) -> str:
    """JSON like the hand-written configs: nested, but short lists/objects stay on one line."""
    flat = json.dumps(obj)
    if not isinstance(obj, (dict, list)) or len(flat) + indent * _level <= width and _level > 0:
        return flat
    pad, inner = " " * indent * _level, " " * indent * (_level + 1)
    if isinstance(obj, dict):
        if not obj:
            return "{}"
        items = [f"{inner}{json.dumps(k)}: {dumps_compact(v, indent, width, _level + 1)}" for k, v in obj.items()]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    if not obj:
        return "[]"
    items = [inner + dumps_compact(v, indent, width, _level + 1) for v in obj]
    return "[\n" + ",\n".join(items) + f"\n{pad}]"
