"""Reward + episode-end rules driven by a RAM address map from the game config.

Config shape (see configs/nes/SuperMarioBros-Nes.json):

    "ram": {
      "byteswap16": false,             # Genesis RAM is word-swapped by the core
      "vars": {
        "x_page":  {"address": "0x6D", "type": "u1"},
        "time":    {"address": "0x7F8", "type": "d3"},   # 3 bytes, one decimal digit each
        "score":   {"info": "score"}                     # fallback: read the backend's info dict
      },
      "derived": {"x_pos": {"x_page": 256, "x_screen": 1}}  # weighted sum of vars
    },
    "reward": {
      "step_penalty": 0.01,
      "rules": [
        {"var": "x_pos", "op": "delta", "scale": 0.1, "clip": [-1, 3]},
        {"var": "lives", "op": "decrease", "reward": -25}
      ]
    },
    "done": {"any": [{"var": "lives", "op": "decrease"}]}

Types: any numpy dtype string ("u1", "i1", ">u2", "<u4", ...) or "dN" for N BCD-style digit bytes.

Ops:
  delta               reward = scale * (cur - prev), optionally clipped
  increase/decrease   fires when the value went up/down since last step
  eq ne lt le gt ge   fires when `cur <op> value`
  in                  fires when cur is in `values`
"""
from __future__ import annotations

import operator
from typing import Mapping

import numpy as np

_CMP = {
    "eq": operator.eq, "ne": operator.ne, "lt": operator.lt,
    "le": operator.le, "gt": operator.gt, "ge": operator.ge,
}


def _parse_addr(a) -> int:
    return int(a, 0) if isinstance(a, str) else int(a)


def read_var(ram: np.ndarray, spec: Mapping, info: Mapping | None = None) -> float:
    if "info" in spec:
        return float((info or {}).get(spec["info"], 0))
    addr = _parse_addr(spec["address"])
    typ = spec.get("type", "u1")
    if typ.startswith("d"):  # one decimal digit per byte
        n = int(typ[1:])
        val = 0
        for b in ram[addr:addr + n]:
            val = val * 10 + int(b) % 10
        return float(val)
    dt = np.dtype(typ)
    raw = bytes(ram[addr:addr + dt.itemsize])
    if len(raw) < dt.itemsize:
        raise IndexError(f"address {addr:#x} out of RAM range ({len(ram)} bytes)")
    return float(np.frombuffer(raw, dtype=dt)[0])


class RamReward:
    def __init__(self, cfg: dict):
        self.ram_cfg = cfg["ram"]
        self.rules = cfg["reward"]["rules"]
        self.step_penalty = float(cfg["reward"].get("step_penalty", 0.0))
        self.done_rules = cfg["done"]["any"]
        self.prev: dict[str, float] | None = None

    def view(self, ram: np.ndarray) -> np.ndarray:
        """RAM with the config's addressing applied (byteswap16 undoes Genesis word swapping)."""
        if self.ram_cfg.get("byteswap16"):
            ram = ram.reshape(-1, 2)[:, ::-1].reshape(-1)
        return ram

    def read_all(self, ram: np.ndarray, info: Mapping | None = None) -> dict[str, float]:
        ram = self.view(ram)
        vals = {k: read_var(ram, s, info) for k, s in self.ram_cfg["vars"].items()}
        for name, terms in self.ram_cfg.get("derived", {}).items():
            vals[name] = sum(vals[t] * w for t, w in terms.items())
        return vals

    def reset(self, ram: np.ndarray, info: Mapping | None = None) -> dict[str, float]:
        self.prev = self.read_all(ram, info)
        return self.prev

    @staticmethod
    def _fires(rule: dict, cur: float, prev: float) -> bool:
        op = rule["op"]
        if op == "increase":
            return cur > prev
        if op == "decrease":
            return cur < prev
        if op == "in":
            return cur in rule["values"]
        return _CMP[op](cur, rule["value"])

    def step(self, ram: np.ndarray, info: Mapping | None = None) -> tuple[float, bool, dict[str, float]]:
        """Returns (reward, done, vars). Compares against the previous call."""
        cur = self.read_all(ram, info)
        prev = self.prev if self.prev is not None else cur
        reward = -self.step_penalty
        for r in self.rules:
            c, p = cur[r["var"]], prev[r["var"]]
            if r["op"] == "delta":
                d = (c - p) * float(r.get("scale", 1.0))
                if "clip" in r:
                    d = float(np.clip(d, *r["clip"]))
                reward += d
            elif self._fires(r, c, p):
                reward += float(r.get("reward", 1.0))
        done = any(self._fires(r, cur[r["var"]], prev[r["var"]]) for r in self.done_rules)
        self.prev = cur
        return reward, done, cur
