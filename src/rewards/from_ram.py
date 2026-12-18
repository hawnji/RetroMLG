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
  record              reward = scale * (how far cur goes past its best of this try), optionally clipped.
                      Going back and forth earns nothing, so it can't be farmed (the reward finder uses it)
  increase/decrease   fires when the value went up/down since last step
  eq ne lt le gt ge   fires when `cur <op> value`
  in                  fires when cur is in `values`
  stuck               fires when the value hasn't gone past its best of this episode for `value` seconds
                      (60 frames each), e.g. Mario's x position while he runs into a pipe. Use it in
                      "done" to end hopeless episodes early so training doesn't waste time on them.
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
        from src.rewards.goals import Objective, validate_goal
        from src.rewards.platformer import Progress
        self.platform = Progress(cfg["platformer"]) if cfg.get("platformer") else None
        self.objective = None
        if cfg.get("goal"):
            validate_goal(cfg, cfg["goal"])
            self.objective = Objective(cfg["goal"])
        self.audit = cfg.get("_audit", False)
        self.totals = {}
        self.ram_cfg = cfg["ram"]
        self.rules = cfg["reward"]["rules"]
        self.step_penalty = float(cfg["reward"].get("step_penalty", 0.0))
        self.done_rules = cfg["done"]["any"]
        self.prev: dict[str, float] | None = None
        # "stuck" rules: best value so far and frames since it last improved, per rule.
        self._stuck: dict[int, list[float]] = {}
        self._best: dict[int, float] = {}  # "record" rules: best value of this try, per rule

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
        self._stuck = {}
        self._best = {}
        self.totals.clear()
        if self.platform:
            self.platform.reset(self.prev)
        if self.objective:
            self.objective.reset(self.prev)
        return self.prev

    def _fires(self, rule: dict, cur: float, prev: float) -> bool:
        op = rule["op"]
        if op == "stuck":
            st = self._stuck.setdefault(id(rule), [cur, 0])
            if cur > st[0]:
                st[0], st[1] = cur, 0
            else:
                st[1] += 1
            return st[1] >= float(rule.get("value", 10)) * 60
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
        if self.platform:
            points, done = self.platform.step(cur)
            if self.audit:
                for name, amount in self.platform.parts.items():
                    self.totals[name] = self.totals.get(name, 0.) + amount
            self.prev = cur
            return points, done, cur
        if self.objective:
            points = self.objective.step(cur)
            if self.audit:
                self.totals["Milestones + finish"] = self.totals.get("Milestones + finish", 0.) + points
            self.prev = cur
            return points, self.objective.finished is not None or any(
                self._fires(r, cur[r["var"]], prev[r["var"]]) for r in self.done_rules), cur
        reward = -self.step_penalty
        if self.audit:
            self.totals["Time penalty"] = self.totals.get("Time penalty", 0.) + reward
        for r in self.rules:
            before = reward
            c, p = cur[r["var"]], prev[r["var"]]
            if r["op"] == "delta":
                d = (c - p) * float(r.get("scale", 1.0))
                if "clip" in r:
                    d = float(np.clip(d, *r["clip"]))
                reward += d
            elif r["op"] == "record":
                best = self._best.setdefault(id(r), p)
                d = 0.0
                if c > best:
                    d = (c - best) * float(r.get("scale", 1.0))
                    self._best[id(r)] = c
                if "clip" in r:
                    d = float(np.clip(d, *r["clip"]))
                reward += d
            elif self._fires(r, c, p):
                reward += float(r.get("reward", 1.0))
            if self.audit:
                key = r["var"] + " " + r["op"]
                self.totals[key] = self.totals.get(key, 0.) + (reward - before)
        done = any(self._fires(r, cur[r["var"]], prev[r["var"]]) for r in self.done_rules)
        self.prev = cur
        return reward, done, cur
