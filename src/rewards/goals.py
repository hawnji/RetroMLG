"""Explicit objectives, kept separately from a game's reusable RAM rules."""
from __future__ import annotations

import math


def validate_goal(cfg, goal):
    kind, value = goal["kind"], float(goal["target"])
    if kind not in ("gain", "reach", "below", "survive") or not math.isfinite(value):
        raise ValueError("Choose a goal and a finite target.")
    if kind in ("gain", "survive") and value <= 0:
        raise ValueError("Use a target above zero.")
    if kind != "survive" and goal["var"] not in {**cfg["ram"]["vars"], **cfg["ram"]["derived"]}:
        raise ValueError("Choose a value tracked by this game.")
    if kind == "survive" and value * 60 > cfg["max_episode_steps"] * cfg["frame_skip"]:
        raise ValueError("This duration exceeds the game's attempt limit.")


def describe(goal):
    kind, target = goal["kind"], goal["target"]
    if kind == "survive":
        return f"Survive {target:g} seconds"
    var = goal["var"]
    if kind == "gain":
        return f"Gain {target:g} in {var}"
    return f"{var} {'≥' if kind == 'reach' else '≤'} {target:g}"


class Objective:
    def __init__(self, goal):
        self.goal = goal

    def reset(self, values):
        self.start = values.get(self.goal.get("var"), 0)
        self.frames = self.best = self.paid = 0
        self.finished = None

    def step(self, values):
        self.frames += 1
        g = self.goal
        kind, target = g["kind"], g["target"]
        if kind == "survive":
            progress = self.frames / (60 * target)
        else:
            change = values[g["var"]] - self.start
            direction = -1 if kind == "below" else 1
            span = target if kind == "gain" else (target - self.start) * direction
            if span <= 0:
                raise ValueError("Goal already met at this start. Choose another save or a more distant target.")
            progress = direction * change / span
        self.best = max(self.best, min(1., progress))
        # A high-water mark pays each milestone once. Backtracking cannot earn points again.
        crossed = int(4 * self.best)
        points = 2 * (min(crossed, 3) - min(self.paid, 3))
        if crossed == 4 and self.finished is None:
            self.finished = self.frames / 60
            points += 10
        self.paid = crossed
        return float(points)

    def report(self):
        return {"best": self.best, "success": self.finished is not None, "seconds": self.finished}


def summary(path):
    import json
    rows = []
    if not path.exists():
        return ""
    with path.open(encoding="utf8") as f:
        for line in f:
            try:
                row = json.loads(line)
            except ValueError:  # a live writer may still be appending
                continue
            if rows and rows[-1]["name"] != row["name"]:
                rows.clear()
            rows.append(row)
    if not rows:
        return "Waiting for the first goal attempt..."
    times = [r["seconds"] for r in rows if r["success"]]
    fastest = f"{min(times):.2f}s" if times else "—"
    return (f"{rows[-1]['name']}    /    Completed {len(times)}/{len(rows)} ({len(times)/len(rows):.0%})"
            f"    /    Best {max(r['best'] for r in rows):.0%}    /    Fastest {fastest}")
