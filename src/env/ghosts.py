"""Compact input/position histories, one leaderboard per start and scoring setup."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from collections import Counter
from src.env.states import as_list, find_state, read_state


def rank(row):
    return (row["success"], row["progress"], row["score"], -len(row["actions"]))


def position(mapping, values):
    """World X/Y and camera origin. A missing axis is fixed at its calibrated offset."""
    return tuple(round(values.get(mapping.get(key), 0) * mapping.get("scale_"+key[-1], 1)
                       + (mapping.get("offset_"+key, 0) if len(key) == 1 else 0))
                 for key in ("x", "y", "camera_x", "camera_y"))


def group_key(cfg, state):
    relevant = {k: cfg.get(k) for k in ("game", "frame_skip", "max_episode_steps", "goal", "reward",
                                        "ram", "tracking", "actions", "done")}
    digest = hashlib.sha256(json.dumps(relevant, sort_keys=True).encode())
    if state:
        digest.update(read_state(find_state(cfg["game"], state)))
    return digest.hexdigest()[:24]


class Board:
    def __init__(self, folder, cfg, state):
        self.path = folder / (group_key(cfg, state) + ".json")
        self.changed = False
        self.cfg = dict(cfg, state=state)
        self.top, self.ends, self.count = [], Counter(), 0
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf8"))
            self.top, self.count = data["top"], data["count"]
            self.ends.update(data["ends"])

    def submit(self, actions, path, info, score):
        goal = info.get("platform") or info.get("goal", {})
        success = bool(goal.get("success"))
        row = dict(actions=actions, path=path, score=round(float(score), 5),
                   success=success, progress=goal.get("distance", goal.get("best", 0)), ended=info.get("ended", False))
        self.count += 1
        if path and row["ended"] and not success and goal.get("reason") not in ("stall", "inactive"):
            x, y = path[-1][:2]
            self.ends[f"{x//12},{y//12}"] += 1
        self.top.append(row)
        self.top.sort(key=rank, reverse=True)
        del self.top[10:]
        self.changed = True

    def flush(self):
        if self.changed:
            self.path.parent.mkdir(exist_ok=True, parents=True)
            tmp = self.path.with_suffix(f".{os.getpid()}.tmp")
            with tmp.open("w", encoding="utf8") as f:
                json.dump(dict(cfg=self.cfg, top=self.top, ends=self.ends, count=self.count), f,
                          separators=(",", ":"))
            tmp.replace(self.path)
            self.changed = False


class History:
    def __init__(self, folder, cfg, n):
        self.mapping = cfg.get("tracking", {})
        self.tracked = any(self.mapping.get(k) for k in ("x", "y"))
        self.boards = []
        by_path = {}
        for state in as_list(cfg.get("state")) or [None]:
            board = Board(Path(folder), cfg, state)
            self.boards.append(by_path.setdefault(board.path, board))
        self.inputs, self.paths = ([[] for _ in range(n)] for _ in range(2))
        self.current = [None]*n
        self.returns = [0.]*n
        self.lives = [None]*n

    def step(self, actions, infos, rewards, dones):
        for i, info in enumerate(infos):
            if info.get("frozen"):
                continue
            board = self.boards[info.get("start_index", 0)]
            self.current[i] = board
            self.inputs[i].append(int(actions[i]))
            self.returns[i] += float(rewards[i])
            if self.tracked:
                point = position(self.mapping, info["vars"])
                self.paths[i].append(point)
                lives = info["vars"].get("lives")
                if lives is not None and self.lives[i] is not None and lives < self.lives[i] and not dones[i]:
                    board.ends[f"{point[0]//12},{point[1]//12}"] += 1
                self.lives[i] = lives
            if dones[i]:
                score = info.get("episode", {}).get("r", self.returns[i])
                if board.cfg["reward"].get("curiosity") == "only":
                    score = self.returns[i]
                board.submit(self.inputs[i], self.paths[i], info, score)
                self.inputs[i], self.paths[i], self.returns[i] = [], [], 0.
                self.lives[i] = None

    def flush(self):
        for board in self.boards:
            board.flush()
