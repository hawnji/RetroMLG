"""Opt-in rightward platform training. All clocks are emulator frames, not policy steps."""
from __future__ import annotations

from copy import deepcopy
import re


def supported(game):
    return bool(re.fullmatch(r"SuperMarioBros(?:DuckHunt)?-Nes(?:-v\d+)?", game, re.I))


def preset(source):
    cfg = deepcopy(source)
    cfg.pop("goal", None)
    ram = cfg["ram"]
    if supported(cfg["game"]):
        # The combination cartridge must be started in the platform game, not the gun game.
        ram = cfg["ram"] = {
            "vars": {k: {"address": hex(a), "type": "i1" if k == "lives" else "u1"}
                     for k, a in dict(page=0x6d, offset=0x86, player_state=0xe, lives=0x75a,
                                      screen_x=0x3ad, screen_y=0x3b8).items()},
            "derived": {"world_x": {"page": 256, "offset": 1},
                        "camera": {"page": 256, "offset": 1, "screen_x": -1}}}
        cfg["tracking"] = dict(x="world_x", y="screen_y", camera_x="camera", offset_x=8, offset_y=8)
    names = set(ram["vars"]) | set(ram.get("derived", {}))
    x = cfg.get("tracking", {}).get("x")
    if x not in names or "lives" not in names:
        raise ValueError("Map a rightward world X coordinate and lives in Smart Scan before using Platformer.")
    cfg["platformer"] = dict(x=x, classic=supported(cfg["game"]), stall_frames=300)
    cfg["actions"] = [[], ["RIGHT"], ["RIGHT", "B"], ["RIGHT", "A"],
                      ["RIGHT", "A", "B"], ["A"], ["LEFT"], ["LEFT", "A"]]
    cfg["reward"] = dict(rules=[], step_penalty=0., curiosity="off")
    cfg["done"] = dict(any=[], use_backend=not supported(cfg["game"]))
    cfg["train"] = dict(cfg.get("train", {}), n_steps=256, batch_size=256, learning_rate=.0002,
                        ent_coef=.012, gamma=.995, gae_lambda=.97, n_epochs=4)
    return cfg


class Progress:
    def __init__(self, settings):
        self.settings = settings
        self.key = settings["x"]

    def reset(self, values):
        self.active = False
        self.origin = self.furthest = values[self.key]
        self.lives = values["lives"]
        self.distance = self.frames = self.idle = self.stuck = self.loops = 0
        self.reason = ""
        self.visited = set()
        self.last_cell = None
        self.parts = {}

    def step(self, values):
        self.frames += 1
        state = values.get("player_state") if self.settings["classic"] else None
        x = values[self.key]
        self.parts = {}
        if state in (6, 11) or values["lives"] < self.lives:
            self.reason = "death"
            self.parts["Death"] = -5.
        elif state in (4, 5) and self.active:
            self.reason = "finish"
            self.parts["Finish"] = 50.
        elif not self.active and self.settings["classic"] and state != 8:
            # Level intro. Never pay for automatic placement of the player.
            if self.frames >= 600:
                self.reason = "inactive"
        else:
            if not self.active:
                if self.settings["classic"]:
                    self.origin = self.furthest = x
                self.active = True
            advance = x - self.furthest
            if advance > 0:
                before = self.distance
                self.furthest = x
                self.distance = x - self.origin
                self.parts["New ground"] = min(advance, 8)*.05
                if int(self.distance//128) > int(before//128):
                    self.parts["Checkpoint"] = 2.
                self.stuck = 0
                self.visited.clear()
            else:
                self.stuck += 1
                self.idle += int(self.stuck > 30)
                cell = int(x//16)
                if cell != self.last_cell and cell in self.visited:
                    self.loops += 1
                    self.parts["Repeated ground"] = -.1
                self.visited.add(cell)
                self.last_cell = cell
                if self.stuck > 30:
                    self.parts["No progress"] = -.01
                if self.stuck >= self.settings["stall_frames"]:
                    self.reason = "stall"
                    self.parts["Stall"] = -3.
        return sum(self.parts.values()), bool(self.reason)

    def report(self):
        return dict(distance=self.distance, reason=self.reason or "timeout", seconds=self.frames/60,
                    idle=self.idle/60, loops=self.loops, success=self.reason == "finish")


def validate_start(cfg, seed=0):
    """Test the same save with idle, random, running, and running jumps before spending training time."""
    import numpy as np
    from src.env.base_env import RetroMLGEnv
    env = RetroMLGEnv(cfg)
    result = {}
    try:
        rng = np.random.default_rng(seed)
        for name in ("idle", "random", "run", "jump"):
            env.reset(seed=seed)
            score = 0.
            for step in range(max(1, 600//env.frame_skip)):
                a = {"idle": 0, "run": 2, "jump": 4 if step % 24 < 10 else 2,
                     "random": int(rng.integers(len(cfg["actions"])))}[name]
                _, r, done, truncated, _ = env.step(a)
                score += r
                if done or truncated:
                    break
            result[name] = dict(env.reward_fn.platform.report(), points=round(score, 3))
    finally:
        env.close()
    idle = result["idle"]
    result["passed"] = (idle["distance"] <= 8 and idle["points"] <= .5 and
                        any(result[k]["distance"] >= idle["distance"]+12 and
                            result[k]["points"] > idle["points"] for k in ("run", "jump", "random")))
    return result
