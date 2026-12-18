"""Periodic evaluation on the primary start, independent of curriculum sampling."""
from __future__ import annotations

import copy
import json
import time
from statistics import mean

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from src.env.base_env import RetroMLGEnv
from src.env.states import as_list
from src.tools.platform_eval import evaluate


class Schedule:
    def __init__(self):
        self.best = None
        self.flat = self.bad = 0

    def observe(self, score):
        if self.best is None or score > self.best:
            self.best, self.flat, self.bad = score, 0, 0
            return "best"
        self.flat += 1
        self.bad = self.bad + 1 if score < .8*self.best else 0
        if self.bad >= 3:
            self.bad = 0
            return "recover"
        return "explore" if self.flat >= 2 else "hold"


def practice_probability(fraction):
    return .65 if fraction < .5 else .3 if fraction < .8 else 0.


class Coach(BaseCallback):
    """Only change the policy between batches, after any pending optimizer step."""
    interval = 16384

    def __init__(self, cfg, run, cleanup, learner, minutes=0):
        super().__init__()
        self.cfg, self.run, self.learner = cfg, run, learner
        states = as_list(cfg["state"])
        self.practice = len(states) > 1
        self.duration = minutes*60
        self.eval = RetroMLGEnv(dict(cfg, state=states[0]))
        cleanup.callback(self.eval.close)
        self.schedule = Schedule()
        self.base_entropy = cfg["train"]["ent_coef"]
        self.path = run / "best_model.zip"
        self.log = cleanup.enter_context((run / "platform.jsonl").open("a", encoding="utf8"))
        self.events = cleanup.enter_context((run / "evaluation.jsonl").open("a", encoding="utf8"))
        self.next_check = learner.num_timesteps + self.interval
        self.last_check = None
        self.phase = None
        self.wait_for_update = None
        self.watch = None

    def _on_training_start(self):
        self.started = time.monotonic()
        self.start = self.model.num_timesteps
        self.model.ent_coef = self.learner.ent_coef = self.base_entropy
        if self.path.exists():
            from src.runs import model_config
            from src.env.ghosts import group_key
            old = model_config(self.path, self.run)
            def key(c):
                return group_key(c, as_list(c["state"])[0])
            if key(old) == key(self.cfg):
                import torch
                with torch.random.fork_rng(devices=[]):
                    previous = PPO.load(self.path, device="cpu")
                self.schedule.best = self.measure(previous.policy)[0]

    def measure(self, policy):
        def pump():
            viewer = self.watch.viewer if self.watch else None
            if viewer and not viewer.closed:
                viewer.poll()
                if not viewer.closed:
                    viewer.show([], status="Checking performance from the primary start")
        reports = evaluate(policy, self.eval, range(71, 75), pump=pump)
        distance = mean(r["distance"] for r in reports)
        wins = sum(r["success"] for r in reports)
        return distance + 10000*wins, distance, wins

    def _on_step(self):
        for info in self.locals["infos"]:
            if "platform" in info:
                print(json.dumps(dict(step=self.num_timesteps, start=info["start_index"],
                                      **info["platform"])), file=self.log, flush=True)
        return True

    def _on_rollout_start(self):
        if self.practice:
            fraction = (self.model.num_timesteps-self.start)/max(1, self.model._total_timesteps-self.start)
            # Mix in section saves early, then consolidate on the original start.
            if self.duration:
                fraction = max(fraction, (time.monotonic()-self.started)/self.duration)
            phase = practice_probability(fraction)
            if phase != self.phase:
                self.training_env.env_method("set_practice", phase)
                self.phase = phase
        if self.model.num_timesteps >= self.next_check:
            self.check()

    def check(self):
        from src.agents.train import save_model
        if self.wait_for_update:
            self.wait_for_update()
        step = self.model.num_timesteps
        self.last_check = step
        self.next_check = step + self.interval
        score, distance, wins = self.measure(self.model.policy)
        event = self.schedule.observe(score)
        if event == "best":
            save_model(self.model, self.path, self.cfg, None)
        elif event == "recover":
            import torch
            with torch.random.fork_rng(devices=[]):
                best = PPO.load(self.path, device="cpu")
            for target in {self.model, self.learner}:
                target.policy.load_state_dict(best.policy.state_dict())
                target.policy.optimizer.load_state_dict(copy.deepcopy(best.policy.optimizer.state_dict()))
        boost = min(3., 1. + .5*self.schedule.flat) if self.schedule.flat >= 2 else 1.
        self.model.ent_coef = self.learner.ent_coef = self.base_entropy * boost
        print(json.dumps(dict(step=step, distance=distance, completions=wins, event=event,
                              entropy=self.model.ent_coef)), file=self.events, flush=True)
        print(f"Platformer check at {step:,} steps   {distance:.0f} px   {event}", flush=True)

    def _on_training_end(self):
        if self.model.num_timesteps > self.start and self.last_check != self.model.num_timesteps:
            self.check()
