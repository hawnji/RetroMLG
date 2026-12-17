"""Integration checks for overlapped PPO, guided objectives and demonstration handoff."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from src.agents import train
from src.rewards.goals import Objective, summary, validate_goal
from src.runs import model_config, model_steps
from tests.conftest import FREE_GAME


def test_payout_only_on_new_milestones():
    goal = Objective(dict(kind="gain", var="score", target=40))
    goal.reset({"score": 60})
    assert [goal.step({"score": n}) for n in [70, 62, 70, 90, 100, 110]] == [2, 0, 0, 4, 10, 0]
    assert goal.report() == {"best": 1., "seconds": 5 / 60, "success": True}
    goal.reset({"score": 60})
    assert goal.report()["best"] == 0
    goal = Objective(dict(kind="below", var="time", target=10))
    goal.reset({"time": 30})
    assert goal.step({"time": 20}) == 4


def test_invalid_target(free_cfg):
    for g in [dict(kind="gain", var="missing", target=1), dict(kind="survive", target=0),
              dict(kind="survive", target=10000)]:
        with pytest.raises(ValueError):
            validate_goal(free_cfg, g)


@pytest.mark.parametrize("mode", ["standard", "smooth", "continuous"])
def test_learning_with_goals(mode, tmp_path):
    base = ["--runs-dir", str(tmp_path), "--training-mode", mode, "--device", "cpu", "--n-envs", "1",
            "--timesteps", "64", "--n-steps", "16", "--record", "off", "--checkpoint-every", "32"]
    goal = {"kind": "survive", "target": .5}
    run = train.main([*base, "--config", FREE_GAME, "--state", "Level1", "--goal", json.dumps(goal), "--watch"])
    path = run / "final_model.zip"
    assert model_steps(path) == 64
    assert model_config(path, run)["goal"] == goal
    assert "100%" in summary(run / "goals.jsonl")
    assert PPO.load(path, device="cpu")._n_updates == 16
    out = train.main([*base, "--resume", str(run)])
    assert out == run and model_steps(path) == 128
    assert PPO.load(path, device="cpu")._n_updates == 32
    assert model_steps(run / "checkpoints" / "ppo_96_steps.zip") == 96


def test_continuous_overlaps_without_mutating_actor(monkeypatch, tmp_path):
    import threading
    training, collecting = threading.Event(), threading.Event()
    original_train, original_collect = PPO.train, PPO.collect_rollouts
    batches = []

    def update(self):
        training.set()
        assert collecting.wait(10)
        original_train(self)

    def collect(self, env, callback, buffer, size):
        if batches:
            assert training.wait(10)
            collecting.set()
        params = [p.detach().clone() for p in self.policy.parameters()]
        result = original_collect(self, env, callback, buffer, size)
        assert all(torch.equal(a, b) for a, b in zip(params, self.policy.parameters()))
        batches.append((id(buffer), self._n_updates))
        return result

    monkeypatch.setattr(PPO, "train", update)
    monkeypatch.setattr(PPO, "collect_rollouts", collect)
    train.main(["--config", FREE_GAME, "--training-mode", "continuous", "--runs-dir", str(tmp_path),
                "--n-envs", "1", "--device", "cpu", "--timesteps", "48", "--n-steps", "16", "--record", "off"])
    assert [n for _, n in batches] == [0, 0, 4]
    assert batches[0][0] != batches[1][0] and batches[0][0] == batches[2][0]


def test_demo_marks_a_real_start(tmp_path, monkeypatch, capsys):
    import pygame
    from src.manual import manual_play
    from src.env import states
    from src.manual.viewer import GridViewer
    monkeypatch.setattr(states, "STATES_DIR", tmp_path)
    keys = iter([pygame.K_F6, None, pygame.K_F7])
    def poll(viewer):
        key = next(keys)
        return [pygame.event.Event(pygame.KEYDOWN, key=key, unicode="")] if key else []
    monkeypatch.setattr(GridViewer, "poll", poll)
    manual_play.main(["--config", FREE_GAME, "--teach-goal", "--speed", "0"])
    data = next(line for line in capsys.readouterr().out.splitlines() if line.startswith("GOAL_DEMO "))
    name, before, after = json.loads(data.split(" ", 1)[1])
    assert name == "save-01" and "score" in before and "score" in after
    assert list(tmp_path.rglob("*.state"))
