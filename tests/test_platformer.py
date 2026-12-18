"""Platform scoring and policy protection, using synthetic RAM and the bundled test game."""
import json
import pytest

from src.agents.platform_coach import Coach, Schedule, practice_probability
from src.rewards.platformer import Progress, preset, validate_start
from src.runs import model_config, model_steps
from tests.conftest import FREE_GAME


def sample(x=40, state=8, lives=2):
    return dict(world_x=x, player_state=state, lives=lives)


def classic():
    cfg = preset(dict(game="SuperMarioBrosDuckHunt-Nes-v0", ram={}))
    assert ["RIGHT", "A", "B"] in cfg["actions"]
    assert not any("START" in a or "SELECT" in a for a in cfg["actions"])
    p = Progress(cfg["platformer"])
    p.reset(sample(0, 0))
    return p


def test_intro_loops_and_stall():
    p = classic()
    for _ in range(150):
        assert p.step(sample(0, 0)) == (0, False)
    assert p.step(sample()) == (0, False)
    for x in range(41, 168):
        assert p.step(sample(x)) == (.05, False)
    assert p.step(sample(168)) == (2.05, False)
    for i in range(300):
        score, done = p.step(sample(100 if i%2 else 168))
        assert score <= 0 and done == (i == 299)
    assert p.reason == "stall" and p.distance == 128 and p.idle == 270 and p.loops > 0


@pytest.mark.parametrize("values", [sample(300, 11), sample(300, 6), sample(300, 8, 1)])
def test_death_never_pays_for_last_frame(values):
    p = classic()
    p.step(sample())
    assert p.step(values) == (-5, True)
    assert p.reason == "death" and p.distance == 0


def test_finish_and_schedule():
    p = classic()
    p.step(sample())
    assert p.step(sample(400, 4)) == (50, True)
    assert p.report()["success"]
    s = Schedule()
    assert [s.observe(x) for x in (100, 95, 90, 110, 60, 65, 70, 95)] == [
        "best", "hold", "explore", "best", "hold", "explore", "recover", "explore"]
    assert [practice_probability(t) for t in (0, .5, .8, 1)] == [.65, .3, 0., 0.]


def test_real_validation_and_resume(tmp_path, monkeypatch):
    from src.agents import train
    from src.tools.graphs import read_records
    from src.env.states import find_state
    from shutil import copyfile
    primary = find_state("Airstriker-Genesis-v0", "Level1")
    practice = tmp_path / "practice.state"
    copyfile(primary, practice)
    args = ["--n-envs", "1", "--n-steps", "64", "--device", "cpu", "--record", "off",
            "--timesteps", "128", "--training-mode", "continuous"]
    run = train.main([*args, "--config", FREE_GAME, "--platformer", "--state", f"Level1,{practice}",
                      "--runs-dir", str(tmp_path)])
    assert model_steps(run / "best_model.zip") == 128
    assert len(read_records(run / "evaluation.jsonl")) == 1
    assert len(json.loads(next(run.glob("validation-*.json")).read_text())) == 2
    train.main([*args, "--resume", str(run)])
    assert model_steps(run / "final_model.zip") == 256
    assert len(read_records(run / "evaluation.jsonl")) == 2
    assert read_records(run / "platform.jsonl")


def test_bad_map_and_preflight(free_cfg):
    assert "platformer" not in free_cfg
    cfg = preset(free_cfg)
    check = validate_start(cfg)
    assert check["passed"] and check["idle"]["points"] < 0
    assert check["run"]["points"] > check["idle"]["points"]
    cfg["platformer"]["x"] = "gameover"
    assert not validate_start(cfg)["passed"]
    with pytest.raises(ValueError):
        preset(dict(free_cfg, tracking={}))


@pytest.mark.parametrize("mode", ["standard", "smooth", "continuous"])
def test_platform_training_recovery(tmp_path, mode, monkeypatch):
    from src.agents import train
    monkeypatch.setattr(Coach, "interval", 16)
    scores = iter((100, 50, 51, 49))
    def assess(self, policy):
        value = next(scores)
        return value, value, 0
    monkeypatch.setattr(Coach, "measure", assess)
    args = ["--config", FREE_GAME, "--runs-dir", str(tmp_path), "--platformer", "--n-envs", "1",
            "--n-steps", "16", "--timesteps", "64", "--device", "cpu", "--training-mode", mode,
            "--record", "off", "--watch"]
    run = train.main(args)
    best = run / "best_model.zip"
    assert model_steps(best) == 16 and model_steps(run / "final_model.zip") == 64
    assert model_config(best, run)["platformer"]
    rows = [json.loads(x) for x in (run / "evaluation.jsonl").read_text().splitlines()]
    assert rows[-1]["event"] == "recover" and rows[-1]["entropy"] > rows[0]["entropy"]
    from stable_baselines3 import PPO
    import torch
    a = PPO.load(best, device="cpu")
    b = PPO.load(run / "final_model.zip", device="cpu")
    assert all(torch.equal(v, b.policy.state_dict()[k]) for k, v in a.policy.state_dict().items())
    with pytest.raises(ValueError, match="new AI"):
        train.main(["--resume", str(run), "--platformer"])
