"""End-to-end smoke test: train -> run dir -> play the saved model -> manual mode, all headless."""
import json

from src.agents import play, train
from src.manual import manual_play
from tests.conftest import FREE_GAME


def test_train_play_manual(tmp_path):
    run = train.main(["--config", FREE_GAME, "--timesteps", "256", "--n-envs", "2", "--n-steps", "64",
                      "--checkpoint-every", "128", "--watch", "--runs-dir", str(tmp_path)])
    assert run.parent == tmp_path / "Airstriker-Genesis"
    for f in ("final_model.zip", "config.json", "args.json", "logs/progress.csv", "monitor/0.monitor.csv"):
        assert (run / f).exists(), f
    assert list((run / "checkpoints").glob("ppo_*_steps.zip"))
    assert json.loads((run / "config.json").read_text())["_slug"] == "Airstriker-Genesis"

    play.main(["--run", str(run), "--n-envs", "4", "--speed", "0", "--max-steps", "50"])
    play.main(["--run", str(run), "--n-envs", "2", "--speed", "2", "--view", "spotlight", "--max-steps", "20"])
    play.main(["--run", str(run), "--n-envs", "1", "--speed", "0", "--max-steps", "20", "--moves", "best"])
    manual_play.main(["--config", FREE_GAME, "--speed", "0", "--frames", "120"])


def test_confidence_hint():
    from src.agents.play import confidence_note
    assert "still learning" in confidence_note(0.2, best=False)
    assert "Pick moves" in confidence_note(0.2, best=True)
    assert confidence_note(0.9, best=True) == "sure 90%"
    from src.agents.play import unsure_notice
    assert unsure_notice(0.9, best=True) == ""
    assert "Like training" in unsure_notice(0.2, best=True)
