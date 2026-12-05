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
    manual_play.main(["--config", FREE_GAME, "--speed", "0", "--frames", "120"])
