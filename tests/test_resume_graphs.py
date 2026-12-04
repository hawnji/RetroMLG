"""Resume, checkpoint picking and the training-graph data, on the free Airstriker ROM."""
import json
import os

import numpy as np
import pytest

from src.agents import play, train
from src.runs import list_models, load_episodes, model_steps, pick_model, rolling_mean, run_of
from src.tools import graphs
from tests.conftest import FREE_GAME

BASE = ["--n-envs", "2", "--n-steps", "64", "--checkpoint-every", "128"]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    runs = tmp_path_factory.mktemp("runs")
    return train.main(["--config", FREE_GAME, "--timesteps", "512", *BASE, "--runs-dir", str(runs)])


def test_list_and_pick_models(run):
    models = list_models(run)
    assert models[0].final and models[0].steps == 512
    assert [m.steps for m in models if not m.final] == [512, 384, 256, 128]
    assert pick_model(run) == run / "final_model.zip"
    assert pick_model(run, "final") == run / "final_model.zip"
    assert pick_model(run, "300000") == run / "final_model.zip"  # nearest at or below
    assert pick_model(run, 300).name == "ppo_256_steps.zip"
    assert model_steps(run / "final_model.zip") == 512
    assert run_of(run / "checkpoints" / "ppo_128_steps.zip") == run.resolve()
    with pytest.raises(FileNotFoundError):
        pick_model(run, 10)


def test_play_checkpoint_and_list(run, capsys):
    play.main(["--run", str(run), "--list"])
    assert "checkpoint 128 steps" in capsys.readouterr().out
    play.main(["--run", str(run), "--checkpoint", "128", "--speed", "0", "--max-steps", "5"])
    # --model inside a run finds the run's config by itself
    play.main(["--model", str(run / "checkpoints" / "ppo_256_steps.zip"), "--speed", "0", "--max-steps", "5"])


def test_resume_latest_continues_in_place(run):
    before = load_episodes(run)
    out = train.main(["--resume", str(run), "--timesteps", "256", *BASE, "--runs-dir", str(run.parent.parent)])
    assert out == run
    assert model_steps(run / "final_model.zip") == 768
    assert (run / "checkpoints" / "ppo_640_steps.zip").exists()
    assert list((run / "monitor").glob("resume-*/0.monitor.csv"))
    assert list((run / "logs").glob("progress-resume-*.csv")) and (run / "logs" / "progress.csv").exists()
    assert len(load_episodes(run)) >= len(before)


def test_resume_old_checkpoint_branches(run):
    ckpt = run / "checkpoints" / "ppo_256_steps.zip"
    out = train.main(["--resume", str(ckpt), "--timesteps", "128", *BASE, "--runs-dir", str(run.parent.parent)])
    assert out != run and out.parent == run.parent
    assert json.loads((out / "args.json").read_text())["resumed_from"] == str(ckpt)
    assert model_steps(out / "final_model.zip") == 384
    assert (run / "checkpoints" / "ppo_384_steps.zip").exists()  # original untouched


def test_graph_summary(run):
    s = graphs.main(["--run", str(run), "--text"])
    assert s["episodes"] == len(load_episodes(run))


def _monitor(path, t_start, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["#" + json.dumps({"t_start": t_start, "env_id": "x"}), "r,l,t"]
    path.write_text("\n".join(lines + [f"{r},{l},{t}" for r, l, t in rows]) + "\n1.0,")  # half-written line


def test_load_episodes_across_sessions(tmp_path):
    mon = tmp_path / "monitor"
    _monitor(mon / "0.monitor.csv", 1000, [(1, 10, 1.0), (3, 10, 3.0)])
    _monitor(mon / "1.monitor.csv", 1000, [(2, 20, 2.0)])
    _monitor(mon / "resume-x" / "0.monitor.csv", 2000, [(5, 30, 1.0)])
    ep = load_episodes(tmp_path)
    assert list(ep.rewards) == [1, 2, 3, 5]
    assert list(ep.steps) == [10, 30, 40, 70]
    assert ep.sessions == [40]


def test_rolling_mean_and_ticks():
    np.testing.assert_allclose(rolling_mean(np.array([1, 2, 3, 4.0]), 2), [1, 1.5, 2.5, 3.5])
    assert graphs.nice_ticks(0, 100, 5) == [0, 20, 40, 60, 80, 100]
    assert graphs.fmt_num(1_500_000) == "1.5M"


def _has_display():
    try:
        import tkinter
        tkinter.Tk().destroy()
        return True
    except Exception:  # noqa: BLE001 - no tkinter or no display
        return False


@pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.name == "nt") or not _has_display(),
                    reason="needs tkinter and a display")
def test_graph_window_and_launcher(run):
    w = graphs.GraphWindow(run)
    w.win.update()
    assert len(w.reward.x) == len(load_episodes(run))
    w.close()

    from src import app
    assert app.checkpoint_choices(run)
