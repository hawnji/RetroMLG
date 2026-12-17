"""Simple launcher shortcuts, monitoring and session stop behavior."""
from types import SimpleNamespace

import pytest

from src import hardware
from src.agents import train
from src.ui.options import train_args


def test_system_usage_and_unavailable_metrics():
    gpu = hardware.nvidia("NVIDIA GPU, 41, 2048, 8192, 55.1")
    sample = hardware.Sample(10, 8, 16, gpu)
    assert [m[2] for m in sample.meters()] == [10, 50, 41, 25]
    assert "VRAM 25%" in sample.compact()
    unknown = hardware.nvidia("Test, [N/A], N/A, N/A, N/A")
    assert "GPU N/A" in hardware.Sample(10, 8, 16, unknown).compact()


def test_player_budget():
    assert hardware.players("Light", 32, 64) == 1
    assert hardware.players("Balanced", 8, 32) == 4
    assert hardware.players("Maximum", 32, 64) == 16
    assert hardware.players("Maximum", 16, 3) == 1


def test_presets_and_timer(monkeypatch):
    pytest.importorskip("tkinter")
    from src.ui.home import quick_settings
    settings = quick_settings("Light", "10 minutes", False)
    opts = train.parse_args(train_args(settings, "demo")[1:])
    assert opts.n_envs == 1 and opts.minutes == 10 and not opts.watch
    assert quick_settings("Balanced", "Until stopped", True)["minutes"] == 0
    control = train.SessionControl(None, 10)
    control.model = SimpleNamespace(num_timesteps=200)
    monkeypatch.setattr(train.time, "monotonic", lambda: 1)
    control._on_training_start()
    control.locals = {"infos": [{"episode": {"r": 3}}]}
    assert control._on_step()
    assert control.attempts == 1 and control.best == 3
    monkeypatch.setattr(train.time, "monotonic", lambda: 601)
    assert control.finished() and not control._on_step()


def test_stop_while_paused(tmp_path):
    stop = tmp_path / "stop"
    control = train.SessionControl(stop, 0)
    assert not control.finished()
    stop.touch()
    assert control.finished()
