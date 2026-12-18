"""Smart Scan, ranking, input replay and camera alignment."""
import json

import numpy as np
import pytest

from src.env.ghosts import History, position
from src.rewards.auto_find import apply_suggestions, auto_pick
from src.rewards.scan import axis_candidates, scan
from src.tools.ghost_view import overlay


def test_axis_rejects_clocks_and_buttons_and_tracks_negative_direction():
    def pad(sign):
        a = np.arange(26)
        return np.stack([a, sign * ((a > 0) & (a <= 18)) + 1, 100 + np.minimum(a, 18)*sign], axis=1).astype("u1")
    y, = axis_candidates(pad(0), pad(-1), pad(1), "y", "UP")
    assert y.vars["player_y"]["address"] == "0x2"
    assert y.derived == {"toward_up": {"player_y": -1}}
    assert not auto_pick([y])
    raw = {}
    apply_suggestions(raw, [y])
    assert raw["tracking"] == {"y": "player_y"}
    assert raw["reward"]["rules"][0]["var"] == "toward_up"


def test_track_only_scan_real_game(free_cfg):
    result = scan(free_cfg, [], "AUTO", False, 0)
    assert result[0].vars["player_x"]["address"] == "0x268"
    raw = {}
    apply_suggestions(raw, result[:1])
    assert raw["tracking"]["x"] == "player_x"
    assert not raw["reward"]["rules"]


def test_true_top_ten_resume_and_frozen_steps(free_cfg, tmp_path):
    history = History(tmp_path, free_cfg, 2)
    info = {"vars": {"player_x": 190}, "ended": True}
    for i in range(6):
        history.step([1, 2], [info, info], [30-i, i], [True, True])
    history.step([1, 2], [{"frozen": True}, info], [0, 29.5], [False, True])
    history.flush()
    restored = History(tmp_path, free_cfg, 1).boards[0]
    assert restored.count == 13
    assert [r["score"] for r in restored.top] == [30, 29.5, 29, 28, 27, 26, 25, 5, 4, 3]
    assert sum(restored.ends.values()) == 13
    assert restored.top[1]["actions"] == [2]
    changed = History(tmp_path, dict(free_cfg, goal={"kind": "survive", "target": 1}), 1)
    assert not changed.boards[0].top


def test_camera_and_overlay():
    p = position(dict(x="world", camera_x="scroll", offset_y=15), {"world": 132, "scroll": 110})
    assert p == (132, 15, 110, 0)
    frame = np.zeros((40, 40, 3), np.uint8)
    top = [{"path": [p]}]
    out = overlay(frame, top, 0, (110, 0), live=True)
    assert out[15, 22].any() and not frame.any()
    assert not overlay(frame, top, 0, (110, 0), hidden={0}).any()


def test_training_replays_ten_real_attempts(tmp_path, monkeypatch):
    from src.agents import train
    from src.tools import ghost_view
    from tests.conftest import FREE_GAME
    from src.manual.viewer import GridViewer
    import pygame as pg
    original = GridViewer.poll
    def toggle(viewer):
        events = original(viewer)
        if not getattr(viewer, "_toggled", False):
            viewer._toggled = True
            events.append(pg.event.Event(pg.KEYDOWN, key=pg.K_g))
        return events
    monkeypatch.setattr(GridViewer, "poll", toggle)
    run = train.main(["--config", FREE_GAME, "--runs-dir", str(tmp_path), "--n-envs", "1",
                      "--watch", "--record", "off", "--device", "cpu", "--n-steps", "32",
                      "--timesteps", "128", "--goal", json.dumps(dict(kind="survive", target=.5))])
    file, = (run / "ghosts").glob("*.json")
    data = json.loads(file.read_text())
    assert data["count"] == 16 and len(data["top"]) == 10
    assert all(row["success"] and len(row["path"]) == 8 for row in data["top"])
    real = ghost_view.load_sprites
    def check(*args):
        sprites = real(*args)
        assert len(sprites) == 80
        return sprites
    monkeypatch.setattr(ghost_view, "load_sprites", check)
    ghost_view.replay(file, limit=5)
