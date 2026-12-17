"""Exercise capture, start selection, backup safety and Tk timer cleanup."""
import json
import zipfile

import pytest

from src.env import states
from tests.conftest import FREE_GAME

GAME = "Airstriker-Genesis-v0"


def test_pick_start_and_replay(tmp_path, monkeypatch, capsys):
    import pygame
    from src.manual import manual_play
    from src.env.base_env import RetroMLGEnv
    from src.config import load_config
    from src.manual.viewer import GridViewer
    monkeypatch.setattr(states, "STATES_DIR", tmp_path)
    calls = 0

    def poll(viewer):
        nonlocal calls
        calls += 1
        if calls == 25:
            return [pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F5, unicode="")]
        return []

    monkeypatch.setattr(GridViewer, "poll", poll)
    manual_play.main(["--config", FREE_GAME, "--pick-start", "--frames", "30", "--speed", "0"])
    assert "START_POINT save-01" in capsys.readouterr().out
    data = states.read_state(states.find_state(GAME, "save-01"))
    assert data and states.save_new(GAME, data).name == "save-02.state"
    env = RetroMLGEnv({**load_config(FREE_GAME), "state": "save-01"})
    try:
        env.reset()
        assert env.backend.start_states == [data]
    finally:
        env.close()


def test_start_must_be_explicit(tmp_path, monkeypatch):
    pytest.importorskip("tkinter")
    from src.ui.start_point import check_start
    monkeypatch.setattr(states, "STATES_DIR", tmp_path)
    with pytest.raises(ValueError):
        check_start(GAME, [])
    states.write_state(tmp_path / GAME / "bad.state", b"")
    with pytest.raises(ValueError):
        check_start(GAME, ["bad"])
    check_start(GAME, ["Level1"])


def test_run_backup(tmp_path):
    pytest.importorskip("tkinter")
    from src.ui.saves import backup
    run = tmp_path / "runs" / "game" / "run"
    (run / "states").mkdir(parents=True)
    (run / "states" / "one.state").write_bytes(b"start")
    model = run / "final_model.zip"
    with zipfile.ZipFile(model, "w") as z:
        z.writestr("config.json", json.dumps({"game": GAME, "console": "genesis", "frame_skip": 4,
                                             "obs": {"frame_stack": 4}, "reward": {"rules": []},
                                             "ram": {"vars": {}, "derived": {}}, "done": {"any": []},
                                             "state": str(run / "states" / "one.state")}))
    destination = tmp_path / "save.zip"
    backup(run, destination)
    with zipfile.ZipFile(destination) as z:
        assert z.read("game/run/states/one.state") == b"start"
        z.extractall(tmp_path / "restored")
    from src.runs import model_config
    restored = tmp_path / "restored" / "game" / "run"
    assert model_config(restored / model.name, restored)["state"] == str(restored / "states" / "one.state")
    with pytest.raises(FileExistsError):
        backup(run, destination)
    with pytest.raises(ValueError):
        backup(run, run / "nested.zip")


def test_graph_window_closes_with_pending_timer(tmp_path):
    tk = pytest.importorskip("tkinter")
    from src.tools.graphs import GraphWindow
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("needs a display")
    try:
        for i in range(12):
            graph = GraphWindow(tmp_path, master=root)
            if i % 3:
                root.update()
            assert graph._timer
            if i % 2:
                graph.win.destroy()
            graph.close()
            assert graph._timer is None and not graph.alive
        root.update()
    finally:
        root.destroy()
