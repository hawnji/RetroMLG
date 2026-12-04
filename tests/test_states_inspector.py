"""Save-state starts and the RAM inspector, on the bundled Airstriker ROM."""
import json
import shutil

import numpy as np
import pygame
import pytest

from src.agents import play, train
from src.config import CONFIG_DIR, load_config
from src.env import states
from src.env.base_env import RetroMLGEnv
from src.manual import manual_play
from src.manual.inspector import RamInspector
from src.tools.ram_search import RamSearch, dumps_compact, export_vars, read_values
from tests.conftest import FREE_GAME

GAME = "Airstriker-Genesis-v0"


@pytest.fixture
def states_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(states, "STATES_DIR", tmp_path / "states")
    return tmp_path / "states"


def _played_state(cfg, steps=150):
    env = RetroMLGEnv(cfg)
    env.reset()
    for _ in range(steps):
        env.step(5)  # RIGHT + fire
    data, ram = env.save_state(), env.ram().copy()
    env.close()
    return data, ram


def test_save_and_start_from_state(free_cfg, states_dir):
    data, ram = _played_state(free_cfg)
    path = states.write_state(states.next_save_path(GAME), data)
    assert path.name == "save-01.state" and states.next_save_path(GAME).name == "save-02.state"
    assert states.list_states(GAME)[:2] == ["save-01", "Level1"]  # own first, then built-in

    fresh = RetroMLGEnv(free_cfg)
    fresh.reset()
    start_ram = fresh.ram().copy()
    fresh.close()

    env = RetroMLGEnv({**free_cfg, "state": "save-01"})
    env.reset()
    # One emulator frame runs after loading, so a few bytes (timers) differ; a fresh start differs a lot.
    near = int((env.ram() != ram).sum())
    far = int((start_ram != ram).sum())
    assert near * 3 < far, (near, far)
    env.close()


def test_state_list_and_errors(free_cfg, states_dir):
    assert states.as_list("a, b") == ["a", "b"] and states.as_list(None) == []
    assert states.find_state(GAME, "Level1").is_file()  # built-in
    with pytest.raises(FileNotFoundError, match="Available: Level1"):
        RetroMLGEnv({**free_cfg, "state": "nope"})
    bad = {**free_cfg, "state": 3}
    with pytest.raises(ValueError):
        from src.config import validate
        validate(bad)


def test_random_start_among_states(free_cfg, states_dir):
    data, _ = _played_state(free_cfg, 300)
    states.write_state(states_dir / GAME / "late.state", data)
    env = RetroMLGEnv({**free_cfg, "state": ["Level1", "late"]})
    picks = set()
    for seed in range(12):
        env.reset(seed=seed)
        picks.add(int(env.ram()[:0x400].sum()))
    env.close()
    assert len(picks) >= 2


def test_load_state_midgame(free_cfg):
    env = RetroMLGEnv(free_cfg, action_mode="buttons", frame_skip=1)
    env.reset()
    snap = env.save_state()
    for _ in range(400):
        env.step(np.ones(len(env.buttons), np.int8))
    env.load_state(snap)
    assert env.render().ndim == 3
    _, r, *_ = env.step(np.zeros(len(env.buttons), np.int8))
    assert r == 0  # reward baseline restarted at the loaded state
    env.close()


def test_train_and_play_from_state(free_cfg, states_dir, tmp_path):
    data, _ = _played_state(free_cfg)
    states.write_state(states_dir / GAME / "mid.state", data)
    run = train.main(["--config", FREE_GAME, "--timesteps", "128", "--n-envs", "2", "--n-steps", "64",
                      "--state", "mid,Level1", "--runs-dir", str(tmp_path / "runs")])
    saved = json.loads((run / "config.json").read_text())["state"]
    assert saved[0].endswith("mid.state") and saved[1] == "Level1"
    assert (run / "states" / "mid.state").exists()  # the run keeps its own copy
    (states_dir / GAME / "mid.state").unlink()  # still watchable without the original
    play.main(["--run", str(run), "--speed", "0", "--max-steps", "20"])
    # Resuming the run keeps using its own copy of the state.
    resumed = train.main(["--resume", str(run), "--timesteps", "64", "--n-envs", "1", "--n-steps", "64",
                          "--runs-dir", str(tmp_path / "runs")])
    assert resumed == run


# --- RAM search -----------------------------------------------------------------------

def test_ram_search_narrows_down():
    ram = np.zeros(64, np.uint8)
    ram[10], ram[20], ram[30] = 3, 3, 7
    s = RamSearch()
    assert s.start(ram) == 64
    ram[10] -= 1  # "lives" went down
    ram[30] += 2
    assert s.filter(ram, "down") == 1 and s.addrs.tolist() == [10]

    s.start(ram)
    ram[30] += 1
    assert s.filter(ram, "up1") == 1
    assert s.filter(ram, "same") == 1
    assert s.filter(ram, "eq", 10) == 1 and s.candidates(ram) == [(30, 10, 10)]


def test_two_byte_values_follow_console_byte_order():
    ram = np.array([0x12, 0x34, 0x00], np.uint8)
    assert read_values(ram, np.array([0]), "<u2")[0] == 0x3412
    assert read_values(ram, np.array([0]), ">u2")[0] == 0x1234


def test_export_vars_into_config(tmp_path):
    cfg_path = tmp_path / "genesis" / "Airstriker-Genesis.json"
    cfg_path.parent.mkdir()
    shutil.copyfile(CONFIG_DIR / "genesis" / "Airstriker-Genesis.json", cfg_path)
    export_vars(cfg_path, {"ship_x": {"address": "0x0100", "type": ">u2"}})
    cfg = load_config(cfg_path)
    assert cfg["ram"]["vars"]["ship_x"] == {"address": "0x0100", "type": ">u2"}
    assert "score" in cfg["ram"]["vars"] and cfg_path.with_suffix(".json.bak").exists()
    # Short entries stay on one line like the hand-written configs.
    assert '"ship_x": {"address": "0x0100", "type": ">u2"}' in cfg_path.read_text()


@pytest.mark.parametrize("name", ["genesis/Airstriker-Genesis", "nes/SuperMarioBros-Nes"])
def test_compact_json_round_trips(name):
    raw = json.loads((CONFIG_DIR / f"{name}.json").read_text())
    assert json.loads(dumps_compact(raw)) == raw


def _key(key, uni=""):
    return pygame.event.Event(pygame.KEYDOWN, key=key, unicode=uni, mod=0)


def test_inspector_keys_find_and_export(tmp_path):
    cfg_path = tmp_path / "Airstriker-Genesis.json"
    shutil.copyfile(CONFIG_DIR / "genesis" / "Airstriker-Genesis.json", cfg_path)
    cfg = load_config(cfg_path)
    ins = RamInspector(cfg)
    ram = np.zeros(256, np.uint8)
    assert ins.handle(_key(pygame.K_F2), ram) and ins.visible
    ins.handle(_key(pygame.K_F3), ram)
    ram[0x42] = 5
    ins.handle(_key(pygame.K_3), ram)  # increased
    ins.handle(_key(pygame.K_7), ram)  # equals...
    assert ins.typing
    ins.handle(_key(pygame.K_5, "5"), ram)
    ins.handle(_key(pygame.K_RETURN), ram)
    assert ins.search.addrs.tolist() == [0x42]
    ins.handle(_key(pygame.K_F7), ram)  # watch -> name prompt prefilled with ram_0042
    for _ in range(8):
        ins.handle(_key(pygame.K_BACKSPACE), ram)
    for ch in "bombs":
        ins.handle(_key(getattr(pygame, f"K_{ch}"), ch), ram)
    ins.handle(_key(pygame.K_RETURN), ram)
    assert ins.watch == [{"name": "bombs", "addr": 0x42, "type": "u1"}]
    assert any("bombs" in line and "= 5" in line for line, _ in ins.lines(ram))
    ins.handle(_key(pygame.K_F8), ram)
    assert load_config(cfg_path)["ram"]["vars"]["bombs"] == {"address": "0x0042", "type": "u1"}


def test_inspector_export_starts_config_for_unconfigured_game(tmp_path, monkeypatch):
    import src.config as config
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    cfg = load_config(f"retro:{GAME}")
    ins = RamInspector(cfg, visible=True)
    ins.watch = [{"name": "lives", "addr": 0x25A, "type": ">u2"}]
    ins.export()
    made = load_config(tmp_path / "genesis" / "Airstriker-Genesis.json")
    assert made["game"] == GAME and made["ram"]["vars"]["lives"]["address"] == "0x025A"
    assert made["done"]["use_backend"] is True


def test_manual_mode_with_inspector_and_state(states_dir):
    manual_play.main(["--config", FREE_GAME, "--speed", "0", "--frames", "60", "--inspect", "--state", "Level1"])


def test_launcher_state_choices(states_dir):
    from src.app import DEFAULT_STATE, config_game, state_choices
    assert config_game(FREE_GAME) == GAME and config_game("nope/missing") is None
    states.write_state(states_dir / GAME / "boss.state", b"x")
    assert state_choices(GAME) == [DEFAULT_STATE, "boss", "Level1"]
