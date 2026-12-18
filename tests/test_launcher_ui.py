"""Launcher pieces that don't need a window: option specs -> commands, presets, settings memory, the reward
editor's config helpers and ROM import. Plus one smoke test of every window when a display is available."""
import json
import os
import shutil
import zipfile

import pytest

from src.ui import options
from src.ui.options import BUILTIN_PRESETS, TABS, fmt_steps, parse_steps
from src.ui.store import Store
from src.tools import config_edit as ce

# CLI flags the launcher deliberately doesn't show (test/dev aids, or handled by other controls)
NOT_IN_FORM = {
    "train": {"--config", "--state", "--resume", "--checkpoint", "--stop-file", "--runs-dir", "--goal", "--platformer"},
    "watch": {"--run", "--checkpoint", "--state", "--config", "--model", "--list", "--max-steps"},
    "play": {"--config", "--state", "--frames", "--record-trace", "--pick-start", "--teach-goal", "--test-goal"},
}


def _parsers():
    from src.agents import play, train
    from src.manual import manual_play
    return {"train": train.build_parser(), "watch": play.build_parser(), "play": manual_play.build_parser()}


@pytest.mark.parametrize("tab", ["train", "watch", "play"])
def test_every_cli_option_is_in_the_launcher(tab):
    parser = _parsers()[tab]
    flags = {s for a in parser._actions for s in a.option_strings if s.startswith("--") and s != "--help"}
    shown = {o.flag for o in TABS[tab] if o.flag}
    assert flags - shown - NOT_IN_FORM[tab] == set(), "new CLI flag missing from src/ui/options.py"
    assert shown <= flags, "launcher option for a flag the command doesn't have"
    # the launcher's own defaults produce a command the real parser accepts
    parser.parse_args(_full_args(tab, options.defaults(tab))[1:])


def _full_args(tab, s):
    if tab == "train":
        return options.train_args(s, "genesis/Airstriker-Genesis")
    if tab == "watch":
        return options.watch_args(s, "runs/x/1")
    return options.play_args(s, "genesis/Airstriker-Genesis")


def test_only_changed_flags_are_passed():
    s = options.defaults("train")
    s.update(n_envs=8, curiosity="game", watch=False, timesteps="250k", frame_skip=0, device="cpu")
    args = options.train_args(s, "nes/Mario", state=["save-01"], stop_file="stop")
    assert args == ["train", "--config", "nes/Mario", "--timesteps", "250000", "--device", "cpu",
                    "--state", "save-01", "--stop-file", "stop"]
    resumed = options.train_args(s, "nes/Mario", resume="runs/M/1", checkpoint="300000")
    assert resumed[:5] == ["train", "--resume", "runs/M/1", "--checkpoint", "300000"] and "--config" not in resumed
    assert "--moves" not in options.watch_args(options.defaults("watch"), "r")  # sampling is the default
    assert "--moves best" in " ".join(options.watch_args({**options.defaults("watch"), "moves": "best"}, "r"))


def test_bad_values_give_readable_errors():
    with pytest.raises(ValueError, match="AI players"):
        options.train_args({**options.defaults("train"), "n_envs": 40}, "g")
    with pytest.raises(ValueError, match="Training length"):
        options.train_args({**options.defaults("train"), "timesteps": "lots"}, "g")
    with pytest.raises(ValueError, match="Pick a game"):
        options.train_args(options.defaults("train"), "")
    with pytest.raises(ValueError, match="No trained runs"):
        options.watch_args(options.defaults("watch"), "")


def test_steps_parsing():
    assert parse_steps("1,000,000") == parse_steps("1M") == parse_steps("1m") == 1_000_000
    assert parse_steps("250k") == 250_000 and parse_steps("2.5M") == 2_500_000 and parse_steps(5000) == 5000
    assert [fmt_steps(n) for n in (1_000_000, 250_000, 2_500_000, 1234)] == ["1M", "250k", "2.5M", "1234"]


def test_presets_are_valid():
    for tab, presets in BUILTIN_PRESETS.items():
        keys = {o.key for o in TABS[tab]}
        for name, p in presets.items():
            assert set(p) <= keys, (tab, name)
            merged = options.apply_preset(tab, options.defaults(tab), p)
            assert all(merged[k] == options.coerce(next(o for o in TABS[tab] if o.key == k), v)
                       for k, v in p.items()), (tab, name)


def test_command_line_is_copyable():
    line = options.command_line(["train", "--config", "nes/Super Mario"])
    assert "src.app train --config" in line and ("'nes/Super Mario'" in line or '"nes/Super Mario"' in line)


def test_store_remembers_and_survives_damage(tmp_path):
    path = tmp_path / "s.json"
    s = Store(path)
    s.remember_game("nes/Mario", train={"n_envs": 3}, state="save-01")
    s.save_preset("train", "Mine", {"n_envs": 2})
    s.set("last_game", "nes/Mario")
    s.save()
    s2 = Store(path)
    assert s2.game("nes/Mario")["train"] == {"n_envs": 3} and s2.presets("train") == {"Mine": {"n_envs": 2}}
    assert s2.get("last_game") == "nes/Mario" and s2.game("other") == {}
    assert s2.delete_preset("train", "Mine") and not s2.delete_preset("train", "Mine")
    path.write_text("{not json")
    assert Store(path).game("nes/Mario") == {}


# ---- reward editor helpers ---------------------------------------------------------------------------------
def test_describe_rules():
    assert ce.describe_rule({"var": "lives", "op": "decrease", "reward": -25}) == "When lives goes down: -25 points"
    assert ce.describe_rule({"var": "x", "op": "delta", "scale": 0.1, "clip": [-1, 3]}) == \
        "x changes: +0.1 points per unit (limited to -1 .. 3 per step)"
    assert ce.describe_rule({"var": "s", "op": "in", "values": [6, 11], "reward": 1}) == \
        "When s is one of 6, 11: +1 point"
    assert ce.describe_condition({"var": "hp", "op": "le", "value": 0}) == "hp is at most 0"


def test_formula_round_trip():
    assert ce.parse_formula("x_page * 256 + x_screen") == {"x_page": 256, "x_screen": 1}
    assert ce.parse_formula("a - b*2") == {"a": 1, "b": -2}
    assert ce.parse_formula(ce.format_formula({"x_page": 256, "x_screen": 1})) == {"x_page": 256, "x_screen": 1}
    with pytest.raises(ValueError):
        ce.parse_formula("x_page ** 2")


def test_config_create_edit_save(tmp_path, monkeypatch):
    monkeypatch.setattr("src.config.CONFIG_DIR", tmp_path)
    name, path = ce.ensure_config("retro:Airstriker-Genesis-v0")
    assert name == "genesis/Airstriker-Genesis" and path.exists()
    assert ce.ensure_config("retro:Airstriker-Genesis-v0")[1] == path  # reused, not overwritten
    raw = ce.load_raw(path)
    raw["ram"]["vars"]["lives"] = {"address": "0xFF12", "type": "u1"}
    raw["ram"]["vars"]["xp"] = {"address": "0xFF00", "type": ">u2"}
    raw["ram"]["derived"]["x"] = {"xp": 1}
    raw["reward"]["rules"].append({"var": "lives", "op": "decrease", "reward": -10})
    raw["done"]["any"].append({"var": "lives", "op": "eq", "value": 0})
    ce.save_raw(path, raw)
    assert ce.users_of(raw, "lives") and ce.users_of(raw, "xp") == ["combined value x"]
    ce.rename_var(raw, "lives", "hp")
    assert raw["reward"]["rules"][0]["var"] == "hp" and "hp" in raw["ram"]["vars"]
    raw["reward"]["rules"].append({"var": "nope", "op": "increase"})
    with pytest.raises(ce.ConfigError):
        ce.save_raw(path, raw)
    assert json.loads(path.read_text())["ram"]["vars"]["lives"]  # failed save left the file alone
    from src.config import load_config
    cfg = load_config(path)
    assert cfg["reward"]["rules"][0]["reward"] == -10 and cfg["done"]["use_backend"] is True


# ---- ROM import ----------------------------------------------------------------------------------------
def test_import_single_files_and_zips(tmp_path, capsys):
    from src.env.retro_backend import _retro
    from src.tools import import_roms
    rom = _retro().data.get_romfile_path("Airstriker-Genesis-v0")
    shutil.copy(rom, tmp_path / "air.md")
    (tmp_path / "junk.nes").write_bytes(b"\0" * 64)
    with zipfile.ZipFile(tmp_path / "air.zip", "w") as z:
        z.write(tmp_path / "air.md", "inner/air.md")
    res = import_roms.import_paths([tmp_path / "air.md", tmp_path / "junk.nes", tmp_path / "air.zip"])
    assert [g for _f, g in res["imported"]] == ["Airstriker-Genesis-v0"] * 2
    assert [f for f, _why in res["unknown"]] == ["junk.nes"] and "iNES header" in res["unknown"][0][1]
    import_roms.main([str(tmp_path / "air.md")])
    assert "IMPORTED_GAME Airstriker-Genesis-v0" in capsys.readouterr().out


def test_config_name_for():
    from src.app import config_name_for
    names = ["genesis/Airstriker-Genesis", "retro:Other-Nes-v0"]
    assert config_name_for("Airstriker-Genesis-v0", names) == "genesis/Airstriker-Genesis"
    assert config_name_for("Other-Nes-v0", names) == "retro:Other-Nes-v0"
    assert config_name_for("Missing-v0", names) is None


def _has_display():
    try:
        import tkinter
        tkinter.Tk().destroy()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.name == "nt") or not _has_display(),
                    reason="needs tkinter and a display")
def test_every_window_opens(capsys):
    from src.ui import selftest
    selftest.main([])
    out = capsys.readouterr().out
    assert "launcher ok" in out and "wizard ok" in out and "reward editor ok" in out


@pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.name == "nt") or not _has_display(),
                    reason="needs tkinter and a display")
def test_launcher_remembers_per_game_and_presets(tmp_path):
    from src.app import Launcher
    from src.ui.reward_editor import RuleDialog, VarDialog
    app = Launcher(store=Store(tmp_path / "s.json"))
    try:
        app.select_game("genesis/Airstriker-Genesis")
        app.forms["train"].set({"n_envs": 3, "timesteps": 50_000})
        app.select_game("nes/SuperMarioBros-Nes")
        app.forms["train"].set({"n_envs": 6})
        app.select_game("genesis/Airstriker-Genesis")
        assert app.forms["train"].values()["n_envs"] == 3 and app.forms["train"].values()["timesteps"] == 50_000
        app.apply_preset("train", "Overnight training")
        assert app.forms["train"].values()["timesteps"] == 10_000_000
        assert "--watch" not in app.build_args("train")
        app.remember()
        assert Store(tmp_path / "s.json").get("last_game") == "genesis/Airstriker-Genesis"

        got = []
        d = RuleDialog(app.root, got.append, ["lives", "x"], {"var": "x", "op": "delta", "scale": 0.1})
        d.lo.set("-1")
        d.ok()
        d = RuleDialog(app.root, got.append, ["lives"], {"var": "lives", "op": "in", "values": [1]}, done=True)
        d.value.set("6, 11")
        d.ok()
        d = VarDialog(app.root, got.append, "lives", {"address": "75a", "type": "i1"})
        d.ok()
        assert got == [{"var": "x", "op": "delta", "scale": 0.1, "clip": [-1.0, None]},
                       {"var": "lives", "op": "in", "values": [6, 11]},
                       ("lives", {"address": "0x075A", "type": "i1"})]
        d = VarDialog(app.root, got.append, "", None, taken=["lives"])
        d.name.set("lives")
        d.ok()
        assert "already" in d.err.cget("text")
        d.win.destroy()
    finally:
        app.root.destroy()


def test_errors_are_explained_in_plain_words():
    from src.ui.errors import explain
    tb = ("pygame 2.6 (SDL 2.28)\nUsing cuda device\nTraceback (most recent call last):\n  File \"x.py\", line 1\n"
          "src.env.retro_backend.RomMissingError: No ROM for 'SuperMarioBros-Nes'. In the launcher click ...\n")
    p = explain(tb, "train nes/SuperMarioBros-Nes")
    assert p.title == "Game ROM missing" and "SuperMarioBros-Nes" in p.message and p.action == "add_roms"
    assert "Add ROMs" in p.fix and "RomMissingError" in p.details
    assert explain("FileNotFoundError: no final_model.zip in runs/x").title.startswith("This run has no saved")
    assert explain("RuntimeError: CUDA error: out of memory").title == "Graphics card problem"
    assert explain("numpy.core._exceptions._ArrayMemoryError: Unable to allocate 3 GiB").title == "Ran out of memory"
    assert explain("PermissionError: [WinError 5] Access is denied").title == "Windows blocked a file"
    # normal output before an unknown error must not be mistaken for the problem
    p = explain("Using cuda device\npygame 2.6 (SDL 2.28)\nValueError: weird thing", "watch")
    assert p.title == "Something went wrong" and "ValueError: weird thing" in p.message and "watch" in p.message
    # no command-line instructions in the fix tips: everything is in button terms
    from src.ui.errors import RULES
    assert not [r for r in RULES if "python -m" in r[3] or "--" in r[3]]


def test_help_lists_the_main_hotkeys_and_version():
    from src.ui.help import HOTKEYS
    from src.version import VERSION, version_string
    keys = {k for _, rows in HOTKEYS for k, _ in rows}
    for k in ("F1", "F2", "F3", "F5", "F7", "F8", "F9", "V", "H", "SPACE", "ESC", "R"):
        assert k in keys, k
    assert version_string().startswith(VERSION)


@pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.name == "nt") or not _has_display(),
                    reason="needs tkinter and a display")
def test_welcome_failure_popup_and_help(tmp_path):
    import subprocess
    from src.app import Launcher
    from src.ui.welcome import WelcomeWindow
    app = Launcher(store=Store(tmp_path / "s.json"))
    try:
        w = app.maybe_welcome()
        assert isinstance(w, WelcomeWindow)
        w.demo()  # Airstriker + Quick test preset on the Train tab
        assert "Airstriker" in app.game.get() and app.preset_vars["train"][0].get().startswith("Quick test")
        assert app.maybe_welcome() is None  # only the first time
        assert Store(tmp_path / "s.json").get("welcome_seen") is True
        # a task that crashes -> one friendly popup (not a pile), a task you stopped -> none
        import sys
        crash = [sys.executable, "-c", "raise MemoryError()"]
        for _ in range(2):
            p = subprocess.Popen(crash, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            app._pump("train test", p)
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdout=subprocess.PIPE, text=True)
        app.stopping.add(p.pid)
        p.terminate()
        app._pump("watch test", p)
        while not app.ui_queue.empty():
            fn, *args = app.ui_queue.get()
            fn(*args)
        assert list(app.popups) == ["Ran out of memory"]
        hw = app.open_help(1)
        assert app.open_help() is hw and app.root.title().startswith("RetroMLG ")
    finally:
        app.root.destroy()
