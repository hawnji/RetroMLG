"""`RetroMLG.exe ui-test`: open the launcher, the reward editor and every wizard page, then close them.
Checks the packaged exe has everything the windows need (Tk, drag and drop). Needs a display."""
from __future__ import annotations

import sys


def main(argv=None):
    from src.app import Launcher, _values
    from src.ui.store import Store
    import tempfile
    from pathlib import Path

    # don't touch the real launcher_settings.json
    app = Launcher(store=Store(Path(tempfile.mkdtemp()) / "settings.json"))
    app.root.update()
    print(f"launcher ok, drag and drop: {'yes' if app.dnd else 'no'}, games: {len(_values(app.game_box))}")
    assert app.home.frame.winfo_ismapped()
    if app.home.keys:
        goals = app.home.goals()
        app.root.update()
        goals.destroy()
        start = app.home.begin()
        app.root.update()
        assert start.confirm.instate(["disabled"])
        start.win.destroy()
        app.system.performance.show()
        app.root.update()
        app.system.performance.win.destroy()
        print("start selection and performance ok")
    app.toggle_mode()
    app.root.update()
    assert app.tabs.winfo_ismapped()
    app.toggle_mode()
    app.root.update()
    print("simple library and advanced controls ok")
    for tab in ("train", "watch", "play"):
        try:
            print(tab, "->", " ".join(map(str, app.build_args(tab))))
        except ValueError as e:
            print(tab, "->", e)
    wiz = app.open_wizard()
    for i in range(4):
        wiz.go(i)
        if i == 1 and wiz.state_box["values"]:
            wiz.state_box.current(0)
        app.root.update()
    wiz.win.destroy()
    print("wizard ok")
    # editor on a game that has a config file (never creates one)
    name = next((c for c in _values(app.game_box) if not c.startswith("retro:")), None)
    if name:
        app.game.set(name)
        ed = app.open_reward_editor()
        app.root.update()
        print(f"reward editor ok: {len(ed.raw['ram']['vars'])} values, {len(ed.raw['reward']['rules'])} rewards")
        ed.win.destroy()
        from src.rewards.auto_find import Suggestion
        rf = app.open_reward_finder(name)
        rf.meta = {"source": "random play", "frames": 10800, "byteswap16": False}
        rf.show([Suggestion("score", "score", {"score": {"address": "0x07DD", "type": "d6"}}, {},
                            {"var": "score", "op": "record", "scale": 0.1, "clip": [0, 5]}, None, 0.9,
                            "Only ever went up: looks like the score.", "0x07DD (d6)", [0, 10, 10, 30], 0, 0, 30)])
        app.root.update()
        print(f"reward finder ok: {len(rf.ticks)} suggestion")
        rf.win.destroy()
    # welcome, help (every tab) and an error popup
    wel = app.show_welcome()
    app.root.update()
    wel.close()
    hw = app.open_help()
    for i in range(3):
        hw.nb.select(i)
        app.root.update()
    print(f"help ok: version {app.version}")
    hw.win.destroy()
    from src.ui.custom_game import CustomGameDialog
    cd = CustomGameDialog(app, "SuperMarioBrosDuckHunt-Nes-v0", "SuperMarioBros-Nes-v0")
    app.root.update()
    print("custom game popup ok")
    cd.win.destroy()
    dlg = app.show_problem("Traceback (most recent call last):\nRomMissingError: No ROM for 'Test-Nes'. x")
    dlg.toggle_details()
    app.root.update()
    print(f"error popup ok: {dlg.problem.title}")
    dlg.win.destroy()
    app.root.destroy()
    if argv and "--strict-dnd" in argv and not app.dnd:
        sys.exit("drag and drop missing")


if __name__ == "__main__":
    main(sys.argv[1:])
