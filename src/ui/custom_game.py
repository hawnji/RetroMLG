"""Popup after Add ROMs... added a ROM that Stable-Retro doesn't know: what that means and what to do next.

Such a ROM becomes a custom game (src/tools/custom_games.py): it plays and trains, but starts from
power-on and has no rewards. If it looks like a known game that has a reward setup in configs/, the
popup offers to copy it, saying plainly that it only works if the RAM layout is the same.
"""
from __future__ import annotations

from src.ui.theme import color, heading_font


def pretty(game: str) -> str:
    """'SuperMarioBros-Nes-v0' -> 'Super Mario Bros (NES)'."""
    import re

    from src.tools.custom_games import CONSOLE_NAMES
    base = re.sub(r"-v\d+$", "", game)
    stem, _, platform = base.rpartition("-")
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Za-z])(?=[0-9])", " ", stem)
    return f"{words} ({CONSOLE_NAMES.get(platform, platform)})"


def similar_config(similar: str | None) -> str | None:
    """configs/ name (e.g. nes/SuperMarioBros-Nes) of the tuned setup for `similar`, if there is one."""
    if not similar:
        return None
    from src.app import config_game
    from src.config import CONFIG_DIR
    for p in sorted(CONFIG_DIR.glob("*/*.json")):
        if config_game(p) == similar:
            return p.relative_to(CONFIG_DIR).with_suffix("").as_posix()
    return None


def message(game: str, similar: str | None, has_setup: bool) -> tuple[str, str]:
    """(what happened, what to do next) in plain words."""
    what = (f"This ROM isn't the exact version Stable-Retro has a ready-made setup for, so RetroMLG added it as "
            f"your own custom game: {pretty(game)}.\n\nYou can play it and train on it right away. Two things "
            "are different: it starts from power-on (title screens and menus included), and it has no rewards "
            "yet, so training learns by curiosity until you set some up.")
    if similar:
        what += f"\n\nIt looks like a different version of {pretty(similar)}"
        what += (" (for example a multicart, another region or a revision). " if has_setup else ". ")
    if similar and has_setup:
        what += ("RetroMLG can copy that game's reward setup. That only works if this version keeps lives, score "
                 "and position in the same memory spots, which is often true for the same game on another "
                 "cartridge but not guaranteed. After copying, check it: Play yourself, press F1 and see if the "
                 "values change the way they should.")
    todo = ("1. Click 'Play it now', get to where each try should start (for example level 1 after the menus), "
            "press F5, then close the game.\n"
            "2. Pick that save under 'Start at'.\n"
            "3. Click 'Edit rewards...' (it can find values by playing), or just start training with curiosity.")
    return what, todo


class CustomGameDialog:
    def __init__(self, app, game: str, similar: str | None):
        import tkinter as tk
        from tkinter import ttk
        self.app, self.game, self.similar = app, game, similar
        self.setup = similar_config(similar)
        what, todo = message(game, similar, bool(self.setup))
        self.win = win = tk.Toplevel(app.root)
        win.title("RetroMLG - Added as a custom game")
        win.transient(app.root)
        body = ttk.Frame(win, padding=14)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Added as a custom game", font=heading_font(12)).pack(anchor="w")
        ttk.Label(body, text=what, wraplength=480, justify="left").pack(anchor="w", pady=(10, 6))
        box = tk.Frame(body, background=color("note_bg"), padx=10, pady=8)
        box.pack(fill="x", pady=(2, 8))
        tk.Label(box, text="What to do next", font=("TkDefaultFont", 9, "bold"),
                 background=color("note_bg"), foreground=color("fg")).pack(anchor="w")
        tk.Label(box, text=todo, wraplength=460, justify="left",
                 background=color("note_bg"), foreground=color("fg")).pack(anchor="w")
        self.status = ttk.Label(body, text="", foreground=color("ok"), wraplength=480, justify="left")
        self.status.pack(anchor="w")
        bar = ttk.Frame(body)
        bar.pack(fill="x", pady=(6, 0))
        play = ttk.Button(bar, text="Play it now", command=self.play, style="Accent.TButton")
        play.pack(side="left", ipadx=6)
        if self.setup:
            self.copy_btn = ttk.Button(bar, text=f"Copy rewards from {pretty(similar).split(' (')[0]}",
                                       command=self.copy)
            self.copy_btn.pack(side="left", padx=6)
        ttk.Button(bar, text="Close", command=win.destroy).pack(side="right")
        play.focus_set()
        win.bind("<Escape>", lambda _e: win.destroy())

    def play(self):
        self.win.destroy()
        self.app.manual()

    def copy(self):
        from src.config import CONFIG_DIR
        from src.tools.custom_games import copy_config
        out = copy_config(self.similar, self.game)
        if not out:
            self.status.configure(text="Couldn't find that game's setup any more.", foreground=color("err"))
            return
        name = out.relative_to(CONFIG_DIR).with_suffix("").as_posix()
        self.app.select_game(name)
        self.app.write(f"Copied the reward setup of {self.similar} to {name}.\n")
        self.copy_btn.configure(state="disabled", text="Rewards copied")
        self.status.configure(text=f"Done: '{name}' is now selected in the Game list, with the copied rewards. "
                                   "Make a start state first (Play it now, F5), then check the values with F1.")
