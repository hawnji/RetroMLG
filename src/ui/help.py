"""Help window (Help button or F1): getting started, every hotkey, and About (version, folders).

HOTKEYS is the one list of keys shown to users; keep it in step with src/manual/viewer.py,
src/manual/manual_play.py, src/agents/play.py and src/manual/inspector.py (a test checks the main ones).
"""
from __future__ import annotations
from src.ui.theme import color, heading_font

# (section, [(key, what it does), ...])
HOTKEYS: list[tuple[str, list[tuple[str, str]]]] = [
    ("Launcher window", [
        ("F1", "Open this help"),
        ("Drag and drop", "Drop ROM files onto the window to add games (same as Add ROMs...)"),
    ]),
    ("Training and Watch windows", [
        ("SPACE", "Pause / continue"),
        ("H", "Hide the screens so training runs at full speed (press again to show them)"),
        ("V", "Switch view: grid (all the same size), spotlight (best one big), solo (only the best)"),
        ("I", "Show / hide the controller: the buttons the AI is pressing on the big screen"),
        ("+  /  -", "Faster / slower (Watch agent only)"),
        ("0", "As fast as possible (Watch agent only)"),
        ("F11  /  Alt+Enter", "Fullscreen on / off (fills the screen the window is on)"),
        ("ESC", "Leave fullscreen; otherwise close the window (training keeps going in the background)"),
    ]),
    ("Play yourself: controls", [
        ("Arrow keys", "D-pad"),
        ("Z  /  X  /  C", "B  /  A  /  C buttons"),
        ("A  S  D  Q  W", "Extra buttons on SNES and Genesis: A = Y, S = X, D = Z, Q = L, W = R"),
        ("Enter", "START"),
        ("Right Shift", "SELECT (Genesis: MODE)"),
    ]),
    ("Play yourself: tools", [
        ("F5", "Save a state here. Pick it later under 'Start at' so training starts from this spot"),
        ("F9", "Load the last save (or go back to the start)"),
        ("R", "Restart the game"),
        ("SPACE", "Pause / continue"),
        ("+  /  -  /  0", "Faster / slower / as fast as possible"),
        ("F1", "Show or hide the live RAM values (lives, score, ...) of the game's settings"),
        ("F2", "Open or close the RAM inspector (find where the game keeps lives, score, position)"),
        ("I", "Show / hide the controller with the buttons you are pressing"),
        ("F11  /  Alt+Enter", "Fullscreen on / off"),
        ("ESC", "Leave fullscreen; otherwise quit"),
    ]),
    ("RAM inspector (after F2)", [
        ("F3", "Start a new search (every memory address is a candidate)"),
        ("F4", "Change the value size (1 byte, 2 bytes, ...) and start over"),
        ("1  2  3  4", "Keep addresses that stayed the same / changed / went up / went down"),
        ("5  6", "Keep addresses that went up by exactly 1 / down by exactly 1"),
        ("7", "Keep addresses that equal a number you type (for example your lives)"),
        ("Page Up / Page Down", "Move the selection"),
        ("Tab", "Switch between the candidates list and your named values"),
        ("F7", "Give the selected address a name (for example lives)"),
        ("Delete", "Remove the selected named value"),
        ("F8", "Save your named values into the game's settings, ready for Edit rewards"),
    ]),
]

GETTING_STARTED = """\
RetroMLG teaches an AI to play retro games, and lets you play them yourself.

1. Add a game
   Click 'Add ROMs...' (or drag ROM files onto the window), or use the 'New game wizard...' for a guided setup.
   Any ROM of a supported console works. Versions RetroMLG doesn't have a setup for become custom games:
   they start at power-on, so save a start state with F5 and pick it under 'Start at'.
   Airstriker is included for free, so you can try everything straight away.

2. Pick the game in the Game list at the top.

3. Train tab
   Pick a Preset (Quick test is a good first try) and click 'Start training'.
   A window shows the AI playing; a graph window shows how its score improves.
   'Stop all' stops training safely: the AI is saved first.
   'Continue from' lets you keep training an earlier run.

4. Watch agent tab
   Pick a Trained run and click 'Watch' to see how well it plays. 'Graphs' shows its progress.

5. Play yourself tab
   Play the game with your keyboard. Press F5 to save a state, then pick it under 'Start at'
   so the AI starts training from that spot (for example a later level).

6. Edit rewards...
   Decide what the AI gets points for (moving right, score going up) and what ends a try (losing a life).
   Games without rewards still train: the AI is rewarded for curiosity (seeing new screens).
   Not sure what to reward? 'Find rewards for me...' in there spots the score, how far you got and your
   lives in the game's memory while you play a minute, then you tick what to use (or click 'Pick for me').
   Or tick 'Find rewards by itself' on the Train tab and it guesses before training starts.

Where things are saved
   Training runs, checkpoints and best-run videos: the runs folder ('Open runs folder' button).
   Your save states: 'Open save states folder' on the Play yourself tab.
   Custom games: the custom_games folder next to RetroMLG (delete a game's folder to remove it).

Hover over any button or setting, or its (?) icon, for an explanation.
"""


class HelpWindow:
    """Tabs: Getting started, Hotkeys, About. Only one is open at a time (opening again raises it)."""

    def __init__(self, master, on_welcome=None, on_open_runs=None, tab: int = 0):
        import tkinter as tk
        from tkinter import ttk

        from src.config import REPO_ROOT
        from src.version import build_info, version_string
        self.win = win = tk.Toplevel(master)
        win.title("RetroMLG help")
        win.transient(master)
        win.geometry("720x560")
        win.minsize(560, 420)
        nb = self.nb = ttk.Notebook(win)
        nb.pack(fill="both", expand=True, padx=8, pady=8)

        # Getting started
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="  Getting started  ")
        t = tk.Text(f, wrap="word", font=("TkDefaultFont", 10), relief="flat", padx=6, pady=4,
                    background=win.cget("background"))
        t.insert("1.0", GETTING_STARTED)
        t.configure(state="disabled")
        sb = ttk.Scrollbar(f, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(fill="both", expand=True)

        # Hotkeys
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="  Hotkeys  ")
        keys = self.keys = tk.Text(f, wrap="word", font=("TkDefaultFont", 10), relief="flat", padx=6, pady=4,
                                   background=win.cget("background"), tabs=("190",), spacing1=2)
        keys.tag_configure("section", font=("TkDefaultFont", 11, "bold"), spacing1=10, spacing3=2)
        keys.tag_configure("row", lmargin1=12, lmargin2=190)  # wrapped lines stay under 'What it does'
        keys.tag_configure("key", font=("TkFixedFont", 10, "bold"))
        for section, rows in HOTKEYS:
            keys.insert("end", section + "\n", "section")
            for key, what in rows:
                keys.insert("end", key, ("row", "key"))
                keys.insert("end", "\t" + what + "\n", "row")
        keys.configure(state="disabled")
        sb = ttk.Scrollbar(f, command=keys.yview)
        keys.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        keys.pack(fill="both", expand=True)

        # About
        f = ttk.Frame(nb, padding=16)
        nb.add(f, text="  About  ")
        ttk.Label(f, text="RetroMLG", font=heading_font(16)).pack(anchor="w")
        self.version_label = ttk.Label(f, text=f"Version {version_string()}", font=("TkDefaultFont", 11))
        self.version_label.pack(anchor="w", pady=(2, 8))
        b = build_info()
        info = []
        if b.get("date"):
            info.append(f"Built on {b['date']}")
        if b.get("commit"):
            info.append(f"From code version {b['commit'][:7]}")
        info.append(f"Folder: {REPO_ROOT}")
        ttk.Label(f, text="\n".join(info), justify="left", foreground=color("muted")).pack(anchor="w")
        ttk.Label(f, wraplength=600, justify="left", text=(
            "\nWhen you report a problem, mention the version above so it's clear which build you have.\n\n"
            "RetroMLG uses Stable-Retro (game emulation), Stable-Baselines3 (the AI) and pygame (game windows). "
            "Only use ROMs of games you own.")).pack(anchor="w")
        row = ttk.Frame(f)
        row.pack(anchor="w", pady=12)
        if on_open_runs:
            ttk.Button(row, text="Open runs folder", command=on_open_runs).pack(side="left")
        if on_welcome:
            ttk.Button(row, text="Show the welcome screen again",
                       command=lambda: (win.destroy(), on_welcome())).pack(side="left", padx=6)

        bar = ttk.Frame(win)
        bar.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(bar, text="Close", command=win.destroy).pack(side="right")
        win.bind("<Escape>", lambda _e: win.destroy())
        nb.select(tab)
