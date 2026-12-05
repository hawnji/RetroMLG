"""Friendly error popups: turn a crash (traceback or error text) into what went wrong + how to fix it.

`explain(text)` matches known problems (missing ROM, damaged settings file, out of memory, ...) and
returns a Problem with a plain-language message, a fix tip in button terms, and optionally an action
button (for example "Add ROMs..."). Anything unknown still gets a readable popup, with the technical
details one click away instead of in your face.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from src.ui.theme import color, heading_font, mono_font


@dataclass
class Problem:
    title: str
    message: str
    fix: str
    action: str | None = None  # key of a launcher action: add_roms, wizard, edit_rewards, refresh, cpu, help
    details: str = ""
    groups: dict = field(default_factory=dict)


# Launcher action key -> button label (the launcher supplies what each one does)
ACTION_LABELS = {
    "add_roms": "Add ROMs...",
    "wizard": "Open New game wizard",
    "edit_rewards": "Edit rewards...",
    "refresh": "Refresh lists",
    "runs": "Open runs folder",
}

# (pattern, title, message, fix, action). First match wins, so specific patterns come first.
# {name} placeholders are filled from the pattern's named groups.
RULES: list[tuple[str, str, str, str, str | None]] = [
    (r"No ROM for '(?P<game>[^']+)'",
     "Game ROM missing",
     "RetroMLG doesn't have the ROM file for {game} yet, so it can't start the game.",
     "Click 'Add ROMs...' and pick your own copy of the game (a .zip is fine), or drag the file onto the "
     "launcher window. It has to be the original, unmodified ROM.",
     "add_roms"),
    (r"RomMissingError|Game not found",
     "Game ROM missing",
     "RetroMLG doesn't have the ROM file for {game} yet, so it can't start the game.",
     "Click 'Add ROMs...' and pick your own copy of the game (a .zip is fine), or drag the file onto the "
     "launcher window. It has to be the original, unmodified ROM.",
     "add_roms"),
    (r"Could not load ROM",
     "The emulator couldn't start this game",
     "The game's ROM file was added, but the emulator refused to start it. The file may be damaged, belong to "
     "a different console, or use a special cartridge chip the emulator doesn't support.",
     "Try another copy of the game with 'Add ROMs...'. To remove the broken one, delete its folder inside the "
     "custom_games folder next to RetroMLG, then click 'Refresh lists'.",
     "add_roms"),
    (r"save state '(?P<state>[^']+)' not found",
     "Save state not found",
     "The start point '{state}' doesn't exist any more (it may have been deleted or renamed).",
     "Click 'Refresh lists', then pick another one under 'Start at', or choose the game's normal start.",
     "refresh"),
    (r"no final_model\.zip in|no model in|no checkpoint at or below|no trained model",
     "This run has no saved AI yet",
     "The training run you picked hasn't saved a model yet, so there's nothing to watch or continue.",
     "Let training run a bit longer (it saves every so often), or pick a different run under 'Trained run'.",
     "refresh"),
    (r"config not found: (?P<cfg>\S+)",
     "Game settings not found",
     "RetroMLG couldn't find the settings file for '{cfg}'.",
     "Click 'Refresh lists' and pick the game again. If it's a new game, the New game wizard sets it up.",
     "wizard"),
    (r"JSONDecodeError|Expecting (?:value|property name|',' delimiter)|ConfigError|invalid config",
     "A game's settings file is damaged",
     "One of the game settings files couldn't be read. This usually happens after editing a .json file by hand.",
     "Click 'Edit rewards...' to look at the game's settings and save them again. If you edited the file by "
     "hand, check it for a missing comma or quote.",
     "edit_rewards"),
    (r"CUDA error|CUDA out of|cuDNN|Torch not compiled with|no CUDA GPUs|NVIDIA driver",
     "Graphics card problem",
     "The AI tried to use your graphics card and it didn't work.",
     "On the Train tab, click 'More options' and set 'Run AI on' to CPU, then start again.",
     None),
    (r"MemoryError|Unable to allocate|[Oo]ut of memory|[Nn]ot enough memory|DefaultCPUAllocator|paging file",
     "Ran out of memory",
     "Your computer ran out of memory.",
     "Lower 'Parallel emulators' on the Train tab (try half), close other programs, and start again.",
     None),
    (r"No space left on device|Errno 28|[Dd]isk (?:is )?full",
     "Disk is full",
     "There's no free space left on the drive RetroMLG saves to.",
     "Free up some space, or delete old training runs: click 'Open runs folder' and remove runs you no longer "
     "need (or old videos inside them).",
     "runs"),
    (r"PermissionError|Permission denied|Access is denied|WinError 5\b|WinError 32\b",
     "Windows blocked a file",
     "RetroMLG wasn't allowed to write or open one of its files.",
     "Close any program that has a RetroMLG file open (for example a video player showing a recording). If "
     "RetroMLG is inside 'Program Files', move the whole RetroMLG folder to Documents or the Desktop.",
     None),
    (r"ffmpeg|imageio|[Vv]ideo writer",
     "Video recording failed",
     "Saving a best-run video didn't work.",
     "Set 'Record best runs' to off for now and start again. Training itself is fine without videos.",
     None),
    (r"pygame\.error|video system not initialized|No available video device",
     "Couldn't open the game window",
     "The game window couldn't be opened.",
     "Make sure you're not running RetroMLG over Remote Desktop or with the screen locked, then try again. "
     "On the Train tab you can also turn off 'Show live view'.",
     None),
    (r"ModuleNotFoundError|ImportError|DLL load failed|No module named",
     "Part of RetroMLG is missing",
     "A part of RetroMLG that this needs couldn't be loaded.",
     "Unzip the whole RetroMLG download again into a new folder (don't move single files out of it), "
     "and start RetroMLG.exe from there.",
     None),
    (r"BrokenPipeError|EOFError|ConnectionResetError|worker.*(?:died|crashed)",
     "An emulator copy stopped unexpectedly",
     "One of the parallel game copies crashed, which stopped the task.",
     "Try again with fewer 'Parallel emulators'. If it keeps happening with this game, try another start point "
     "under 'Start at'.",
     None),
]


def _last_error_line(text: str) -> str:
    """The most useful single line of a traceback / log tail: the final 'SomeError: message' line."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        if re.match(r"^[\w.]*(Error|Exception|Exit|Interrupt)\b.*", ln) or ln.startswith("error:") or \
                "error:" in ln[:40]:
            return ln
    return lines[-1] if lines else ""


def error_part(text: str) -> str:
    """The part of a task's output that is about the error: the last traceback, else the last few lines.
    (Normal output such as 'Using cuda device' must not be mistaken for the problem.)"""
    i = text.rfind("Traceback (most recent call last)")
    if i >= 0:
        return text[i:]
    return "\n".join(text.strip().splitlines()[-6:])


def explain(text: str, task: str = "") -> Problem:
    """A friendly Problem for an error message, traceback or task output tail."""
    focus = error_part(text)
    for pattern, title, message, fix, action in RULES:
        m = re.search(pattern, focus)
        if m:
            groups = {k: v for k, v in m.groupdict().items() if v}
            if "game" in groups:
                groups["game"] = re.sub(r"-v\d+$", "", groups["game"])  # SuperMarioBros-Nes-v0 -> ...-Nes
            fill = {"game": "this game", "state": "?", "cfg": "?", **groups}
            return Problem(title, message.format(**fill), fix, action, text.strip(), groups)
    where = f" while running '{task}'" if task else ""
    last = _last_error_line(text)
    return Problem(
        "Something went wrong",
        f"RetroMLG hit a problem{where}." + (f"\n\nWhat it said: {last}" if last else ""),
        "Try again. If it keeps happening, click 'Copy details' and paste them to Claude (or whoever helps you "
        "with RetroMLG) so they can see exactly what happened.",
        None, text.strip())


class ErrorDialog:
    """A popup: what went wrong, how to fix it, an optional fix button, and hidden technical details."""

    def __init__(self, master, problem: Problem, actions: dict | None = None, transient: bool = True):
        import tkinter as tk
        from tkinter import ttk
        self.problem = problem
        self.win = win = tk.Toplevel(master)
        win.title(f"RetroMLG - {problem.title}")
        if transient:  # (not when the master is hidden: Windows would hide the popup too)
            win.transient(master)
        win.resizable(True, True)
        body = ttk.Frame(win, padding=14)
        body.pack(fill="both", expand=True)
        head = ttk.Frame(body)
        head.pack(fill="x")
        tk.Label(head, text="⚠", font=("TkDefaultFont", 22), foreground=color("warn")).pack(side="left", padx=(0, 10))
        ttk.Label(head, text=problem.title, font=heading_font(12)).pack(side="left")
        ttk.Label(body, text=problem.message, wraplength=460, justify="left").pack(anchor="w", pady=(10, 6))
        fixf = tk.Frame(body, background=color("note_bg"), padx=10, pady=8)
        fixf.pack(fill="x", pady=(2, 8))
        tk.Label(fixf, text="How to fix it", font=("TkDefaultFont", 9, "bold"),
                 background=color("note_bg"), foreground=color("fg")).pack(anchor="w")
        tk.Label(fixf, text=problem.fix, wraplength=440, justify="left",
                 background=color("note_bg"), foreground=color("fg")).pack(anchor="w")

        self.details = tk.Text(body, height=10, width=80, wrap="none", font=mono_font(10))
        self.details.insert("1.0", problem.details or "(no details)")
        self.details.configure(state="disabled")
        self.details_shown = False

        bar = ttk.Frame(body)
        bar.pack(fill="x", side="bottom", pady=(6, 0))
        self.bar = bar
        actions = actions or {}
        if problem.action and problem.action in actions:
            label = ACTION_LABELS.get(problem.action, problem.action)
            ttk.Button(bar, text=label, command=lambda: self._do(actions[problem.action]),
                       style="Accent.TButton").pack(side="left")
        self.details_btn = ttk.Button(bar, text="Show details", command=self.toggle_details)
        self.details_btn.pack(side="left", padx=6)
        self.copy_btn = ttk.Button(bar, text="Copy details", command=self.copy)
        self.copy_btn.pack(side="left")
        ok = ttk.Button(bar, text="OK", command=win.destroy)
        ok.pack(side="right")
        ok.focus_set()
        win.bind("<Escape>", lambda _e: win.destroy())
        win.bind("<Return>", lambda _e: win.destroy())

    def _do(self, fn):
        self.win.destroy()
        fn()

    def toggle_details(self):
        self.details_shown = not self.details_shown
        if self.details_shown:
            self.details.pack(fill="both", expand=True, before=self.bar)
            self.details.see("end")
            self.details_btn.configure(text="Hide details")
        else:
            self.details.pack_forget()
            self.details_btn.configure(text="Show details")

    def copy(self):
        p = self.problem
        self.win.clipboard_clear()
        self.win.clipboard_append(f"{p.title}\n{p.message}\n\n{p.details}")
        self.copy_btn.configure(text="Copied")
