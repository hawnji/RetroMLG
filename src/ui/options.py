"""Every command-line option the launcher shows, with its label, tooltip and default, plus the code
that turns launcher settings back into a command line. Pure Python (no Tk), so it is unit-tested.

A tab's settings are a plain dict {option key: value}; the same dicts are what presets and the
remembered per-game settings store.
"""
from __future__ import annotations

import os
import re
import shlex
import sys
from dataclasses import dataclass, field
from typing import Any

CPUS = os.cpu_count() or 4


@dataclass(frozen=True)
class Opt:
    key: str
    label: str
    tip: str
    kind: str  # int | float | steps | bool | choice | text
    default: Any
    flag: str | None = None  # None: launcher-only setting
    cli_default: Any = None  # flag is left off the command when the value equals this
    choices: dict = field(default_factory=dict)  # value -> friendly label (kind == "choice")
    lo: float | None = None
    hi: float | None = None
    advanced: bool = False
    values: tuple = ()  # suggestions for a free-text box (speed, steps)


VIEW = {"grid": "Grid: all instances the same size",
        "spotlight": "Spotlight: best running instance large",
        "solo": "Solo: only the best running instance"}
RESET = {"continuous": "Continuous: each restarts as soon as it fails",
         "sync": "Sync: all play until they fail, then restart together"}
CURIOSITY = {"auto": "Auto: only for games without rewards set up",
             "off": "Off: game reward only",
             "mix": "Mix: game reward + exploring new screens",
             "only": "Only: exploring new screens, ignore game reward"}
RECORD = {"mp4": "MP4 video of each new best run", "gif": "GIF of each new best run",
          "both": "MP4 + GIF of each new best run", "off": "Off"}
MOVES = {"sample": "Like training: by the AI's odds (recommended)",
         "best": "Favourite only: always its top move"}
DEVICE = {"auto": "Auto (graphics card if available)", "cpu": "CPU only", "cuda": "NVIDIA graphics card (CUDA)"}
STEP_SUGGESTIONS = ("50k", "100k", "500k", "1M", "2M", "5M", "10M", "50M")

TRAIN = [
    Opt("n_envs", "AI players", "How many copies of the game the AI plays at once (1-16). More = faster "
        "learning, up to the number of CPU cores (you have %d)." % CPUS, "int", min(8, CPUS), "--n-envs", 8,
        lo=1, hi=16),
    Opt("timesteps", "Training length", "How many game steps to train for. 100k is a quick test, 1M a good "
        "first run, 10M+ for overnight. You can type e.g. 250k or 3M. When continuing a run, this is how "
        "many MORE steps.", "steps", 1_000_000, "--timesteps", 1_000_000, values=STEP_SUGGESTIONS),
    Opt("watch", "Show live view", "Open a window showing every emulator while it trains. Keys in that "
        "window: SPACE pause, H hide screens (trains faster), V change view, I controller, F11 fullscreen, "
        "ESC close it "
        "(training goes on).",
        "bool", True, "--watch", False),
    Opt("training_mode", "Training mode", "Standard pauses to learn. Smooth buffers the view. Continuous learns while playing, with up to one batch of delay.",
        "choice", "standard", "--training-mode", "standard",
        choices={"standard": "Standard", "smooth": "Smooth viewing", "continuous": "Continuous (experimental)"}),
    Opt("view", "View", "How the live view lays out the emulators.", "choice", "grid", "--view", "grid",
        choices=VIEW),
    Opt("fullscreen", "Start fullscreen", "Open the window filling the whole screen. While it runs, F11 (or Alt+Enter) switches between fullscreen and a window, and ESC leaves fullscreen.", "bool", False, "--fullscreen", False),
    Opt("controller", "Show controller", "Draw the console's controller under the big screen and light up the "
        "buttons the AI is pressing. Press I in the window to show or hide it any time.", "bool", False,
        "--controller", False),
    Opt("reset_mode", "Restart", "What happens when an instance loses. Sync makes runs easier to compare "
        "side by side; Continuous wastes no time.", "choice", "continuous", "--reset-mode", "continuous",
        choices=RESET),
    Opt("curiosity", "Curiosity", "Rewards the AI for reaching screens it hasn't seen much. Useful for games "
        "whose rewards you haven't set up yet, or when it gets stuck. 'Game's setting' uses what you chose "
        "in Edit rewards (Auto if you never changed it).", "choice", "game", "--curiosity", "game",
        choices={"game": "Game's setting (see Edit rewards)", **CURIOSITY}),
    Opt("auto_rewards", "Find rewards by itself", "Only for a game with no rewards set up yet: before training, "
        "RetroMLG presses random buttons for a little while, spots the score, how far it got and the lives in the "
        "game's memory, and saves them as rewards (you'll see them in Edit rewards, marked 'found automatically'). "
        "It's a best guess: points only come for beating its own best, and curiosity stays on in case a guess is "
        "wrong. For a surer result use Edit rewards > 'Find rewards for me...' and play a minute yourself.",
        "bool", False, "--auto-rewards", False),
    Opt("record", "Record best runs", "Saves a video every time the AI beats its best score, in the run's "
        "videos folder.", "choice", "mp4", "--record", "mp4", choices=RECORD),
    Opt("live_graphs", "Open live graphs", "Show a window with reward over time while training.", "bool", True),
    # advanced
    Opt("minutes", "Time limit (minutes)", "Stop and save when time or steps run out. 0 disables the timer.",
        "int", 0, "--minutes", 0, lo=0, hi=10080, advanced=True),
    Opt("checkpoint_every", "Save a checkpoint every", "How often (in steps) a copy of the AI is saved, so "
        "you can watch or continue from that point later.", "steps", 100_000, "--checkpoint-every", 100_000,
        values=("50k", "100k", "250k", "500k", "1M"), advanced=True),
    Opt("frame_skip", "Frames per action", "How many frames each button press lasts. 0 uses the game's "
        "setting (usually 4). Higher = faster but less precise.", "int", 0, "--frame-skip", 0, lo=0, hi=16,
        advanced=True),
    Opt("curiosity_coef", "Curiosity strength", "How much exploring new screens is worth compared to the "
        "game reward (1 = normal).", "float", 1.0, "--curiosity-coef", 1.0, lo=0, hi=100, advanced=True),
    Opt("record_keep", "Videos to keep", "Only the newest this many best-run videos are kept (0 = keep all).",
        "int", 5, "--record-keep", 5, lo=0, hi=1000, advanced=True),
    Opt("watch_fps", "Live view redraws / second", "Lower this if the live view slows training down.",
        "float", 30, "--watch-fps", 30, lo=1, hi=240, advanced=True),
    Opt("n_steps", "Steps per update", "How many steps each emulator plays before the AI learns from them. "
        "0 uses the game's setting. Leave at 0 unless you know PPO.", "int", 0, "--n-steps", 0, lo=0,
        hi=100_000, advanced=True),
    Opt("seed", "Random seed", "Change it to get a different training run with the same settings.", "int", 0,
        "--seed", 0, lo=0, hi=2**31 - 1, advanced=True),
    Opt("device", "Run AI on", "Where the neural network runs. Auto is right for almost everyone.", "choice",
        "auto", "--device", "auto", choices=DEVICE, advanced=True),
]

WATCH = [
    Opt("n_envs", "Instances", "How many copies of the game the trained AI plays at once.", "int", 1,
        "--n-envs", 1, lo=1, hi=16),
    Opt("speed", "Speed", "1 = normal game speed, 2 = double, 0 = as fast as possible.", "float", 1.0,
        "--speed", 1.0, lo=0, hi=64, values=("0.5", "1", "2", "4", "8", "16", "0")),
    Opt("view", "View", "How the window lays out the instances.", "choice", "spotlight", "--view", "grid",
        choices=VIEW),
    Opt("fullscreen", "Start fullscreen", "Open the window filling the whole screen. While it runs, F11 (or Alt+Enter) switches between fullscreen and a window, and ESC leaves fullscreen.", "bool", False, "--fullscreen", False),
    Opt("controller", "Show controller", "Draw the console's controller under the big screen and light up the "
        "buttons the AI is pressing. Press I in the window to show or hide it any time.", "bool", False,
        "--controller", False),
    Opt("reset_mode", "Restart", "What happens when an instance loses.", "choice", "continuous",
        "--reset-mode", "continuous", choices=RESET),
    Opt("record", "Record best runs", "Saves a video when an instance beats the best score so far.", "choice",
        "mp4", "--record", "mp4", choices=RECORD),
    Opt("moves", "Pick moves", "How the AI chooses each move. 'Like training' rolls the dice with the AI's own "
        "odds, exactly as it plays while learning. 'Favourite only' always takes its top move: steadier once "
        "it is well trained, but a barely trained AI just repeats one move (Mario running right into the "
        "first enemy). The Watch window shows how sure the AI is.", "choice", "sample", "--moves", "sample",
        choices=MOVES),
    Opt("smooth", "Smooth playback", "Show every frame of the big screens instead of one per AI move. "
        "Turn off only if a slow PC can't keep up.", "choice", "on", "--smooth", "on",
        choices={"on": "On: every frame (smooth)", "off": "Off: one frame per AI move (lighter)"},
        advanced=True),
    Opt("episodes", "Stop after games", "Close after this many finished games (0 = keep playing).", "int", 0,
        "--episodes", 0, lo=0, hi=100_000, advanced=True),
    Opt("record_keep", "Videos to keep", "Only the newest this many videos are kept (0 = keep all).", "int", 5,
        "--record-keep", 5, lo=0, hi=1000, advanced=True),
]

PLAY = [
    Opt("inspect", "Open RAM inspector", "A side panel for finding where the game keeps lives, score, "
        "position... in memory. Those become the values your rewards are built from.", "bool", False,
        "--inspect", False),
    Opt("speed", "Speed", "1 = normal game speed. You can also change it with + and - while playing.",
        "float", 1.0, "--speed", 1.0, lo=0, hi=16, values=("0.5", "1", "2", "4")),
    Opt("fullscreen", "Start fullscreen", "Open the window filling the whole screen. While it runs, F11 (or Alt+Enter) switches between fullscreen and a window, and ESC leaves fullscreen.", "bool", False, "--fullscreen", False),
    Opt("controller", "Show controller", "Draw the console's controller under the game and light up the "
        "buttons you are pressing. Press I in the window to show or hide it any time.", "bool", False,
        "--controller", False),
    Opt("scale", "Window size", "How much to enlarge the game picture (0 = automatic).", "float", 0, "--scale",
        0, lo=0, hi=10, values=("0", "2", "3", "4"), advanced=True),
]

TABS = {"train": TRAIN, "watch": WATCH, "play": PLAY}

_STEPS_RE = re.compile(r"^\s*([0-9][0-9_,]*(?:\.[0-9]+)?)\s*([kKmMbB]?)\s*$")


def parse_steps(text) -> int:
    """'1,000,000', '1M', '250k', '2.5m' -> int. Raises ValueError with a readable message."""
    if isinstance(text, (int, float)):
        return int(text)
    m = _STEPS_RE.match(str(text))
    if not m:
        raise ValueError(f"'{text}' is not a number of steps (examples: 100000, 250k, 2M)")
    n = float(m.group(1).replace(",", "").replace("_", ""))
    return int(n * {"": 1, "k": 1e3, "m": 1e6, "b": 1e9}[m.group(2).lower()])


def fmt_steps(n: int) -> str:
    """1000000 -> '1M', 250000 -> '250k', 2500000 -> '2.5M'."""
    n = int(n)
    for div, suf in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "k")):
        if n >= div and (n * 10) % div == 0:
            return f"{n / div:g}{suf}"
    return str(n)


def coerce(opt: Opt, value):
    """Launcher text/value -> typed value. Raises ValueError naming the option."""
    try:
        if opt.kind == "bool":
            return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")
        if opt.kind == "choice":
            if value not in opt.choices:
                raise ValueError(f"must be one of {', '.join(opt.choices)}")
            return value
        if opt.kind == "steps":
            v = parse_steps(value)
        elif opt.kind == "int":
            v = int(float(str(value).replace(",", "")))
        elif opt.kind == "float":
            v = float(str(value).replace(",", "."))
        else:
            return str(value)
    except ValueError as e:
        raise ValueError(f"{opt.label}: {e}") from None
    if (opt.lo is not None and v < opt.lo) or (opt.hi is not None and v > opt.hi):
        raise ValueError(f"{opt.label}: must be between {opt.lo:g} and {opt.hi:g}")
    return v


def defaults(tab: str) -> dict:
    return {o.key: o.default for o in TABS[tab]}


def clean(tab: str, settings: dict) -> dict:
    """Typed settings for `tab`: unknown keys dropped, bad/missing values replaced by defaults."""
    out = {}
    for o in TABS[tab]:
        try:
            out[o.key] = coerce(o, settings.get(o.key, o.default))
        except ValueError:
            out[o.key] = o.default
    return out


def option_args(tab: str, settings: dict) -> list[str]:
    """CLI flags for the options that differ from the command's own defaults. Raises ValueError."""
    args: list[str] = []
    for o in TABS[tab]:
        if not o.flag:
            continue
        v = coerce(o, settings.get(o.key, o.default))
        if o.kind == "bool":
            if v:
                args.append(o.flag)
        elif v != o.cli_default:
            args += [o.flag, f"{v:g}" if isinstance(v, float) else str(v)]
    return args


def train_args(settings: dict, game: str | None, state: list[str] | None = None, resume: str | None = None,
               checkpoint: str | None = None, stop_file: str | None = None) -> list[str]:
    """Full `train` command line (after the program name)."""
    args = ["train"]
    if resume:
        args += ["--resume", str(resume), "--checkpoint", checkpoint or "latest"]
    else:
        if not game:
            raise ValueError("Pick a game first")
        args += ["--config", game]
    args += option_args("train", settings)
    if state:
        args += ["--state", ",".join(state)]
    if stop_file:
        args += ["--stop-file", str(stop_file)]
    return args


def watch_args(settings: dict, run: str, checkpoint: str | None = None, state: list[str] | None = None) -> list[str]:
    if not run:
        raise ValueError("No trained runs yet. Train first (a checkpoint is saved every 100k steps).")
    args = ["play", "--run", str(run), "--checkpoint", checkpoint or "latest", *option_args("watch", settings)]
    if state:
        args += ["--state", ",".join(state)]
    return args


def play_args(settings: dict, game: str, state: list[str] | None = None) -> list[str]:
    if not game:
        raise ValueError("Pick a game first")
    args = ["manual", "--config", game, *option_args("play", settings)]
    if state:
        args += ["--state", ",".join(state)]
    return args


def program() -> list[str]:
    """How to start RetroMLG from a terminal: the exe, or python -m src.app from source."""
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return ["python", "-m", "src.app"]


def command_line(args: list[str]) -> str:
    """Copy-pasteable command (Windows-style quoting on Windows)."""
    parts = [*program(), *map(str, args)]
    if os.name == "nt":
        import subprocess
        return subprocess.list2cmdline(parts)
    return shlex.join(parts)


# ---- presets -----------------------------------------------------------------------------------------------
BUILTIN_PRESETS: dict[str, dict[str, dict]] = {
    "train": {
        "Quick test (100k steps)": {"n_envs": min(4, CPUS), "timesteps": 100_000, "watch": True, "view": "grid",
                               "live_graphs": True, "record": "mp4", "checkpoint_every": 50_000},
        "Normal run": {"n_envs": min(8, CPUS), "timesteps": 1_000_000, "watch": True, "view": "grid",
                       "live_graphs": True, "record": "mp4", "checkpoint_every": 100_000},
        "Watch it learn": {"n_envs": min(8, CPUS), "timesteps": 2_000_000, "watch": True, "view": "spotlight",
                           "reset_mode": "sync", "live_graphs": True, "record": "mp4"},
        "Overnight training": {"n_envs": min(16, CPUS), "timesteps": 10_000_000, "watch": False,
                               "live_graphs": True, "record": "mp4", "checkpoint_every": 500_000},
    },
    "watch": {
        "Watch best": {"n_envs": 1, "speed": 1.0, "view": "solo", "reset_mode": "continuous", "record": "off"},
        "Fast replay": {"n_envs": 4, "speed": 0.0, "view": "grid", "reset_mode": "continuous", "record": "off"},
        "Race them all": {"n_envs": min(16, CPUS), "speed": 1.0, "view": "spotlight", "reset_mode": "sync",
                          "record": "mp4"},
    },
    "play": {
        "Just play": {"inspect": False, "speed": 1.0},
        "Find RAM values": {"inspect": True, "speed": 1.0},
    },
}


def apply_preset(tab: str, current: dict, preset: dict) -> dict:
    """Preset values over the current settings (a preset may set only some options)."""
    return clean(tab, {**current, **preset})
