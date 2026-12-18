"""RetroMLG launcher: one entry point for the packaged exe and for `python -m src.app`.

    RetroMLG.exe                       open the launcher window
    RetroMLG.exe train --config ...    same flags as python -m src.agents.train
    RetroMLG.exe play|manual|import|graphs ...
    RetroMLG.exe video-test [dir]      check the bundled video encoder
    RetroMLG.exe some.nes other.zip    open the launcher and add those ROMs (drag files onto the exe)
    RetroMLG.exe --version             print the version

The window runs each task as a child process (the same exe with a sub-command), so the launcher
stays responsive, several tasks can run at once, and each task's output streams into the log pane.
"""
from __future__ import annotations

import json
import multiprocessing
import uuid
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

COMMANDS = {
    "train": "src.agents.train",
    "play": "src.agents.play",
    "manual": "src.manual.manual_play",
    "import": "src.tools.import_roms",
    "graphs": "src.tools.graphs",
    "ghosts": "src.tools.ghost_view",
    "find-rewards": "src.tools.find_rewards",  # the reward finder window runs this
    "video-test": "src.tools.video",  # writes a test MP4 + GIF: checks the bundled encoder works
    "ui-test": "src.ui.selftest",  # opens every launcher window once and closes them (CI smoke test)
}
NEW_RUN = "New run"


def run_command(cmd: str, argv: list[str]) -> None:
    import importlib
    importlib.import_module(COMMANDS[cmd]).main(argv)


def child_cmd(cmd: str, *args: str) -> list[str]:
    from src.config import FROZEN
    base = [sys.executable] if FROZEN else [sys.executable, "-m", "src.app"]
    return [*base, cmd, *map(str, args)]


def list_configs(installed=None) -> list[str]:
    """Tuned games (configs/), then installed Stable-Retro games without a config as retro:<GameId>."""
    import json

    from src.config import AUTO_PREFIX, CONFIG_DIR
    paths = sorted(CONFIG_DIR.glob("*/*.json"))
    tuned = []
    for p in paths:
        try:
            tuned.append(json.loads(p.read_text()).get("game"))
        except (OSError, ValueError):
            pass
    return [p.relative_to(CONFIG_DIR).with_suffix("").as_posix() for p in paths] + \
        [AUTO_PREFIX + g for g in (installed_games() if installed is None else installed) if g not in tuned]


def installed_games() -> list[str]:
    try:
        from src.env.retro_backend import _retro
        retro = _retro()
    except Exception:  # noqa: BLE001 - launcher must still open
        return []
    out = []
    for g in retro.data.list_games():
        try:
            retro.data.get_romfile_path(g)
            out.append(g)
        except FileNotFoundError:
            pass
    return out


def list_runs() -> list[str]:
    """Run dirs that hold a model, newest first, relative to runs/."""
    from src.config import RUNS_DIR
    from src.runs import list_runs as _list_runs
    return [d.relative_to(RUNS_DIR).as_posix() for d in _list_runs(RUNS_DIR)]


def checkpoint_choices(run: Path) -> dict[str, str]:
    """Launcher label -> --checkpoint value for every saved model of a run, most trained first."""
    from src.runs import list_models
    out = {}
    for i, m in enumerate(list_models(run)):
        label = m.label + ("  (latest)" if i == 0 else "")
        out[label] = "final" if m.final else str(m.steps)
    return out


DEFAULT_STATE = "(game's normal start)"


def state_choices(game: str) -> list[str]:
    """Start-state dropdown values: the config default, then your F5 saves, then built-in states."""
    from src.env.states import list_states
    try:
        return [DEFAULT_STATE, *list_states(game)]
    except Exception:  # noqa: BLE001
        return [DEFAULT_STATE]


def config_game(cfg_name_or_path) -> str | None:
    from src.config import load_config
    try:
        return load_config(cfg_name_or_path)["game"]
    except Exception:  # noqa: BLE001
        return None


def config_name_for(game_id: str, names: list[str]) -> str | None:
    """Launcher list entry for a Stable-Retro game id: its tuned config if there is one, else retro:<id>."""
    from src.config import AUTO_PREFIX
    for n in names:
        if not n.startswith(AUTO_PREFIX) and config_game(n) == game_id:
            return n
    return AUTO_PREFIX + game_id if AUTO_PREFIX + game_id in names else None


def _values(box) -> list[str]:
    """A combobox's items as a list (Tk returns '' when there are none)."""
    v = box.cget("values")
    return list(box.tk.splitlist(v)) if v else []


ROM_FILETYPES = [("ROM files", "*.nes *.sfc *.smc *.md *.gen *.smd *.bin *.gb *.gbc *.gba *.sms *.gg *.pce *.a26 *.32x *.zip"),
                 ("All files", "*.*")]
CUSTOM = "(custom)"


class Launcher:
    """The RetroMLG window. Every button runs the same command you could type, as a child process."""

    def __init__(self, import_on_start: list[str] | None = None, store=None):
        import tkinter as tk
        from tkinter import ttk

        from src.config import RUNS_DIR
        from src.ui import options
        from src.ui.store import Store
        from src.ui import theme
        from src.ui.widgets import ChoiceBox, OptionForm, help_icon, tip
        self.tk, self.ttk = tk, ttk
        self.store = store or Store()
        self.procs: list[tuple[str, subprocess.Popen, Path | None]] = []
        self.stopping: set[int] = set()  # pids you stopped: their exit isn't an error
        self.charts = {}
        self.popups: dict[str, object] = {}  # open error popups by title (no pile of identical ones)
        self.help_win = None
        import queue
        self.ui_queue: queue.Queue = queue.Queue()
        self.root = root = self._make_root()
        theme.load_fonts()
        self.theme = theme.apply(root, os.environ.get("RETROMLG_THEME") or self.store.get("theme"))
        from src.version import version_string
        self.version = version_string()
        root.title(f"RetroMLG {self.version}")
        root.report_callback_exception = self._on_tk_error  # a button's error -> friendly popup, not a crash
        root.minsize(850, 665)
        RUNS_DIR.mkdir(exist_ok=True)
        self.cur_game: str | None = None  # game whose settings the form shows (for per-game memory)

        pad = {"padx": 8, "pady": 4}
        # --- header band: wordmark, game + start state, game buttons -------------------------------
        self.advanced = advanced = ttk.Frame(root)
        head = ttk.Frame(advanced, style="Header.TFrame", padding=(14, 12, 14, 4))
        head.pack(fill="x")
        brand = ttk.Frame(head, style="Header.TFrame")
        brand.pack(fill="x")
        ttk.Label(brand, text=self.theme.wordmark, style="Wordmark.TLabel").pack(side="left")
        tip(ttk.Button(brand, text="New game wizard...", command=self.open_wizard, style="Header.TButton"),
            "Step-by-step: add a ROM, make a starting save state, set up rewards, start training.").pack(side="right")
        tip(ttk.Button(brand, text="Edit rewards...", command=self.open_reward_editor, style="Header.TButton"),
            "What the AI gets points for, and when a try ends, for the selected game.").pack(side="right", padx=6)
        tip(ttk.Button(brand, text="Add ROMs...", command=self.add_roms, style="Header.TButton"),
            "Pick ROM files (or a .zip) to add games. You can also drag ROM files onto this window.").pack(
            side="right")
        top = ttk.Frame(head, style="Header.TFrame")
        top.pack(fill="x", pady=(12, 0))
        ttk.Label(top, text="Game", style="Header.TLabel").pack(side="left")
        self.game = tk.StringVar()
        self.game_box = ttk.Combobox(top, textvariable=self.game, state="readonly", width=36)
        self.game_box.pack(side="left", padx=(6, 18))
        self.game_box.bind("<<ComboboxSelected>>", lambda _e: self.on_game_change())
        tip(self.game_box, "Games with rewards set up are listed first. 'retro:' games are imported but have no "
                           "rewards yet: they train on curiosity, or click Edit rewards to set some up.")
        st = top
        ttk.Label(st, text="Start at", style="Header.TLabel").pack(side="left")
        self.state = tk.StringVar(value=DEFAULT_STATE)
        self.state_box = ttk.Combobox(st, textvariable=self.state, state="readonly", width=26)
        self.state_box.pack(side="left", padx=6)
        help_icon(st, "Where each try starts: the game's normal start, a level, or a save state you made with F5 "
                      "while playing yourself. Used by Train and Play yourself.", style="HeaderHelp.TLabel").pack(
            side="left")
        self.drop_hint = ttk.Label(head, text="", style="HeaderMuted.TLabel")
        self.drop_hint.pack(anchor="w", pady=(8, 4))
        self.stripe = tk.Frame(advanced, height=4)
        if self.theme.stripe:
            self.stripe.configure(background=self.theme.stripe)
            self.stripe.pack(fill="x")

        tabs = self.tabs = ttk.Notebook(advanced)
        tabs.pack(fill="x")
        self.forms: dict[str, OptionForm] = {}
        self.preset_vars: dict = {}

        # --- Train -----------------------------------------------------------------------------------
        t = ttk.Frame(tabs, padding=(16, 14))
        tabs.add(t, text="  Train  ")
        self._preset_row(t, "train")
        self.forms["train"] = OptionForm(t, options.TRAIN, start_row=1, on_change=lambda: self._customised("train"),
                                         advanced_later=True)
        r = self.forms["train"].next_row
        self.resume_run = tk.StringVar(value=NEW_RUN)
        self.resume_box = ttk.Combobox(t, textvariable=self.resume_run, state="readonly", width=44)
        self.resume_box.bind("<<ComboboxSelected>>", lambda _e: self._fill_ckpts(self.resume_run, self.resume_ckpt))
        self._row(t, r, "Continue from", self.resume_box, "New run starts from scratch. Pick an earlier run to "
                  "keep training it (Training length is then how many MORE steps).")
        self.resume_ckpt = self._ckpt_box(t)
        self._row(t, r + 1, "Checkpoint", self.resume_ckpt, "Which saved copy of that run to continue. The latest "
                  "keeps going in the same run; an older one starts a new branch so the original is kept.")
        r = self.forms["train"].add_advanced(t, r + 2)
        self._buttons(t, r, ("Start training", self.train), ("Show command", lambda: self.show_command("train")))

        # --- Watch -----------------------------------------------------------------------------------
        w = ttk.Frame(tabs, padding=(16, 14))
        tabs.add(w, text="  Watch agent  ")
        self._preset_row(w, "watch")
        self.run = tk.StringVar()
        self.run_box = ttk.Combobox(w, textvariable=self.run, state="readonly", width=44)
        self.run_box.bind("<<ComboboxSelected>>", lambda _e: (self._fill_ckpts(self.run, self.play_ckpt),
                                                              self.refresh_states()))
        self._row(w, 1, "Trained run", self.run_box, "A training run (game / date-time). Runs appear once they "
                  "have saved a model.")
        self.play_ckpt = self._ckpt_box(w)
        self._row(w, 2, "Checkpoint", self.play_ckpt, "Which saved copy to watch: the latest is the most "
                  "trained. Older ones show how it played earlier.")
        self.play_state = tk.StringVar(value=DEFAULT_STATE)
        self.play_state_box = ttk.Combobox(w, textvariable=self.play_state, state="readonly", width=32)
        self._row(w, 3, "Start at", self.play_state_box, "Where each try starts (save states of that run's game).")
        self.forms["watch"] = OptionForm(w, options.WATCH, start_row=4, on_change=lambda: self._customised("watch"))
        self._buttons(w, self.forms["watch"].next_row, ("Watch", self.play), ("Graphs", self.graphs),
                      ("Show command", lambda: self.show_command("watch")))

        # --- Play yourself ---------------------------------------------------------------------------
        m = ttk.Frame(tabs, padding=(16, 14))
        tabs.add(m, text="  Play yourself  ")
        self._preset_row(m, "play")
        ttk.Label(m, justify="left", style="Muted.TLabel", text=(
            "Arrows = D-pad, Z = B, X = A, Enter = START, Right Shift = SELECT\n"
            "R reset, SPACE pause, +/- speed, F1 show RAM values, ESC quit\n"
            "F5 save state (then pick it under Start at), F9 load last save, F2 RAM inspector")).grid(
            row=1, column=0, columnspan=3, sticky="w", pady=(0, 4))
        self.forms["play"] = OptionForm(m, options.PLAY, start_row=2, on_change=lambda: self._customised("play"))
        self._buttons(m, self.forms["play"].next_row, ("Play", self.manual),
                      ("Open save states folder", self.open_states), ("All hotkeys", lambda: self.open_help(1)),
                      ("Show command", lambda: self.show_command("play")))

        # --- bottom bar + log ----------------------------------------------------------------------------
        bar = ttk.Frame(advanced)
        bar.pack(fill="x", **pad)
        tip(ttk.Button(bar, text="Stop all", command=self.stop_all),
            "Stops everything that's running. Training saves its model first.").pack(side="left")
        tip(ttk.Button(bar, text="Open runs folder", command=self.open_runs),
            "Your training runs: saved AIs (checkpoints), logs and best-run videos, one folder per game "
            "and date.").pack(side="left", padx=6)
        tip(ttk.Button(bar, text="Refresh lists", command=self.refresh),
            "Re-scan games, runs and save states.").pack(side="left")
        tip(ttk.Button(bar, text="Help (F1)", command=self.open_help),
            "Getting started, every hotkey, and the version number.").pack(side="left", padx=6)
        self.version_label = ttk.Label(bar, text=f"v{self.version}", style="Muted.TLabel")
        self.version_label.pack(side="right")
        tip(self.version_label, "RetroMLG version. Mention it when you report a problem.")
        looks = theme.names()
        self.look = ChoiceBox(bar, looks, value=self.theme.name, width=13,
                              on_change=lambda: self.set_look(self.look.value))
        self.look.pack(side="right", padx=(0, 10))
        tip(self.look, "How the launcher looks. Changes right away; windows that are already open keep the "
                       "old look until you reopen them.")
        ttk.Label(bar, text="Look", style="Muted.TLabel").pack(side="right", padx=(0, 6))
        self.status = ttk.Label(bar, text="")
        self.status.pack(side="right", padx=8)

        self.log = tk.Text(advanced, height=4, wrap="none", state="disabled", relief="flat", borderwidth=0,
                           highlightthickness=0, padx=10, pady=8)
        self.log.pack(fill="both", expand=True, padx=8, pady=(4, 8))
        self._style_log()

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.bind("<F1>", lambda _e: self.open_help())
        self._setup_drop()
        self.forms["watch"].set(options.clean("watch", self.store.get("watch", {})))
        self.refresh()
        last = self.store.get("last_game")
        if last in _values(self.game_box):
            self.game.set(last)
        if self.store.get("last_run") in _values(self.run_box):
            self.run.set(self.store.get("last_run"))
            self._fill_ckpts(self.run, self.play_ckpt)
        self.on_game_change(save_previous=False)
        tabs.select(self.store.get("last_tab", 0) if isinstance(self.store.get("last_tab"), int) else 0)
        if not [c for c in _values(self.game_box) if "Airstriker" not in c]:
            self.write("Welcome! Click 'New game wizard...' to add your first game, or try training on Airstriker "
                       "(a free game that comes with RetroMLG).\n")
        else:
            self.write("Pick a game and a tab, then press the big button. Hover over anything for help.\n")
        from src.ui.home import Home, SystemBar
        self.home = Home(self)
        self.system = SystemBar(self)
        self.set_mode(self.store.get("advanced", False))
        if import_on_start:
            root.after(300, self.import_paths, import_on_start)
        self._poll_timer = root.after(100, self.poll)
        root.bind("<Destroy>", lambda e: root.after_cancel(self._poll_timer) if e.widget == root else None, add="+")

    # ---- construction helpers ------------------------------------------------------------------------
    def toggle_mode(self):
        self.set_mode(not bool(self.advanced.winfo_manager()))

    def set_mode(self, advanced):
        self.store.set("advanced", advanced)
        self.system.switch.configure(text="Simple mode" if advanced else "Advanced")
        if advanced:
            self.home.frame.pack_forget()
            self.advanced.pack(fill="both", expand=True)
        else:
            self.advanced.pack_forget()
            self.home.frame.pack(fill="both", expand=True)
            if config_game(self.game.get()) not in self.installed:
                first = next((name for name in self.game_names() if config_game(name) in self.installed), None)
                if first:
                    self.game.set(first)
                    self.on_game_change()
            self.home.refresh()

    def _style_log(self):
        from src.ui import theme
        th = self.theme
        self.log.configure(font=theme.font(th.mono), background=th.log_bg, foreground=th.log_fg,
                           insertbackground=th.log_fg, selectbackground=th.accent, selectforeground=th.accent_fg)

    def set_look(self, name: str):
        """Switch the launcher's look now and remember it."""
        from src.ui import theme
        if not name or name == self.theme.name:
            return
        self.theme = theme.apply(self.root, name)
        self.store.set("theme", name)
        self.store.save()
        self._style_log()
        if self.theme.stripe:
            self.stripe.configure(background=self.theme.stripe)
            self.stripe.pack(fill="x", before=self.tabs)
        else:
            self.stripe.pack_forget()

    def _make_root(self):
        try:
            from tkinterdnd2 import TkinterDnD
            root = TkinterDnD.Tk()
            self.dnd = True
            return root
        except Exception:  # noqa: BLE001 - drag and drop is optional
            self.dnd = False
            return self.tk.Tk()

    def _setup_drop(self):
        if not self.dnd:
            return
        try:
            from tkinterdnd2 import DND_FILES
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", lambda e: self.import_paths(list(self.root.tk.splitlist(e.data))))
            self.drop_hint.configure(text="Tip: drag ROM files onto this window to add them")
        except Exception:  # noqa: BLE001
            self.dnd = False

    def _row(self, parent, row, label, widget, help_text=""):
        from src.ui.widgets import help_icon, tip
        lab = self.ttk.Label(parent, text=label)
        lab.grid(row=row, column=0, sticky="w", pady=2)
        widget.grid(row=row, column=1, sticky="w", padx=6, pady=2)
        if help_text:
            tip(lab, help_text)
            tip(widget, help_text)
            help_icon(parent, help_text).grid(row=row, column=2, sticky="w")

    def _buttons(self, parent, row, *buttons):
        f = self.ttk.Frame(parent)
        f.grid(row=row, column=0, columnspan=3, sticky="w", pady=(8, 2))
        for i, (text, cmd) in enumerate(buttons):
            b = self.ttk.Button(f, text=text, command=cmd, style="Accent.TButton" if i == 0 else "TButton")
            b.pack(side="left", padx=(0 if i == 0 else 10, 0))

    def _preset_row(self, parent, tab):
        from src.ui.widgets import tip
        f = self.ttk.Frame(parent)
        f.grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 6))
        self.ttk.Label(f, text="Preset").pack(side="left")
        var = self.tk.StringVar(value=CUSTOM)
        box = self.ttk.Combobox(f, textvariable=var, state="readonly", width=28)
        box.pack(side="left", padx=6)
        box.bind("<<ComboboxSelected>>", lambda _e: self.apply_preset(tab, var.get()))
        tip(box, "One-click settings. Pick one, then adjust anything you like.")
        tip(self.ttk.Button(f, text="Save as preset...", command=lambda: self.save_preset(tab)),
            "Save the settings below under a name, to pick again later.").pack(side="left")
        tip(self.ttk.Button(f, text="Delete preset", command=lambda: self.delete_preset(tab)),
            "Delete the selected preset (only your own ones).").pack(side="left", padx=6)
        self.preset_vars[tab] = (var, box)
        self._fill_presets(tab)

    def _ckpt_box(self, parent):
        box = self.ttk.Combobox(parent, state="readonly", width=44)
        box.choices = {}
        return box

    def _fill_ckpts(self, run_var, box):
        """List the saved models of the run in `run_var` (most trained first, selected by default)."""
        from src.config import RUNS_DIR
        run = run_var.get()
        box.choices = {} if not run or run == NEW_RUN else checkpoint_choices(RUNS_DIR / run)
        box["values"] = list(box.choices)
        if box.get() not in box.choices:
            box.set(next(iter(box.choices), ""))

    @staticmethod
    def _ckpt_value(box) -> str | None:
        return box.choices.get(box.get())

    # ---- presets ------------------------------------------------------------------------------------
    def _preset_names(self, tab) -> tuple[list[str], list[str]]:
        from src.ui.options import BUILTIN_PRESETS
        return list(BUILTIN_PRESETS[tab]), [n for n in self.store.presets(tab) if n not in BUILTIN_PRESETS[tab]]

    def _fill_presets(self, tab, select: str | None = None):
        var, box = self.preset_vars[tab]
        builtin, mine = self._preset_names(tab)
        box["values"] = [*builtin, *mine]
        if select:
            var.set(select)

    def _customised(self, tab):
        self.preset_vars[tab][0].set(CUSTOM)

    def apply_preset(self, tab, name):
        from src.ui.options import BUILTIN_PRESETS, apply_preset
        preset = self.store.presets(tab).get(name) or BUILTIN_PRESETS[tab].get(name)
        if preset is None:
            return
        self.forms[tab].set(apply_preset(tab, self.forms[tab].get(), preset))
        self.preset_vars[tab][0].set(name)
        self.write(f"Preset '{name}' applied.\n")

    def save_preset(self, tab):
        from tkinter import messagebox, simpledialog

        from src.ui.options import BUILTIN_PRESETS
        try:
            values = self.forms[tab].values()
        except ValueError as e:
            messagebox.showerror("RetroMLG", str(e), parent=self.root)
            return
        cur = self.preset_vars[tab][0].get()
        name = simpledialog.askstring("Save preset", "Name for these settings:", parent=self.root,
                                      initialvalue="" if cur in (CUSTOM, *BUILTIN_PRESETS[tab]) else cur)
        if not name or not name.strip():
            return
        name = name.strip()
        if name in BUILTIN_PRESETS[tab]:
            name += " (mine)"
        self.store.save_preset(tab, name, values)
        self.store.save()
        self._fill_presets(tab, select=name)
        self.write(f"Saved preset '{name}'.\n")

    def delete_preset(self, tab):
        from tkinter import messagebox
        name = self.preset_vars[tab][0].get()
        if name not in self.store.presets(tab):
            messagebox.showinfo("RetroMLG", "Pick one of your own presets first (built-in ones can't be deleted).",
                                parent=self.root)
            return
        if messagebox.askyesno("RetroMLG", f"Delete preset '{name}'?", parent=self.root):
            self.store.delete_preset(tab, name)
            self.store.save()
            self._fill_presets(tab, select=CUSTOM)

    # ---- remembering settings per game -------------------------------------------------------------------
    def remember(self):
        """Save the form's settings for the current game, plus the watch tab and window state."""
        if self.cur_game:
            self.store.remember_game(self.cur_game, train=self.forms["train"].get(), play=self.forms["play"].get(),
                                     state=self.state.get(), preset_train=self.preset_vars["train"][0].get(),
                                     preset_play=self.preset_vars["play"][0].get())
            self.store.set("last_game", self.cur_game)
        self.store.set("watch", self.forms["watch"].get())
        self.store.set("last_run", self.run.get())
        try:
            self.store.set("last_tab", self.tabs.index(self.tabs.select()))
        except Exception:  # noqa: BLE001
            pass
        self.store.save()

    def on_game_change(self, save_previous: bool = True):
        from src.ui.options import clean
        if save_previous and self.cur_game and self.cur_game != self.game.get():
            self.remember()
        self.cur_game = self.game.get() or None
        mem = self.store.game(self.cur_game) if self.cur_game else {}
        if mem:  # a game you've used before: its own settings; a new game keeps what's on screen
            self.forms["train"].set(clean("train", mem.get("train", {})))
            self.forms["play"].set(clean("play", mem.get("play", {})))
            for tab in ("train", "play"):
                self.preset_vars[tab][0].set(mem.get(f"preset_{tab}", CUSTOM))
        self.refresh_states()
        if mem.get("state") in _values(self.state_box):
            self.state.set(mem["state"])
        if self.cur_game:
            self.store.set("last_game", self.cur_game)
        if hasattr(self, "home"):
            self.home.refresh()

    # ---- lists ----------------------------------------------------------------------------------------
    def refresh(self):
        self.installed = installed_games()
        cfgs = list_configs(self.installed)
        self.game_box["values"] = cfgs
        if self.game.get() not in cfgs and cfgs:
            self.game.set(next((c for c in cfgs if "Airstriker" in c), cfgs[0]))
            self.on_game_change(save_previous=False)
        runs = list_runs()
        self.run_box["values"] = runs
        if self.run.get() not in runs:
            self.run.set(runs[0] if runs else "")
        self.resume_box["values"] = [NEW_RUN, *runs]
        if self.resume_run.get() not in runs:
            self.resume_run.set(NEW_RUN)
        self._fill_ckpts(self.run, self.play_ckpt)
        self._fill_ckpts(self.resume_run, self.resume_ckpt)
        self.refresh_states()
        if hasattr(self, "home"):
            self.home.refresh()

    def select_game(self, name: str):
        """Select `name` in the game list (refreshing it first), loading its remembered settings."""
        self.refresh()
        if name in _values(self.game_box):
            if self.cur_game and self.cur_game != name:
                self.remember()
            self.game.set(name)
            self.on_game_change(save_previous=False)

    def refresh_states(self):
        from src.config import RUNS_DIR
        for box, var, game in ((self.state_box, self.state, config_game(self.game.get()) if self.game.get() else None),
                               (self.play_state_box, self.play_state,
                                config_game(RUNS_DIR / self.run.get() / "config.json") if self.run.get() else None)):
            vals = state_choices(game) if game else [DEFAULT_STATE]
            box["values"] = vals
            if var.get() not in vals:
                var.set(DEFAULT_STATE)

    @staticmethod
    def _state_list(var) -> list[str]:
        return [] if var.get() in ("", DEFAULT_STATE) else [var.get()]

    # ---- running tasks ----------------------------------------------------------------------------------
    def write(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def error(self, msg: str):
        from tkinter import messagebox
        messagebox.showerror("RetroMLG", msg, parent=self.root)

    def start(self, name: str, *args: str, stop_file: Path | None = None, on_run_dir=None, on_line=None,
              on_exit=None, threads=None):
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        from src.config import REPO_ROOT
        if threads:
            env.update(OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        # cwd: `python -m src.app` children must find the src package wherever the launcher was started from
        p = subprocess.Popen(child_cmd(*args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, text=True, errors="replace", creationflags=flags, env=env,
                             cwd=REPO_ROOT)
        self.procs.append((name, p, stop_file))
        self.home.activity.configure(text=name)
        self.home.details.configure(text="Starting..." if stop_file else "Running")
        self.home.stop.configure(state="normal", text="Save and stop" if stop_file and len(self.procs) == 1 else "Stop all")
        self.write(f"\n--- {name} started ---\n")
        threading.Thread(target=self._pump, args=(name, p, on_run_dir, on_line, on_exit), daemon=True).start()
        return p

    def _pump(self, name, p, on_run_dir=None, on_line=None, on_exit=None):
        """Reader thread: hands each output line to the Tk thread through self.ui_queue (Tk isn't thread-safe)."""
        import collections
        call = self.ui_queue.put
        tail: collections.deque = collections.deque(maxlen=80)  # what a failure popup explains
        for line in p.stdout:
            tail.append(line)
            if on_line and on_line(line) is False:
                continue  # consumed (not shown)
            call((self.write, line))
            if on_run_dir and line.startswith("run dir: "):
                call((on_run_dir, Path(line[len("run dir: "):].strip())))
                on_run_dir = None
        code = p.wait()
        stopped = p.pid in self.stopping
        call((self.write, f"--- {name} {'stopped' if stopped else 'finished'}"
                          f"{'' if code == 0 or stopped else ' with an error'} ---\n"))
        if code != 0 and not stopped:
            call((self.task_failed, name, "".join(tail)))
        call((self._task_finished,))
        call((self.refresh,))
        if on_exit:
            call((on_exit, code))

    def _task_finished(self):
        if not any(p.poll() is None for _, p, _ in self.procs):
            self.home.activity.configure(text="Ready to play")
            self.home.details.configure(text="Select a game to play or train.")

    def poll(self):
        import queue
        try:
            while True:
                fn, *args = self.ui_queue.get_nowait()
                try:
                    fn(*args)
                except Exception:  # noqa: BLE001 - a callback error must not stop the log
                    import traceback
                    self.show_problem(traceback.format_exc())
        except queue.Empty:
            pass
        self.procs = [t for t in self.procs if t[1].poll() is None]
        self.status.configure(text=("Running: " + ", ".join(n for n, _, _ in self.procs)) if self.procs else "idle")
        if not self.procs:
            self.home.stop.configure(state="disabled", text="Stop all")
        self._poll_timer = self.root.after(100, self.poll)

    def build_args(self, tab: str, stop_file: Path | None = None) -> list[str]:
        """The command line a tab's main button runs. Raises ValueError with a readable message."""
        from src.config import RUNS_DIR
        from src.ui import options
        settings = self.forms[tab].values()
        if tab == "train":
            resume = None if self.resume_run.get() in ("", NEW_RUN) else RUNS_DIR / self.resume_run.get()
            return options.train_args(settings, self.game.get(), self._state_list(self.state), resume=resume,
                                      checkpoint=self._ckpt_value(self.resume_ckpt), stop_file=stop_file)
        if tab == "watch":
            return options.watch_args(settings, RUNS_DIR / self.run.get() if self.run.get() else "",
                                      self._ckpt_value(self.play_ckpt), self._state_list(self.play_state))
        return options.play_args(settings, self.game.get(), self._state_list(self.state))

    def show_command(self, tab: str):
        from src.ui.options import command_line
        from src.ui.widgets import text_window
        try:
            cmd = command_line(self.build_args(tab))
        except ValueError as e:
            self.error(str(e))
            return
        text_window(self.root, "Command", "You never need this: it's what the button runs, in case you want to "
                    "script it or share your exact settings.\n\n" + cmd)

    def train(self):
        from src.config import RUNS_DIR
        try:
            settings = self.forms["train"].values()
        except ValueError as e:
            self.error(str(e))
            return
        self.remember()
        resume = None if self.resume_run.get() in ("", NEW_RUN) else RUNS_DIR / self.resume_run.get()
        self.launch_training(self.resume_run.get() if resume else self.game.get(), settings, resume, simple=False)

    def launch_training(self, title, settings, resume, simple=True, checkpoint=None):
        from src.config import load_config
        from src.runs import model_config, pick_model
        from src.ui.start_point import StartPoint
        key = self.game.get()
        if resume:
            model = checkpoint or pick_model(resume, None if simple else self._ckpt_value(self.resume_ckpt))
            cfg = model_config(model, resume)
            key = config_name_for(cfg["game"], self.game_names()) or str(resume / "config.json")
            resume = model  # pin the exact save while the user plays
        else:
            cfg = load_config(key)
        preferred = self.state.get() if not simple and config_game(self.game.get()) == cfg["game"] else None
        preferred = settings.get("start") or preferred
        token = (key, self.home.selected_run())
        def launch(states):
            self._start_training(title, settings, resume, simple, key, states)
            if simple:
                self.home.plans.pop(token, None)
        picker = StartPoint(self, cfg, key, launch, preferred, bool(resume))
        if settings.get("platformer") or cfg.get("platformer"):
            picker.enable_practice()
        return picker

    def _start_training(self, title, settings, resume, simple, key, states):
        from src.ui.options import train_args
        if simple and any(stop is not None and p.poll() is None for _, p, stop in self.procs):
            self.error("Training is already running. Save and stop it before starting another session.")
            return
        stop = Path(tempfile.gettempdir()) / f"retromlg-stop-{uuid.uuid4().hex}"
        if not states:
            raise ValueError("Choose a training start first.")
        args = train_args(settings, key, states, resume=resume, stop_file=stop)
        if settings.get("platformer"):
            args.append("--platformer")
        if "goal" in settings:
            args += ["--goal", json.dumps(settings["goal"])]

        def line(text):
            if text.startswith("Checking idle,") or text.startswith("Platformer check at "):
                self.ui_queue.put((lambda t=text.strip(): self.home.details.configure(text=t),))
            if text.startswith("RETRO_STATUS "):
                stats = json.loads(text.split(" ", 1)[1])
                self.ui_queue.put((self.home.progress, title, settings.get("minutes", 0), stats))
                return False
            return True

        def done(code):
            completed = self.home.active_run
            if code == 0 and completed in self.home.runs:
                self.home.history.current(self.home.runs.index(completed))
            self.home.chart.pack_forget()
            self.home.timeline.delete("all")
            self.system.performance.speed = None
            self.home.active_run = None
            self.home.busy = any(s and p.poll() is None for _, p, s in self.procs)
            self.home.update_actions()
            self.home.activity.configure(text="Training saved" if code == 0 else "Training interrupted")
            self.home.details.configure(text="Choose Watch AI to see the result." if code == 0 else "See Advanced for details.")
            stop.unlink(missing_ok=True)

        def started(path):
            self.home.active_run = path
            self.home.chart.pack(side="right", padx=8)
            if settings.get("live_graphs"):
                self.open_graphs(path)

        threads = min(settings["n_envs"], max(1, (os.cpu_count() or 1) // 2)) if simple else None
        self.start(f"Training {title}", *args, stop_file=stop, on_line=line, on_exit=done, threads=threads,
                   on_run_dir=started)
        self.home.busy = True
        if settings.get("platformer"):
            self.home.activity.configure(text="Checking platformer rewards…")
            self.home.details.configure(text="Comparing idle play, random moves, running and jumping.")
        self.home.update_actions()

    def open_graphs(self, run: Path):
        from src.tools.graphs import GraphWindow
        try:
            run = Path(run).resolve()
            old = self.charts.get(run)
            if old and old.alive:
                old.win.deiconify()
                old.win.lift()
                return old
            graph = GraphWindow(run, master=self.root)
            self.charts[run] = graph
            graph.win.bind("<Destroy>", lambda e: self.charts.pop(run, None) if e.widget == graph.win else None,
                           add="+")
            return graph
        except Exception as e:  # noqa: BLE001 - never let a graph window take the launcher down
            self.write(f"could not open graphs: {e}\n")

    def graphs(self):
        from src.config import RUNS_DIR
        if self.run.get():
            self.open_graphs(RUNS_DIR / self.run.get())
        else:
            self.error("No trained runs yet.")

    def play(self):
        try:
            args = self.build_args("watch")
        except ValueError as e:
            self.error(str(e))
            return
        self.remember()
        ckpt = self._ckpt_value(self.play_ckpt) or "latest"
        self.start(f"watch {self.run.get()} @ {ckpt}", *args)

    def manual(self, inspect: bool | None = None, on_exit=None, game: str | None = None, extra: tuple = ()):
        """Play yourself. `game` (default: the selected one) lets the editor/wizard open their own game. `extra`:
        more arguments (the reward finder adds --record-trace)."""
        from src.ui import options
        try:
            if game and game != self.game.get():
                args = options.play_args(self.forms["play"].values(), game)
            else:
                game, args = self.game.get(), self.build_args("play")
        except ValueError as e:
            self.error(str(e))
            return
        if inspect and "--inspect" not in args:
            args.append("--inspect")
        args += list(extra)
        self.remember()
        return self.start(f"play {game}", *args, on_exit=on_exit)

    def open_states(self):
        from src.config import STATES_DIR
        game = config_game(self.game.get()) if self.game.get() else None
        STATES_DIR.mkdir(exist_ok=True)
        self.open_folder(STATES_DIR / game if game else STATES_DIR)

    # ---- ROM import -------------------------------------------------------------------------------------
    def add_roms(self):
        from tkinter import filedialog

        from src.config import ROMS_DIR
        ROMS_DIR.mkdir(exist_ok=True)
        files = filedialog.askopenfilenames(title="Pick your ROM files (hold Ctrl to pick several)",
                                            initialdir=ROMS_DIR, filetypes=ROM_FILETYPES, parent=self.root)
        if files:
            self.import_paths(list(files))

    def import_paths(self, paths: list[str], on_done=None):
        """Import ROM files/folders in a child process, then select the (first) new game."""
        found: list[str] = []
        custom: list[tuple[str, str | None]] = []  # (game, similar known game) added as custom games
        log: list[str] = []

        def line(text):
            log.append(text)
            if text.startswith("IMPORTED_GAME "):
                found.append(text.split(" ", 1)[1].strip())
                return False
            if text.startswith("CUSTOM_GAME "):
                game, _, similar = text.split(" ", 1)[1].strip().partition("|")
                custom.append((game, similar or None))
                return False
            return True

        def done(code):
            if found:
                self.select_game(config_name_for(found[0], list(_values(self.game_box))) or self.game.get())
                self.write(f"Added: {', '.join(dict.fromkeys(found))}\n")
                if custom:
                    from src.ui.custom_game import CustomGameDialog
                    game, similar = custom[0]
                    self.select_game(config_name_for(game, list(_values(self.game_box))) or self.game.get())
                    CustomGameDialog(self, game, similar)
            elif code == 0:
                from src.ui.errors import Problem
                self.show_problem(problem=Problem(
                    "No games found in those files",
                    "None of the files could be added as a game, so nothing changed.",
                    "Pick ROM files of a console RetroMLG supports (NES, SNES, Genesis, Game Boy, GBA, Master System, "
                    "Game Gear, PC Engine, Atari 2600); a .zip with the ROM inside is fine. Click 'Show details' to "
                    "see the reason for each file, then try another copy.",
                    "add_roms", "".join(log)))
            if on_done:
                on_done(found)

        self.start("add ROMs", "import", *paths, on_line=line, on_exit=done)

    # ---- editors ------------------------------------------------------------------------------------------
    def open_reward_editor(self, on_saved=None):
        from src.ui.reward_editor import RewardEditor
        if not self.game.get():
            self.error("Pick a game first.")
            return None
        return RewardEditor(self, self.game.get(), on_saved=on_saved)

    def open_reward_finder(self, game: str | None = None, on_saved=None):
        from src.ui.reward_finder import RewardFinder
        game = game or self.game.get()
        if not game:
            self.error("Pick a game first.")
            return None
        return RewardFinder(self, game, on_saved=on_saved)

    def open_wizard(self):
        from src.ui.wizard import NewGameWizard
        return NewGameWizard(self)

    # ---- errors, help, welcome --------------------------------------------------------------------------
    def task_failed(self, name: str, output: str):
        """A task (training, watching, playing, importing) ended with an error: explain it in a popup."""
        self.show_problem(output, task=name)

    def show_problem(self, text: str = "", task: str = "", problem=None):
        """Friendly popup for an error text/traceback (or a ready-made Problem), with a fix tip and button."""
        from src.ui.errors import ErrorDialog, explain
        problem = problem or explain(text, task)
        old = self.popups.get(problem.title)
        try:
            if old is not None and old.win.winfo_exists():
                old.win.lift()
                return old
        except Exception:  # noqa: BLE001
            pass
        actions = {"add_roms": self.add_roms, "wizard": self.open_wizard, "edit_rewards": self.open_reward_editor,
                   "refresh": self.refresh, "runs": self.open_runs}
        dlg = self.popups[problem.title] = ErrorDialog(self.root, problem, actions)
        self.write(f"Problem: {problem.title}. {problem.fix}\n")
        return dlg

    def _on_tk_error(self, exc, val, tb):
        import traceback
        text = "".join(traceback.format_exception(exc, val, tb))
        print(text, file=sys.stderr)
        try:
            self.show_problem(text)
        except Exception:  # noqa: BLE001 - last resort: the log
            self.write(text)

    def open_help(self, tab: int = 0):
        from src.ui.help import HelpWindow
        try:
            if self.help_win is not None and self.help_win.win.winfo_exists():
                self.help_win.nb.select(tab)
                self.help_win.win.lift()
                return self.help_win
        except Exception:  # noqa: BLE001
            pass
        self.help_win = HelpWindow(self.root, on_welcome=self.show_welcome, on_open_runs=self.open_runs, tab=tab)
        return self.help_win

    def show_welcome(self):
        from src.ui.welcome import WelcomeWindow
        return WelcomeWindow(self)

    def maybe_welcome(self):
        """First start (or 'show every time' ticked): open the welcome screen."""
        if not self.store.get("welcome_seen"):
            return self.show_welcome()
        return None

    def game_names(self) -> list[str]:
        return _values(self.game_box)

    def open_runs(self):
        from src.config import RUNS_DIR
        self.open_folder(RUNS_DIR)

    # ---- misc -------------------------------------------------------------------------------------------
    def stop_all(self):
        for name, p, stop in self.procs:
            self.stopping.add(p.pid)
            if stop is not None:
                stop.touch()  # training saves its model, then exits
                self.write(f"stopping {name} (saving model)...\n")
            else:
                p.terminate()

    @staticmethod
    def open_folder(path: Path):
        path.mkdir(exist_ok=True)
        if sys.platform == "win32":
            os.startfile(path)  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])

    def on_close(self):
        if self.procs:
            from tkinter import messagebox
            if not messagebox.askyesno("RetroMLG", "Tasks are still running. Stop them and quit?"):
                return
            self.stop_all()
            self.home.activity.configure(text="Finishing tasks before closing...")
            self.root.protocol("WM_DELETE_WINDOW", lambda: None)
            self._finish_close()
            return
        self.remember()
        self.root.destroy()

    def _finish_close(self):
        if any(p.poll() is None for _, p, _ in self.procs):
            self.root.after(150, self._finish_close)
        else:
            self.remember()
            self.root.destroy()

    def mainloop(self):
        self.root.mainloop()


def _ensure_streams():
    # A windowed exe started without a console has no stdout/stderr; print() would fail.
    if sys.stdout is None or sys.stderr is None:
        from src.config import REPO_ROOT
        f = open(REPO_ROOT / "retromlg.log", "a", buffering=1, encoding="utf-8")
        sys.stdout = sys.stdout or f
        sys.stderr = sys.stderr or f


def main(argv: list[str] | None = None) -> None:
    _ensure_streams()
    if os.environ.get("RETROMLG_HANG_DUMP"):  # debugging aid: dump all stacks and exit if still running
        import faulthandler
        faulthandler.dump_traceback_later(int(os.environ["RETROMLG_HANG_DUMP"]), exit=True)
    multiprocessing.freeze_support()  # SubprocVecEnv workers re-launch the exe and stop here
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in COMMANDS:
        try:
            run_command(argv[0], argv[1:])
        except SystemExit:
            raise
        except BaseException:
            # Print instead of letting the windowed exe pop up a blocking error dialog.
            import traceback
            traceback.print_exc()
            sys.exit(1)
    elif argv and argv[0] in ("-h", "--help"):
        print(__doc__)
    elif argv and argv[0] in ("-V", "--version"):
        from src.version import version_string
        print(f"RetroMLG {version_string()}")
    else:
        # Files dropped onto RetroMLG.exe arrive as arguments: open the launcher and add them as ROMs.
        drops = [str(Path(a).resolve()) for a in argv if Path(a).exists()]
        try:
            app = Launcher(import_on_start=drops or None)
        except Exception:  # noqa: BLE001 - say what's wrong in a window, not a silent exit
            import traceback
            text = traceback.format_exc()
            print(text, file=sys.stderr)
            _startup_error(text)
            sys.exit(1)
        if app.store.get("welcome_seen") is False:
            app.root.after(400, app.maybe_welcome)
        app.mainloop()


def _startup_error(text: str) -> None:
    """The launcher couldn't open: show the friendly explanation in a plain window if Tk works at all."""
    try:
        import tkinter as tk

        from src.ui.errors import ErrorDialog, explain
        root = tk.Tk()
        root.withdraw()
        dlg = ErrorDialog(root, explain(text, "the launcher"), transient=False)
        dlg.win.protocol("WM_DELETE_WINDOW", root.destroy)
        dlg.win.bind("<Destroy>", lambda e: root.destroy() if e.widget is dlg.win else None)
        root.mainloop()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
