"""Beginner launcher and live system strip. Uses the same commands as Advanced."""
from __future__ import annotations

import re
import tkinter as tk
import time

from src.ui.performance import Performance
from src.ui.saves import SaveManager, label as save_label
from tkinter import ttk

from src.config import load_config
from src.hardware import Monitor, players
from src.runs import list_models
from src.ui import options, theme
from src.ui.widgets import tip

DURATIONS = {"10 minutes": 10, "30 minutes": 30, "1 hour": 60, "Overnight (8 hours)": 480, "Until stopped": 0}
MODES = {"Light": "Leave more room for other apps", "Balanced": "Recommended for everyday use",
         "Maximum": "Use more of your computer"}
CONSOLES = {"nes": "NES", "snes": "SNES", "genesis": "Genesis", "gameboy": "Game Boy", "gba": "GBA"}


def display_name(game):
    title = game.rsplit("-v", 1)[0].rsplit("-", 1)[0].replace("_", " ")
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", title)


def quick_settings(mode, duration, live):
    count = players(mode)
    return dict(n_envs=count, minutes=DURATIONS[duration], timesteps=10**12, watch=live,
                view="spotlight" if count > 1 else "grid", watch_fps=15 if mode == "Light" else 30,
                record="off" if mode == "Light" else "mp4", checkpoint_every=100000,
                n_steps=256 if mode == "Light" else 512)


class SystemBar:
    def __init__(self, app):
        self.app = app
        self.frame = ttk.Frame(app.root, style="Header.TFrame", padding=(16, 9))
        self.frame.pack(fill="x")
        self.performance = Performance(app)
        self.switch = ttk.Button(self.frame, command=app.toggle_mode)
        self.switch.pack(side="right", padx=(14, 0))
        ttk.Button(self.frame, text="Performance", command=self.performance.show,
                   style="Header.TButton").pack(side="right")
        self.meters = []
        for key in ("CPU", "RAM", "GPU", "VRAM"):
            cell = ttk.Frame(self.frame, style="Header.TFrame")
            cell.pack(side="left", fill="x", expand=True, padx=(0, 12))
            label = ttk.Label(cell, text=key + "   ...", style="Header.TLabel")
            label.pack(anchor="w")
            bar = tk.Canvas(cell, height=4, width=100, highlightthickness=0)
            bar.pack(fill="x", pady=(4, 0))
            for widget in (bar, label):
                widget.configure(cursor="hand2")
                widget.bind("<Button-1>", lambda e: self.performance.show())
            self.meters.append((label, bar))
        self.monitor = Monitor()
        self.frame.bind("<Destroy>", self.close)
        self.draw()

    def close(self, event):
        self.monitor.stop.set()
        self.frame.after_cancel(self.timer)

    def draw(self):
        sample, th = self.monitor.sample, self.app.theme
        for i, (label, bar) in enumerate(self.meters):
            bar.configure(bg=th.border)
            if not sample:
                continue
            name, reading, value = sample.meters()[i]
            hot = value is not None and value >= 90
            label.configure(text=f"{name}   {reading}", foreground=th.warn if hot else th.header_fg if th.name == "console" else th.fg)
            bar.delete("all")
            if value:
                bar.create_rectangle(0, 0, bar.winfo_width() * min(100, value) / 100, 4, width=0,
                                     fill=th.warn if hot else (th.link, th.accent, th.ok, th.header_fg)[i])
        if sample:
            self.performance.record(sample)
            self.app.home.device.configure(text=f"System usage   /   {sample.gpu.name}")
        self.timer = self.frame.after(1000, self.draw)


def landscape(canvas):
    """A small original pixel sunset over a perspective grid."""
    w, h = canvas.winfo_width(), canvas.winfo_height()
    canvas.delete("all")
    if w < 10:
        return
    x, y = int(w * .76), int(h * .5)
    horizon = int(h * .75)
    def rect(left, top, right, bottom, color):
        canvas.create_rectangle(left, top, right, bottom, width=0, fill=color)

    for i in range(24):
        rect(0, i*4, w, i*4+4, f"#{22+i*3:02x}{15+i//2:02x}{52+i*2:02x}")
    for i in range(46):
        px, py = (i*137+41) % w, (i*31+7) % 69
        rect(px, py, px+2, py+2, "#b7adff")
        if i % 9 == 0:
            rect(px-2, py, px+4, py+1, "#ffe3fd")
            rect(px, py-2, px+1, py+4, "#ffe3fd")
    for i in range(-42, 36, 2):
        if i > -3 and i % 8 == 0:
            continue
        dx = int((42 ** 2 - i ** 2) ** .5)
        rect(x-dx, y+i, x+dx, y+i+2, f"#ff{224-(i+42)*2:02x}{96+(i+42)//2:02x}")
    for i in range(0, w, 4):
        ridge = max(0, 40 - abs(i - w*.52)*.58, 49 - abs(i - w*.96)*.68)
        top = int(horizon - ridge - (i*13 % 7))
        rect(i, top, i+4, horizon, "#7248ab")
        rect(i, top+3, i+4, horizon, "#42257c")
    for i in range(0, w, 10):
        height = i * 17 % 23 + 7
        top = horizon - height
        rect(i, top, i+10, horizon, "#1d1247")
        for j in range(top+3, horizon-1, 5):
            if (j+i) % 4:
                rect(i+3, j, i+5, j+2, "#ad6dee" if i % 3 else "#62c9ee")
    for i in range(-36, 37):
        canvas.create_line(x+i*17, horizon, x+i*48, h, fill="#57328f")
    for d in (4, 10, 19, 31):
        rect(0, horizon+d, w, horizon+d+1, "#713bae")
    rect(0, horizon, w, horizon+2, "#ff4893")
    # Keep game names legible against the skyline.
    rect(0, 0, w*.38, h, "#171133")
    for i in range(28):
        for j in range(0, h, 4):
            if (j*11 + i*3) % 29 > i:
                rect(w*.38+i*4, j, w*.38+i*4+4, j+4, "#171133")


class Home:
    def __init__(self, app):
        self.app = app
        self.active_run = None
        self.frame = frame = ttk.Frame(app.root, padding=(20, 12))
        top = ttk.Frame(frame)
        top.pack(fill="x")
        ttk.Label(top, text="RetroMLG", style="Title.TLabel", font=theme.heading_font(16)).pack(side="left")
        ttk.Button(top, text="Help", command=app.open_help).pack(side="right")
        ttk.Button(top, text="+ Add game", command=app.add_roms).pack(side="right", padx=8)
        ttk.Button(top, text="Setup wizard", command=app.open_wizard, style="Link.TButton").pack(side="right", padx=8)

        body = ttk.Frame(frame)
        body.pack(fill="both", expand=True, pady=(14, 8))
        left = ttk.Frame(body, width=190)
        left.pack(side="left", fill="y", padx=(0, 18))
        ttk.Label(left, text="MY GAMES", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
        self.games = tk.Listbox(left, width=23, height=9, relief="flat", highlightthickness=0, exportselection=False,
                                activestyle="none", font=("Segoe UI", 11))
        self.games.pack(fill="both", expand=True)
        self.games.bind("<Double-Button-1>", lambda e: self.play.invoke())
        self.games.bind("<<ListboxSelect>>", self.choose)
        ttk.Label(left, text="Drop a ROM or ZIP here\nto add a game.", style="Muted.TLabel").pack(anchor="w", pady=8)
        ttk.Button(left, text="Refresh library", command=app.refresh).pack(fill="x")

        right = ttk.Frame(body)
        right.pack(side="left", expand=True, fill="both")
        banner = tk.Canvas(right, bg="#14102f", height=128, width=390, highlightthickness=0)
        banner.pack(fill="x")
        banner.bind("<Configure>", lambda e: self.paint(banner))
        self.banner = banner
        actions = ttk.Frame(right)
        actions.pack(fill="x", pady=(10, 12))
        self.play = ttk.Button(actions, text="Play game", command=self.manual)
        self.play.pack(side="left")
        tip(self.play, "Arrows move, Z and X use the main buttons, Enter starts. Press Esc to exit.")
        self.watch = ttk.Button(actions, text="Watch AI", command=self.replay)
        self.watch.pack(side="left", padx=8)
        self.graph = ttk.Button(actions, text="Progress", command=lambda: app.open_graphs(self.selected_run()))
        self.graph.pack(side="left")
        self.ghosts = ttk.Button(actions, text="Ghost View", command=self.show_ghosts)
        self.ghosts.pack(side="left", padx=7)
        tip(self.ghosts, "Compare up to ten attempts from one starting point. Press G during training for live ghosts.")
        self.goals_button = ttk.Button(actions, text="AI goals", command=self.goals)
        self.goals_button.pack(side="right")
        self.platform_button = ttk.Button(actions, text="Platformer", command=self.platformer)
        tip(self.platform_button, "Start a separate AI for rightward progress. Choose your primary save and optional practice saves.")
        ttk.Separator(right).pack(fill="x")
        ttk.Label(right, text="Train your AI", font=theme.heading_font(12)).pack(anchor="w", pady=(12, 6))
        saved = ttk.Frame(right)
        saved.pack(fill="x")
        self.history = ttk.Combobox(saved, state="readonly", width=31)
        self.history.pack(side="left", fill="x", expand=True)
        self.manage = ttk.Button(saved, text="Manage saves", command=lambda: SaveManager(self))
        self.manage.pack(side="right", padx=(8, 0))
        self.history.bind("<<ComboboxSelected>>", lambda e: self.update_actions())
        settings = ttk.Frame(right)
        settings.pack(fill="x", pady=(10, 3))
        self.mode, self.duration = tk.StringVar(), tk.StringVar()
        for index, (label, var, values, default) in enumerate((
                ("Computer usage", self.mode, MODES, "Balanced"), ("Duration", self.duration, DURATIONS, "10 minutes"))):
            settings.columnconfigure(index, weight=1, uniform="choices")
            ttk.Label(settings, text=label, style="Muted.TLabel").grid(row=0, column=index, sticky="w")
            box = ttk.Combobox(settings, state="readonly", width=14, values=list(values), textvariable=var)
            box.grid(row=1, column=index, sticky="ew", padx=(0, 8 if not index else 0))
            value = app.store.get("simple_" + str(index), default)
            var.set(value if value in values else default)
            box.bind("<<ComboboxSelected>>", lambda e: self.describe())
        choices = ttk.Frame(right)
        choices.pack(fill="x", pady=(4, 0))
        self.training = ttk.Combobox(choices, state="readonly", width=22,
                                     values=["Standard", "Smooth viewing", "Continuous (beta)"])
        self.training.current(app.store.get("training_mode", 0))
        self.training.pack(side="left")
        tip(self.training, "Standard pauses to learn. Smooth delays the display. Continuous learns in the background.")
        self.device_choice = ttk.Combobox(choices, state="readonly", width=15, values=["Auto device", "CPU", "NVIDIA CUDA"])
        self.device_choice.current(app.store.get("compute", 0))
        self.device_choice.pack(side="left", padx=8)
        tip(self.device_choice, "Auto uses CUDA in the NVIDIA edition when supported. The CPU edition runs on CPU.")
        self.hint = ttk.Label(right, style="Muted.TLabel")
        self.hint.pack(anchor="w", pady=(3, 8))
        self.live = tk.BooleanVar(value=True)
        row = ttk.Frame(right)
        row.pack(fill="x")
        self.train = ttk.Button(row, text="Choose start", style="Accent.TButton", command=self.begin)
        self.train.pack(side="left")
        tip(self.train, "Choose a save state or play to your starting point before training.")
        ttk.Checkbutton(row, text="Watch it learn", variable=self.live).pack(side="left", padx=10)
        self.description = ttk.Label(right, style="Muted.TLabel", wraplength=540)
        self.description.pack(anchor="w", pady=(10, 0))

        foot = ttk.Frame(frame, style="Header.TFrame", padding=(12, 9))
        foot.pack(fill="x")
        self.stop = ttk.Button(foot, text="Stop all", command=app.stop_all, state="disabled")
        self.stop.pack(side="right")
        tip(self.stop, "Stop all running tasks and save training progress.")
        self.chart = ttk.Button(foot, text="Live progress", command=lambda: app.open_graphs(self.active_run))
        self.activity = ttk.Label(foot, style="Header.TLabel", text="Ready to play")
        self.activity.pack(anchor="w")
        self.details = ttk.Label(foot, style="HeaderMuted.TLabel", text="Choose a game to play or train.")
        self.details.pack(anchor="w")
        self.timeline = tk.Canvas(frame, height=4, highlightthickness=0, bg=app.theme.border)
        self.timeline.pack(fill="x")
        self.device = ttk.Label(frame, style="Muted.TLabel", text="Reading system usage...")
        self.device.pack(anchor="w", pady=(6, 0))
        self.title = self.console = ""
        self.keys, self.runs = [], []
        self.library_key = None
        self.busy = False
        self.plans = {}
        self.describe()

    def paint(self, canvas):
        landscape(canvas)
        canvas.create_text(18, 24, text=self.console.upper(), fill="#5de5eb", anchor="w", font=("Consolas", 10, "bold"))
        canvas.create_text(16, 57, text=self.title, fill="white", anchor="w", width=max(1, int(canvas.winfo_width()*.56)),
                           font=("Segoe UI", 20 if len(self.title) < 22 else 12, "bold"))
        caption = f"{len(self.runs)} saved AI" + ("s" if len(self.runs) != 1 else "") if self.runs else "Ready to play"
        canvas.create_text(18, 103, text=caption, fill="#ffe38c", anchor="w", font=("Segoe UI", 10, "bold"))

    def choose(self, event):
        selected = self.games.curselection()
        if selected and self.app.game.get() != self.keys[selected[0]]:
            self.app.game.set(self.keys[selected[0]])
            self.app.on_game_change()

    def describe(self):
        mode = self.mode.get()
        n = players(mode)
        self.hint.configure(text=f"{n} AI player{'s' if n != 1 else ''}   /   {MODES[mode]}")

    def refresh(self):
        from src.app import config_game
        from src.config import RUNS_DIR
        th = self.app.theme
        self.games.configure(bg=th.field, fg=th.fg, selectbackground=th.accent, selectforeground=th.accent_fg)
        self.games.delete(0, "end")
        old_run = self.selected_run()
        self.keys = []
        for key in self.app.game_names():
            game = config_game(key)
            if game and game in self.app.installed:
                self.keys.append(key)
                self.games.insert("end", "  " + display_name(game))
        key = self.app.game.get()
        available = key in self.keys
        self.title, self.console = "Add a game", "Library"
        self.runs, labels = [], []
        if available:
            self.games.selection_set(self.keys.index(key))
            self.games.see(self.keys.index(key))
            cfg = load_config(key)
            self.title = display_name(cfg["game"])
            self.console = CONSOLES.get(cfg["console"], cfg["console"])
            pins = self.app.store.get("pins", [])
            for name in sorted(self.app.run_box["values"], key=lambda n: (RUNS_DIR / n).as_posix() not in pins):
                path = RUNS_DIR / name
                if config_game(path / "config.json") != cfg["game"]:
                    continue
                models = list_models(path)
                if not models:
                    continue
                self.runs.append(path)
                prefix = "★  " if path.as_posix() in pins else ""
                labels.append(f"{prefix}{save_label(self.app.store, path)}   /   {models[0].steps:,} steps")
            goal = "Uses the game's reward rules." if cfg["reward"]["rules"] else "Learns by exploring new screens."
            self.description.configure(text=goal + "  Space pauses. Esc hides the view.")
        else:
            self.description.configure(text="Add a game file to get started.")
        self.history.configure(values=labels + ["Start a new AI"])
        index = self.runs.index(old_run) if old_run in self.runs else 0
        if key == self.library_key and old_run is None:
            index = len(self.runs)
        from src.rewards.platformer import supported
        self.platform_button.pack_forget()
        if key in self.keys and (supported(cfg["game"]) or (cfg.get("tracking", {}).get("x")
                                and "lives" in cfg["ram"]["vars"] and cfg["console"].lower() in ("nes", "snes", "gameboy", "gba"))):
            self.platform_button.pack(side="right", padx=4)
        self.library_key = key
        self.history.current(index)
        self.manage.configure(state="normal" if self.runs else "disabled")
        self.paint(self.banner)
        self.update_actions()

    def selected_run(self):
        i = self.history.current()
        return self.runs[i] if 0 <= i < len(self.runs) else None

    def update_actions(self):
        available = self.app.game.get() in self.keys
        run = self.selected_run()
        if run:
            self.description.configure(text="Continues with saved goals. Space pauses. Esc hides the view.")
        elif self.runs:
            self.description.configure(text="Starts a separate AI and keeps your previous saves.")
        plan = self.plans.get((self.app.game.get(), run))
        if plan:
            from src.rewards.goals import describe
            note = describe(plan["goal"]) if plan["goal"] else dict(game="Game settings", off="Scoring rules",
                    only="Exploration", mix="Scoring and exploration")[plan["curiosity"]]
            self.description.configure(text=f"Next session   /   {note}")
        self.platform_button.configure(state="disabled" if self.busy else "normal")
        platform = False
        if run and (run / "config.json").is_file():
            platform = load_config(run / "config.json").get("platformer")
        if platform:
            self.description.configure(text="Platformer   /   Reward new ground. Retry on death or after 5 seconds stuck.")
        self.goals_button.configure(state="normal" if available and not platform else "disabled")
        self.play.configure(state="normal" if available else "disabled")
        self.train.configure(text="Continue AI…" if run else "Train new AI…",
                             state="normal" if available and not self.busy else "disabled")
        for button in (self.watch, self.graph, self.ghosts):
            button.configure(state="normal" if run else "disabled")

    def manual(self):
        self.app.start("Play " + self.title, *options.play_args({}, self.app.game.get()))

    def replay(self):
        self.app.start("Watch " + self.title, *options.watch_args({}, str(self.selected_run())))

    def show_ghosts(self):
        import json
        from pathlib import Path
        from tkinter import messagebox
        run = self.selected_run()
        files = sorted((run / "ghosts").glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            messagebox.showinfo("Ghost View", "Train until at least one attempt and batch finish. "
                                "Older videos have no input history. Use Smart Scan first to track movement.",
                                parent=self.app.root)
            return
        def launch(file):
            self.app.start("Ghost View", "ghosts", "--file", str(file))
        if len(files) == 1:
            return launch(files[0])
        from src.rewards.goals import describe
        win = tk.Toplevel(self.app.root)
        win.title("Ghost View")
        ttk.Label(win, text="Choose a starting point and goal").pack(padx=16, pady=12)
        for file in files:
            data = json.loads(file.read_text(encoding="utf8"))
            cfg = data["cfg"]
            goal = describe(cfg["goal"]) if cfg.get("goal") else "Game scoring"
            label = f"{Path(cfg.get('state') or 'Default').stem}   /   {goal}   /   {data['count']} attempts"
            ttk.Button(win, text=label, command=lambda f=file: (win.destroy(), launch(f))).pack(fill="x", padx=14, pady=4)

    def goals(self):
        from src.ui.goals import GoalStudio
        return GoalStudio(self).win

    def platformer(self):
        settings = quick_settings(self.mode.get(), self.duration.get(), self.live.get())
        settings.update(platformer=True, n_steps=256,
                        training_mode=("standard", "smooth", "continuous")[self.training.current()],
                        device=("auto", "cpu", "cuda")[self.device_choice.current()])
        return self.app.launch_training(self.title, settings, None)

    def begin(self, checkpoint=None):
        settings = quick_settings(self.mode.get(), self.duration.get(), self.live.get())
        mode, device = self.training.current(), self.device_choice.current()
        settings["training_mode"] = ("standard", "smooth", "continuous")[mode]
        settings["device"] = ("auto", "cpu", "cuda")[device]
        self.app.store.set("training_mode", mode)
        self.app.store.set("compute", device)
        settings.update(self.plans.get((self.app.game.get(), self.selected_run()), {}))
        if self.selected_run():
            settings.pop("n_steps")
        self.app.store.set("simple_0", self.mode.get())
        self.app.store.set("simple_1", self.duration.get())
        self.app.remember()
        return self.app.launch_training(self.title, settings, self.selected_run(), checkpoint=checkpoint)

    def progress(self, name, minutes, stats):
        steps, elapsed, speed, attempts, best, updates, fill = stats
        self.app.system.performance.speed = (time.monotonic(), speed)
        self.timeline.delete("all")
        if minutes:
            width = self.timeline.winfo_width() * min(1, elapsed / (minutes * 60))
            self.timeline.create_rectangle(0, 0, width, 4, fill=self.app.theme.link, width=0)
        secs = max(0, minutes * 60 - elapsed) if minutes else elapsed
        timer = f"{secs // 3600:02}:{secs // 60 % 60:02}:{secs % 60:02} " + ("left" if minutes else "elapsed")
        self.activity.configure(text=f"{name}    /    {steps:,} steps    /    {timer}")
        high = "—" if best is None else f"{best:,.1f}"
        self.details.configure(text=f"{speed:,} steps/sec     {attempts:,} attempts     Best {high}     Model {updates}     Batch {fill:.0%}")
