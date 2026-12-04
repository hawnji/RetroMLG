"""RetroMLG launcher: one entry point for the packaged exe and for `python -m src.app`.

    RetroMLG.exe                       open the launcher window
    RetroMLG.exe train --config ...    same flags as python -m src.agents.train
    RetroMLG.exe play|manual|import|graphs ...
    RetroMLG.exe video-test [dir]      check the bundled video encoder

The window runs each task as a child process (the same exe with a sub-command), so the launcher
stays responsive, several tasks can run at once, and each task's output streams into the log pane.
"""
from __future__ import annotations

import multiprocessing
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
    "video-test": "src.tools.video",  # writes a test MP4 + GIF: checks the bundled encoder works
}
NEW_RUN = "New run"


def run_command(cmd: str, argv: list[str]) -> None:
    import importlib
    importlib.import_module(COMMANDS[cmd]).main(argv)


def child_cmd(cmd: str, *args: str) -> list[str]:
    from src.config import FROZEN
    base = [sys.executable] if FROZEN else [sys.executable, "-m", "src.app"]
    return [*base, cmd, *map(str, args)]


def list_configs() -> list[str]:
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
        [AUTO_PREFIX + g for g in installed_games() if g not in tuned]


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


VIEW_CHOICES = {
    "grid": "Grid: all instances the same size",
    "spotlight": "Spotlight: best running instance large",
    "solo": "Solo: only the best running instance",
}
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


CURIOSITY_CHOICES = {
    "auto": "Auto: only for games without a reward config (retro:...)",
    "off": "Off: game reward only",
    "mix": "Mix: game reward + exploring new screens",
    "only": "Only: exploring new screens, ignore game reward",
}
RECORD_CHOICES = {
    "mp4": "MP4 video of each new best run",
    "gif": "GIF of each new best run",
    "both": "MP4 + GIF of each new best run",
    "off": "Off",
}
RESET_CHOICES = {
    "continuous": "Continuous: each restarts as soon as it fails",
    "sync": "Sync: all play until they fail, then restart together",
}


class Launcher:
    def __init__(self):
        import tkinter as tk
        from tkinter import ttk

        from src.config import RUNS_DIR
        self.tk, self.ttk = tk, ttk
        self.procs: list[tuple[str, subprocess.Popen, Path | None]] = []
        self.root = root = tk.Tk()
        root.title("RetroMLG")
        root.minsize(620, 520)
        RUNS_DIR.mkdir(exist_ok=True)

        pad = {"padx": 6, "pady": 4}
        top = ttk.Frame(root)
        top.pack(fill="x", **pad)
        ttk.Label(top, text="Game").pack(side="left")
        self.game = tk.StringVar()
        self.game_box = ttk.Combobox(top, textvariable=self.game, state="readonly", width=40)
        self.game_box.pack(side="left", padx=6)
        self.game_box.bind("<<ComboboxSelected>>", lambda _e: self.refresh_states())
        ttk.Button(top, text="Import ROMs...", command=self.import_roms).pack(side="right")

        st = ttk.Frame(root)
        st.pack(fill="x", padx=6)
        ttk.Label(st, text="Save state").pack(side="left")
        self.state = tk.StringVar(value=DEFAULT_STATE)
        self.state_box = ttk.Combobox(st, textvariable=self.state, state="readonly", width=32)
        self.state_box.pack(side="left", padx=6)
        ttk.Label(st, text="(save states: F5 while playing yourself)").pack(side="left")

        tabs = ttk.Notebook(root)
        tabs.pack(fill="x", **pad)

        # Train
        t = ttk.Frame(tabs, padding=8)
        tabs.add(t, text="Train")
        self.n_envs = tk.IntVar(value=min(8, os.cpu_count() or 4))
        self.timesteps = tk.StringVar(value="1000000")
        self.watch = tk.BooleanVar(value=True)
        self._row(t, 0, "Parallel emulators", ttk.Spinbox(t, from_=1, to=16, textvariable=self.n_envs, width=6))
        self._row(t, 1, "Timesteps", ttk.Entry(t, textvariable=self.timesteps, width=12))
        ttk.Checkbutton(t, text="Show live view (SPACE pause, H hide, V change view)", variable=self.watch).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=2)
        self.view = tk.StringVar(value="grid")
        self.reset_mode = tk.StringVar(value="continuous")
        self._row(t, 3, "View", self._choice(t, self.view, VIEW_CHOICES))
        self._row(t, 4, "Restart", self._choice(t, self.reset_mode, RESET_CHOICES))
        self.curiosity = tk.StringVar(value="auto")
        self._row(t, 5, "Curiosity", self._choice(t, self.curiosity, CURIOSITY_CHOICES))
        self.record = tk.StringVar(value="mp4")
        self._row(t, 6, "Record best runs", self._choice(t, self.record, RECORD_CHOICES))
        self.resume_run = tk.StringVar(value=NEW_RUN)
        self.resume_box = ttk.Combobox(t, textvariable=self.resume_run, state="readonly", width=44)
        self.resume_box.bind("<<ComboboxSelected>>", lambda _e: self._fill_ckpts(self.resume_run, self.resume_ckpt))
        self._row(t, 7, "Start from", self.resume_box)
        self.resume_ckpt = self._ckpt_box(t)
        self._row(t, 8, "Checkpoint", self.resume_ckpt)
        self.live_graphs = tk.BooleanVar(value=True)
        ttk.Checkbutton(t, text="Open live graphs (reward over time)", variable=self.live_graphs).grid(
            row=9, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Button(t, text="Start training", command=self.train).grid(row=10, column=0, sticky="w", pady=6)

        # Watch
        w = ttk.Frame(tabs, padding=8)
        tabs.add(w, text="Watch agent")
        self.run = tk.StringVar()
        self.run_box = ttk.Combobox(w, textvariable=self.run, state="readonly", width=44)
        self.run_box.bind("<<ComboboxSelected>>", lambda _e: self._fill_ckpts(self.run, self.play_ckpt))
        self._row(w, 0, "Trained run", self.run_box)
        self.play_ckpt = self._ckpt_box(w)
        self.play_envs = tk.IntVar(value=1)
        self.speed = tk.StringVar(value="1")
        self._row(w, 1, "Checkpoint", self.play_ckpt)
        self._row(w, 2, "Instances", ttk.Spinbox(w, from_=1, to=16, textvariable=self.play_envs, width=6))
        self._row(w, 3, "Speed (0 = max)", ttk.Combobox(w, textvariable=self.speed, width=6,
                                                       values=["0.5", "1", "2", "4", "8", "16", "0"]))
        self.play_view = tk.StringVar(value="spotlight")
        self.play_reset = tk.StringVar(value="continuous")
        self._row(w, 4, "View", self._choice(w, self.play_view, VIEW_CHOICES))
        self._row(w, 5, "Restart", self._choice(w, self.play_reset, RESET_CHOICES))
        self.play_record = tk.StringVar(value="mp4")
        self._row(w, 6, "Record best runs", self._choice(w, self.play_record, RECORD_CHOICES))
        self.play_state = tk.StringVar(value=DEFAULT_STATE)
        self.play_state_box = ttk.Combobox(w, textvariable=self.play_state, state="readonly", width=32)
        self._row(w, 7, "Save state", self.play_state_box)
        self.run_box.bind("<<ComboboxSelected>>", lambda _e: self.refresh_states(), add="+")
        wb = ttk.Frame(w)
        wb.grid(row=8, column=0, columnspan=2, sticky="w", pady=6)
        ttk.Button(wb, text="Watch", command=self.play).pack(side="left")
        ttk.Button(wb, text="Graphs", command=self.graphs).pack(side="left", padx=6)

        # Manual
        m = ttk.Frame(tabs, padding=8)
        tabs.add(m, text="Play yourself")
        ttk.Label(m, justify="left", text=(
            "Arrows = D-pad, Z = B, X = A, Enter = START, Right Shift = SELECT\n"
            "R reset, SPACE pause, +/- speed, F1 RAM vars, ESC quit\n"
            "F5 save state, F9 load last save, F2 RAM inspector")).grid(row=0, column=0, columnspan=2, sticky="w")
        self.inspect = tk.BooleanVar(value=False)
        ttk.Checkbutton(m, text="Open RAM inspector (find addresses for reward configs)",
                        variable=self.inspect).grid(row=1, column=0, columnspan=2, sticky="w", pady=2)
        ttk.Button(m, text="Play", command=self.manual).grid(row=2, column=0, sticky="w", pady=6)
        ttk.Button(m, text="Open save states folder", command=self.open_states).grid(row=2, column=1, sticky="w")

        bar = ttk.Frame(root)
        bar.pack(fill="x", **pad)
        ttk.Button(bar, text="Stop all", command=self.stop_all).pack(side="left")
        ttk.Button(bar, text="Open runs folder", command=lambda: self.open_folder(RUNS_DIR)).pack(side="left", padx=6)
        ttk.Button(bar, text="Refresh lists", command=self.refresh).pack(side="left")
        self.status = ttk.Label(bar, text="")
        self.status.pack(side="right")

        self.log = tk.Text(root, height=14, wrap="none", state="disabled", font=("Consolas", 9))
        self.log.pack(fill="both", expand=True, **pad)

        root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.refresh()
        self.write("Pick a game and start. Your ROMs go in the roms folder, then click Import ROMs.\n")
        root.after(500, self.poll)

    def _choice(self, parent, var, choices: dict):
        """Combobox showing friendly labels for CLI values; `var` holds the CLI value."""
        shown = self.tk.StringVar(value=choices[var.get()])
        box = self.ttk.Combobox(parent, textvariable=shown, values=list(choices.values()),
                                state="readonly", width=44)
        rev = {v: k for k, v in choices.items()}
        box.bind("<<ComboboxSelected>>", lambda _e: var.set(rev[shown.get()]))
        return box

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

    def _row(self, parent, row, label, widget):
        self.ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        widget.grid(row=row, column=1, sticky="w", padx=6, pady=2)

    def refresh(self):
        cfgs = list_configs()
        self.game_box["values"] = cfgs
        if self.game.get() not in cfgs and cfgs:
            self.game.set(next((c for c in cfgs if "Airstriker" in c), cfgs[0]))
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
    def _state_args(var) -> list[str]:
        return [] if var.get() in ("", DEFAULT_STATE) else ["--state", var.get()]

    def write(self, text: str):
        self.log.configure(state="normal")
        self.log.insert("end", text)
        self.log.see("end")
        self.log.configure(state="disabled")

    def start(self, name: str, *args: str, stop_file: Path | None = None, on_run_dir=None):
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        p = subprocess.Popen(child_cmd(*args), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, text=True, errors="replace", creationflags=flags, env=env)
        self.procs.append((name, p, stop_file))
        self.write(f"\n--- {name} started ---\n")
        threading.Thread(target=self._pump, args=(name, p, on_run_dir), daemon=True).start()

    def _pump(self, name, p, on_run_dir=None):
        for line in p.stdout:
            self.root.after(0, self.write, line)
            if on_run_dir and line.startswith("run dir: "):
                self.root.after(0, on_run_dir, Path(line[len("run dir: "):].strip()))
                on_run_dir = None
        code = p.wait()
        self.root.after(0, self.write, f"--- {name} finished (exit {code}) ---\n")
        self.root.after(0, self.refresh)

    def poll(self):
        self.procs = [t for t in self.procs if t[1].poll() is None]
        self.status.configure(text=", ".join(n for n, _, _ in self.procs) or "idle")
        self.root.after(500, self.poll)

    def train(self):
        if not self.game.get():
            return
        stop = Path(tempfile.gettempdir()) / f"retromlg-stop-{os.getpid()}-{len(self.procs)}"
        stop.unlink(missing_ok=True)
        args = ["train", "--config", self.game.get(), "--n-envs", self.n_envs.get(),
                "--timesteps", self.timesteps.get().replace(",", "").replace("_", ""), "--stop-file", stop,
                "--view", self.view.get(), "--reset-mode", self.reset_mode.get(), "--record", self.record.get(),
                "--curiosity", self.curiosity.get(), *self._state_args(self.state)]
        if self.watch.get():
            args.append("--watch")
        name = f"train {self.game.get()}"
        if self.resume_run.get() != NEW_RUN:
            from src.config import RUNS_DIR
            run = RUNS_DIR / self.resume_run.get()
            del args[1:3]  # the run's own config
            args += ["--resume", run, "--checkpoint", self._ckpt_value(self.resume_ckpt) or "latest"]
            name = f"train {self.resume_run.get()} (resumed)"
        self.start(name, *args, stop_file=stop, on_run_dir=self.open_graphs if self.live_graphs.get() else None)

    def open_graphs(self, run: Path):
        from src.tools.graphs import GraphWindow
        try:
            GraphWindow(run, master=self.root)
        except Exception as e:  # noqa: BLE001 - never let a graph window take the launcher down
            self.write(f"could not open graphs: {e}\n")

    def graphs(self):
        from src.config import RUNS_DIR
        if self.run.get():
            self.open_graphs(RUNS_DIR / self.run.get())

    def play(self):
        from src.config import RUNS_DIR
        if not self.run.get():
            self.write("No trained runs yet. Train first (a checkpoint is saved every 100k steps).\n")
            return
        ckpt = self._ckpt_value(self.play_ckpt) or "latest"
        self.start(f"watch {self.run.get()} @ {ckpt}", "play", "--run", RUNS_DIR / self.run.get(),
                   "--checkpoint", ckpt, "--n-envs", self.play_envs.get(), "--speed", self.speed.get(),
                   "--view", self.play_view.get(), "--reset-mode", self.play_reset.get(),
                   "--record", self.play_record.get(), *self._state_args(self.play_state))

    def manual(self):
        if self.game.get():
            extra = ["--inspect"] if self.inspect.get() else []
            self.start(f"play {self.game.get()}", "manual", "--config", self.game.get(),
                       *self._state_args(self.state), *extra)

    def open_states(self):
        from src.config import STATES_DIR
        game = config_game(self.game.get()) if self.game.get() else None
        STATES_DIR.mkdir(exist_ok=True)
        self.open_folder(STATES_DIR / game if game else STATES_DIR)

    def import_roms(self):
        from tkinter import filedialog

        from src.config import ROMS_DIR
        ROMS_DIR.mkdir(exist_ok=True)
        folder = filedialog.askdirectory(title="Folder with your ROM files", initialdir=ROMS_DIR)
        if folder:
            self.start("import ROMs", "import", folder)

    def stop_all(self):
        for name, p, stop in self.procs:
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
    else:
        Launcher().mainloop()


if __name__ == "__main__":
    main()
