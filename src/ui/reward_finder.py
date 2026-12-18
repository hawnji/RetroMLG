"""Reward finder window (Edit rewards > "Find rewards for me...", or the wizard's Rewards step).

1. Watch: "Play to show it" opens the game and records its memory while you play; "Let it explore by itself"
   presses random buttons instead (no playing needed). Both then run `find-rewards` in a child process.
2. Suggestions: one row per guess (score, progress, lives, maybe level) with a little graph of the value and how
   sure the finder is. The best guess of each kind is ticked.
3. "Add ticked rewards" (suggest and confirm) or "Pick for me" (fully automatic: only the sure ones, safe rule
   settings, curiosity kept on). Both write the game's normal settings file, editable in the reward editor.
"""
from __future__ import annotations

import os
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from src.rewards.auto_find import AUTO_MIN, Suggestion, apply_suggestions, auto_pick, load_suggestions
from src.tools.config_edit import describe_rule, ensure_config, load_raw, save_raw
from src.ui.theme import color, heading_font
from src.ui.widgets import help_icon, tip

KIND_LABEL = {"health": "Health?", "axis_x": "Player X", "axis_y": "Player Y", "progress": "Progress", "score": "Score", "lives": "Lives", "level": "Level?"}
SURE = {"high": "Strong", "medium": "Likely", "low": "A guess"}
GRAPH_W, GRAPH_H = 150, 34


def default_ticks(sug: list[Suggestion]) -> set[int]:
    """Indexes ticked when the list appears: the best of each kind that is at least 'likely' (never level)."""
    out, kinds = set(), set()
    for i, s in sorted(enumerate(sug), key=lambda p: -p[1].confidence):
        if s.kind != "level" and s.kind not in kinds and s.level != "low":
            out.add(i)
            kinds.add(s.kind)
    return out


def missing_tips(sug: list[Suggestion], source: str) -> list[str]:
    """What to do so the finder can spot what it didn't find."""
    kinds = {s.kind for s in sug if s.level != "low"}
    tips = []
    if "score" not in kinds:
        tips.append("no score: get some points while it watches")
    if "progress" not in kinds:
        tips.append("no progress: move on through the level (or the game has none, like most shooters)")
    if "lives" not in kinds:
        tips.append("no lives: lose a life on purpose while it watches" if source == "your play" else
                    "no lives: random buttons didn't lose one. Play to show it, and lose a life on purpose")
    return tips


class RewardFinder:
    def __init__(self, launcher, game_name: str, on_saved=None):
        self.l, self.on_saved = launcher, on_saved
        self.name, self.path = ensure_config(game_name)
        self.existing = {r["var"] for r in load_raw(self.path)["reward"]["rules"]}
        if self.name != game_name:  # retro:<Game> just got its own config file
            launcher.select_game(self.name)
        self.game = load_raw(self.path)["game"]
        self.sug: list[Suggestion] = []
        self.meta: dict = {}
        self.ticks: list[tk.BooleanVar] = []
        self.busy = False
        tmp = Path(tempfile.gettempdir())
        stamp = f"{os.getpid()}-{int(time.time())}"
        self.trace_path = tmp / f"retromlg-trace-{stamp}.npz"
        self.out_path = tmp / f"retromlg-found-{stamp}.json"

        self.win = w = tk.Toplevel(launcher.root)
        w.title(f"Find rewards: {self.game}")
        w.minsize(720, 560)
        w.transient(launcher.root)
        pad = {"padx": 12}
        ttk.Label(w, text="Smart Scan", font=heading_font(13)).pack(anchor="w", pady=(12, 2), **pad)
        ttk.Label(w, wraplength=690, justify="left", text=(
            "RetroMLG watches the game's memory and looks for numbers that behave like the score, how far you got "
            "in the level, and your lives. You then pick which ones the AI gets points for.")).pack(anchor="w", **pad)

        # 1. how to watch
        f1 = ttk.LabelFrame(w, text=" 1. Let it watch ", padding=8)
        f1.pack(fill="x", pady=(8, 4), **pad)
        row = ttk.Frame(f1)
        row.pack(fill="x")
        self.play_btn = tip(ttk.Button(row, text="Teach by playing", command=self.play, style="Accent.TButton"),
                            "Opens the game. Play for a minute or two: score some points, move through the level "
                            "and lose a life on purpose. Then close the game window.")
        self.play_btn.pack(side="left")
        self.explore_btn = tip(ttk.Button(row, text="Quick Scan", command=self.explore),
                               "Tests directional inputs and compares 30 seconds of random play with idle play.")
        self.explore_btn.pack(side="left", padx=8)
        self.deep_btn = tip(ttk.Button(row, text="Deep Scan", command=lambda: self.analyse(None, True)),
                            "Try buttons and combinations, refine sequences twice and retest against idle and random play.")
        self.deep_btn.pack(side="left")
        ttk.Label(row, text=" Reward movement").pack(side="left", padx=(8, 3))
        self.direction = ttk.Combobox(row, width=9, state="readonly",
                                      values=["Track only", "Right", "Left", "Up", "Down"])
        self.direction.current(0)
        self.direction.pack(side="left")
        help_icon(row, "Start spot: the 'Start at' choice in the main window. Values that change when nobody "
                       "presses anything (timers) are left out automatically.").pack(side="left")
        from src.env.states import list_states
        start_row = ttk.Frame(f1)
        start_row.pack(fill="x", pady=(6, 0))
        ttk.Label(start_row, text="Scan from").pack(side="left")
        self.start = ttk.Combobox(start_row, state="readonly", width=35,
                                  values=["Game default", *list_states(self.game)])
        states = self.l._state_list(self.l.state)
        self.start.set(states[0] if states and states[0] in self.start["values"] else "Game default")
        self.start.pack(side="left", padx=8)
        ttk.Label(start_row, text="Use a save where you can already move.").pack(side="left")
        self.status = ttk.Label(f1, text="Pick one to start.", foreground=color("muted"), wraplength=660,
                                justify="left")
        self.status.pack(anchor="w", pady=(6, 0))
        self.bar = ttk.Progressbar(f1, mode="indeterminate", length=240)

        # 2. results
        f2 = ttk.LabelFrame(w, text=" 2. Select values to track or reward ", padding=6)
        f2.pack(fill="both", expand=True, pady=4, **pad)
        self.canvas = tk.Canvas(f2, highlightthickness=0, bg=color("panel"), height=250)
        sb = ttk.Scrollbar(f2, orient="vertical", command=self.canvas.yview)
        self.list = ttk.Frame(self.canvas)
        self.list.bind("<Configure>", lambda _e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self._list_win = self.canvas.create_window((0, 0), window=self.list, anchor="nw")
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(self._list_win, width=e.width))
        self.canvas.configure(yscrollcommand=sb.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.end_on_life = tk.BooleanVar(value=False)
        self.end_box = ttk.Checkbutton(w, text="Also end a try when a life is lost", variable=self.end_on_life)
        tip(self.end_box, "Training goes faster when a try stops at the first lost life instead of the game over.")
        self.end_box.pack(anchor="w", **pad)
        ttk.Button(w, text="Calibrate ghost tracking…", command=self.calibrate).pack(anchor="w", **pad)

        # 3. use them
        bar = ttk.Frame(w)
        bar.pack(fill="x", pady=(6, 12), **pad)
        self.add_btn = tip(ttk.Button(bar, text="Add ticked rewards", command=self.add_ticked),
                           "Adds the ticked values and their rewards to this game's settings. You can change "
                           "them any time in Edit rewards.")
        self.add_btn.pack(side="left")
        self.auto_btn = tip(ttk.Button(bar, text="Pick for me", command=self.pick_for_me),
                            "Fully automatic: takes only what it is sure about, with safe settings (points only "
                            "for beating its own best, so a wrong guess can't be farmed) and keeps curiosity on. "
                            "A best guess: check how training goes.")
        self.auto_btn.pack(side="left", padx=8)
        ttk.Button(bar, text="Close", command=self.close).pack(side="right")
        self.msg = ttk.Label(bar, text="", foreground=color("ok"), wraplength=360, justify="left")
        self.msg.pack(side="left", padx=6)
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.show([])

    # ---- watching ---------------------------------------------------------------------------------------
    def _set_busy(self, busy: bool, text: str = ""):
        self.busy = busy
        self.start.configure(state="disabled" if busy else "readonly")
        self.direction.configure(state="disabled" if busy else "readonly")
        for b in (self.play_btn, self.explore_btn, self.deep_btn, self.add_btn, self.auto_btn):
            b.configure(state="disabled" if busy else "normal")
        if busy:
            self.bar.pack(anchor="w", pady=(6, 0))
            self.bar.start(12)
        else:
            self.bar.stop()
            self.bar.pack_forget()
        if text:
            self.status.configure(text=text, foreground=color("muted"))

    def _alive(self) -> bool:
        try:
            return bool(self.win.winfo_exists())
        except tk.TclError:
            return False

    def play(self):
        self.trace_path.unlink(missing_ok=True)
        self._set_busy(True, "Playing... score some points, move on through the level, lose a life on purpose, "
                             "then close the game window.")

        def done(_code):
            if not self._alive():
                return
            if not self.trace_path.exists():
                self._set_busy(False)
                self.status.configure(text="Nothing recorded: play for at least a few seconds, then close the game "
                                           "window.", foreground=color("err"))
                return
            self.analyse(trace=self.trace_path)
        extra = ("--record-trace", str(self.trace_path), "--state", self.start.get() if self.start.current() else "")
        if self.l.manual(game=self.name, on_exit=done, extra=extra) is None:
            self._set_busy(False)

    def explore(self):
        self.analyse(trace=None)

    def analyse(self, trace: Path | None, deep=False):
        args = ["find-rewards", "--config", self.name, "--out", str(self.out_path)]
        direction = self.direction.get().upper() if self.direction.current() else "AUTO"
        args += ["--scan", "deep" if deep else "quick", "--direction", direction]
        if not deep:
            args += ["--frames", "1800"]
        if trace:
            args += ["--trace", str(trace)]
        if self.start.current() != 0:
            args += ["--state", self.start.get()]
        self.out_path.unlink(missing_ok=True)
        self._set_busy(True, "Looking through the recording..." if trace else
                       "Testing controls and comparing with idle play…")
        put = self.l.ui_queue.put

        def line(text):  # reader thread: no Tk calls here, hand them to the launcher's queue
            if text.startswith(("exploring", "checking", "analysing", "using")):
                put((lambda t=text.strip(): self._alive() and self.status.configure(text=t[0].upper() + t[1:]),))
            return True

        def done(code):
            if not self._alive():
                return
            self._set_busy(False)
            if code != 0 or not self.out_path.exists():
                self.status.configure(text="The reward finder stopped with a problem (see the log in the main "
                                           "window).", foreground=color("err"))
                return
            sug, meta = load_suggestions(self.out_path)
            self.meta = meta
            self.show(sug)
        self.l.start("find rewards", *args, on_line=line, on_exit=done)

    # ---- results ----------------------------------------------------------------------------------------
    def show(self, sug: list[Suggestion]):
        self.sug = sug
        for c in self.list.winfo_children():
            c.destroy()
        self.ticks = []
        if not sug:
            ttk.Label(self.list, foreground=color("muted"), wraplength=640, justify="left", text=(
                "Nothing yet." if not self.meta else
                "Nothing looked like a score, progress or lives. Try 'Play to show it' and play a bit longer."
            )).pack(anchor="w", padx=6, pady=6)
            self.end_box.configure(state="disabled")
            return
        ticked = {i for i in default_ticks(sug) if sug[i].kind not in self.existing}
        order = sorted(range(len(sug)), key=lambda i: (list(KIND_LABEL).index(sug[i].kind),
                                                       -sug[i].confidence))
        # the best guess of each kind first; the other guesses only on request
        main, seen = [], set()
        for i in order:
            if sug[i].kind not in seen or i in ticked:
                main.append(i)
                seen.add(sug[i].kind)
        others = [i for i in order if i not in main]
        self.ticks = [tk.BooleanVar(value=i in ticked) for i in range(len(sug))]
        for i in main:
            self._row(i, sug[i])
        if others:
            more = ttk.Frame(self.list)
            more.pack(fill="x")

            def expand():
                btn.destroy()
                for i in others:
                    self._row(i, sug[i], parent=more)
            btn = tip(ttk.Button(more, text=f"Show {len(others)} other guess{'es' * (len(others) != 1)}",
                                 command=expand),
                      "Other numbers that behave a bit like these. Useful if the ticked one turns out wrong.")
            btn.pack(anchor="w", padx=4, pady=6)
        self.end_box.configure(state="normal" if any(s.kind == "lives" for s in sug) else "disabled")
        # the window's one main action moves from watching to using what was found
        self.play_btn.configure(style="TButton")
        self.add_btn.configure(style="Accent.TButton")
        src = self.meta.get("source", "")
        secs = self.meta.get("frames", 0) // 60
        text = f"Found {len(sug)} candidate{'s' * (len(sug) != 1)} in {secs} seconds of {src}."
        tips = missing_tips(sug, src)
        if tips:
            text += "  Not found: " + "; ".join(tips) + "."
        self.status.configure(text=text, foreground=color("fg"))
        self.msg.configure(text="")

    def _row(self, i: int, s: Suggestion, parent=None):
        parent = parent or self.list
        var = self.ticks[i]
        r = ttk.Frame(parent, padding=(4, 4))
        r.pack(fill="x")
        r.columnconfigure(2, weight=1)
        ttk.Checkbutton(r, text=KIND_LABEL[s.kind], variable=var, width=10).grid(row=0, column=0, rowspan=2,
                                                                                   sticky="nw")
        sure = ttk.Label(r, text=SURE[s.level], width=8,
                         foreground=color({"high": "ok", "medium": "warn", "low": "muted"}[s.level]))
        sure.grid(row=0, column=1, rowspan=2, sticky="nw", padx=(0, 6))
        tip(sure, f"How sure the finder is: {round(s.confidence * 100)}%. 'Pick for me' only takes "
                  f"{'never this kind' if AUTO_MIN[s.kind] > 1 else f'{round(AUTO_MIN[s.kind] * 100)}% and up'}.")
        ttk.Label(r, text=s.why, wraplength=296, justify="left").grid(row=0, column=2, sticky="w")
        reward = describe_rule(s.rule) if s.rule else "Tracking only"
        ttk.Label(r, text=f"Reward: {reward}    Memory: {s.where}", foreground=color("muted"),
                  wraplength=296, justify="left").grid(row=1, column=2, sticky="w")
        g = tk.Canvas(r, width=GRAPH_W, height=GRAPH_H, highlightthickness=1, highlightbackground=color("border"),
                      bg=color("field"))
        g.grid(row=0, column=3, rowspan=2, sticky="ne", padx=(8, 0))
        self._graph(g, s)
        tip(g, f"The value over the {'recording' if self.meta.get('source') == 'your play' else 'exploration'}: "
               f"{s.low:g} to {s.high:g}.")
        ttk.Separator(parent).pack(fill="x")

    @staticmethod
    def _graph(c: tk.Canvas, s: Suggestion):
        v = s.preview
        if len(v) < 2:
            return
        lo, hi = min(v), max(v)
        span = (hi - lo) or 1.0
        pts = []
        for k, y in enumerate(v):
            pts += [2 + k * (GRAPH_W - 4) / (len(v) - 1), GRAPH_H - 3 - (y - lo) / span * (GRAPH_H - 6)]
        c.create_line(*pts, fill=color("link"), width=2)

    # ---- using them -------------------------------------------------------------------------------------
    def calibrate(self):
        """Map known world and camera variables without changing reward rules."""
        from math import isfinite
        raw = load_raw(self.path)
        ram = raw.get("ram", {})
        choices = ["(fixed)", *ram.get("vars", {}), *ram.get("derived", {})]
        mapping = raw.get("tracking", {})
        win = tk.Toplevel(self.win)
        win.title("Ghost tracking")
        win.transient(self.win)
        body = ttk.Frame(win, padding=16)
        body.pack()
        ttk.Label(body, text="Match memory values to game pixels", font=heading_font(12)).grid(
            row=0, column=0, columnspan=4, sticky="w")
        ttk.Label(body, wraplength=480, text="Add scanned values first. For a scrolling game choose world position "
                  "and camera origin. A fixed axis uses the offset as its pixel position.").grid(
                      row=1, column=0, columnspan=4, pady=10)
        fields = {}
        for i, (key, name) in enumerate((("x", "Player X"), ("y", "Player Y"), ("camera_x", "Camera X"),
                                         ("camera_y", "Camera Y")), 2):
            ttk.Label(body, text=name).grid(row=i, column=0, sticky="w")
            fields[key] = ttk.Combobox(body, values=choices, state="readonly", width=18)
            fields[key].set(mapping.get(key) or choices[0])
            fields[key].grid(row=i, column=1, pady=4)
            n = ("scale_" if i < 4 else "offset_") + key[-1]
            ttk.Label(body, text=n.replace("_", " ").title()).grid(row=i, column=2, padx=8)
            fields[n] = ttk.Entry(body, width=10)
            fields[n].insert(0, str(mapping.get(n, int(i < 4))))
            fields[n].grid(row=i, column=3)
        msg = ttk.Label(body, text="Screen position = (player − camera) × scale + offset")
        msg.grid(row=6, column=0, columnspan=4, pady=8)
        def save():
            try:
                result = {}
                for key, field in fields.items():
                    value = field.get()
                    if key.startswith(("offset_", "scale_")):
                        value = float(value)
                        if not isfinite(value) or abs(value) > 100000 or key.startswith("scale") and not value:
                            raise ValueError("Check the scale and offsets.")
                    elif value == choices[0]:
                        continue
                    result[key] = value
                latest = load_raw(self.path)
                latest["tracking"] = result
                save_raw(self.path, latest)
            except (ValueError, OSError) as exc:
                msg.configure(text=str(exc))
                return
            win.destroy()
            self.msg.configure(text="Tracking saved for new AIs.")
        ttk.Button(body, text="Save calibration", command=save, style="Accent.TButton").grid(
            row=7, column=0, columnspan=4, sticky="e")

    def picked(self) -> list[Suggestion]:
        return [s for s, v in zip(self.sug, self.ticks) if v.get()]

    def _save(self, picked: list[Suggestion], auto: bool):
        axes = [s.kind for s in picked if s.kind.startswith("axis_")]
        if len(set(axes)) != len(axes):
            self.msg.configure(text="Choose only one value per axis.", foreground=color("err"))
            return
        raw = load_raw(self.path)
        lines = apply_suggestions(raw, picked, end_on_life_lost=bool(self.end_on_life.get()), auto=auto,
                                  byteswap16=self.meta.get("byteswap16"))
        if not lines:
            self.msg.configure(text="Those are already in this game's rewards.", foreground=color("muted"))
            return
        save_raw(self.path, raw)
        self.l.write(f"Reward finder added to {self.path}:\n  " + "\n  ".join(lines) + "\n")
        self.l.refresh()
        self.msg.configure(text=f"Added {len(lines)} setting{'s' * (len(lines) != 1)}. See them in Edit rewards.",
                           foreground=color("ok"))
        if self.on_saved:
            self.on_saved(self.name)

    def add_ticked(self):
        picked = self.picked()
        if not picked:
            self.msg.configure(text="Tick at least one first.", foreground=color("err"))
            return
        self._save(picked, auto=False)

    def pick_for_me(self):
        picked = [s for s in auto_pick(self.sug) if s.kind not in self.existing]
        if not picked:
            self.msg.configure(text="Nothing was sure enough to pick by itself. Tick what looks right, or play to "
                                    "show it.", foreground=color("err"))
            return
        for s, v in zip(self.sug, self.ticks):
            v.set(s in picked)
        self._save(picked, auto=True)

    def close(self):
        self.win.destroy()  # a finder still running finishes in the background; its result is just not shown
