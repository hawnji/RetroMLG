"""Session goal builder, demonstration review and practice mode."""
from __future__ import annotations

import json
import tkinter as tk
from tkinter import ttk

from src.config import load_config
from src.rewards.goals import describe, validate_goal
from src.runs import list_models, model_config
from src.tools.config_edit import describe_rule
from src.ui import theme
from src.ui.start_point import StartPoint

KINDS = {"gain": "Gain points or items", "reach": "Reach a value or position",
         "below": "Reduce a value", "survive": "Survive for a duration"}


class GoalStudio:
    def __init__(self, home):
        self.home, self.app = home, home.app
        self.run = home.selected_run()
        self.key = self.app.game.get()
        self.cfg = cfg = model_config(list_models(self.run)[0].path, self.run) if self.run else load_config(self.key)
        self.source = str(self.run / "config.json") if self.run else self.key
        self.token = (self.key, self.run)
        self.saved = home.plans.get(self.token, {})
        self.start = self.saved.get("start")
        current = self.saved.get("goal", cfg.get("goal")) or {}
        self.win = win = tk.Toplevel(self.app.root)
        win.title("AI goals")
        win.transient(self.app.root)
        body = ttk.Frame(win, padding=20)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="What should your AI learn?", font=theme.heading_font(14)).pack(anchor="w")
        ttk.Label(body, text=home.title + ("   /   Continue AI" if self.run else "   /   New AI"),
                  style="Muted.TLabel").pack(anchor="w", pady=(3, 12))
        self.values = list({**cfg["ram"]["vars"], **cfg["ram"]["derived"]})
        rules = cfg["reward"]["rules"]
        self.mode = tk.StringVar(value="guided" if current else self.saved.get("curiosity", "game"))
        modes = [("game", "Use game settings"), ("only", "Explore new screens")]
        if rules:
            modes += [("off", "Scoring rules only"), ("mix", "Score and explore")]
        for i, (k, title) in enumerate(modes):
            ttk.Radiobutton(body, variable=self.mode, value=k, text=title).pack(anchor="w")
        for rule in rules[:3]:
            ttk.Label(body, text="  •  " + describe_rule(rule), style="Muted.TLabel",
                      wraplength=505).pack(anchor="w")
        ttk.Separator(body).pack(fill="x", pady=10)
        ttk.Radiobutton(body, text="Guided goal", value="guided", variable=self.mode).pack(anchor="w")
        self.kinds = list(KINDS) if self.values else ["survive"]
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(5, 8))
        self.kind = ttk.Combobox(row, state="readonly", values=[KINDS[k] for k in self.kinds], width=25)
        self.kind.pack(side="left")
        self.kind.current(self.kinds.index(current.get("kind", self.kinds[0])))
        self.var = ttk.Combobox(row, state="readonly", values=self.values, width=14)
        self.var.pack(side="left", padx=6)
        self.var.set(current.get("var", "score" if "score" in self.values else next(iter(self.values), "")))
        self.target = tk.StringVar(value=str(current.get("target", 10)))
        target = ttk.Entry(row, width=9, textvariable=self.target)
        target.pack(side="left")
        self.hint = ttk.Label(body, style="Muted.TLabel", wraplength=510)
        self.hint.pack(anchor="w")
        self.changed()
        self.kind.bind("<<ComboboxSelected>>", self.changed)
        self.var.bind("<<ComboboxSelected>>", self.changed)
        target.bind("<KeyRelease>", self.changed)
        ttk.Label(body, text="Guided replaces game points for this AI. Each quarter earns +2 once. Finishing "
                  "earns +10 and starts a new attempt.", wraplength=505).pack(anchor="w", pady=(6, 10))
        row = ttk.Frame(body)
        row.pack(fill="x")
        self.teach = ttk.Button(row, text="Teach by playing", command=self.demo,
                                state="normal" if self.values else "disabled")
        self.teach.pack(side="left")
        ttk.Button(row, text="Smart Scan", command=lambda: self.edit(self.app.open_reward_finder)).pack(
            side="left", padx=7)
        ttk.Button(row, text="Edit rules", command=lambda: self.edit(self.app.open_reward_editor)).pack(side="left")
        self.status = ttk.Label(body, wraplength=500, style="Muted.TLabel",
                                text="F6 marks the start. F7 finishes the demonstration." if self.values else
                                "Detect game values first to teach a score or position goal.")
        self.status.pack(anchor="w", pady=10)
        self.changes = ttk.Combobox(body, width=53, state="readonly")
        self.changes.bind("<<ComboboxSelected>>", self.pick_change)
        bottom = ttk.Frame(body)
        bottom.pack(fill="x", pady=(8, 0))
        ttk.Button(bottom, text="Test for 30 seconds", command=self.test).pack(side="left")
        ttk.Button(bottom, text="Apply goal", style="Accent.TButton", command=self.apply).pack(side="right")
        win.bind("<Escape>", lambda e: win.destroy())
        win.grab_set()

    def changed(self, event=None):
        if event:
            self.mode.set("guided")
        kind = self.kinds[self.kind.current()]
        self.var.configure(state="disabled" if kind == "survive" else "readonly")
        self.hint.configure(text={"gain": "Target is the amount to gain from your starting value.",
                                  "reach": "Target is the absolute value to reach or exceed.",
                                  "below": "Target is the absolute value to reach or go below.",
                                  "survive": "Enter seconds of game time. The attempt must stay alive."}[kind])

    def edit(self, action):
        self.win.destroy()
        action(on_saved=self.app.select_game)

    def demo(self):
        result = []
        def line(text):
            if text.startswith("GOAL_DEMO "):
                result.append(json.loads(text.split(" ", 1)[1]))
                return False

        def done(code):
            if not self.win.winfo_exists():
                return
            self.teach.configure(state="normal")
            if code or not result:
                self.status.configure(text="No demonstration saved. Mark with F6, then finish with F7.")
                return
            start, before, after = result[0]
            self.diffs = [(k, before[k], v) for k, v in after.items() if k in self.values and before.get(k) != v]
            if not self.diffs:
                self.status.configure(text="No tracked values changed. Try another action or detect more values.")
                return
            self.start = start
            self.changes.configure(values=[f"{k}     {a:g} → {b:g}" for k, a, b in self.diffs])
            self.changes.set("Choose the change you want to reward…")
            self.changes.pack(anchor="w", before=self.status)
            self.status.configure(text=f"Saved {start}. Choose a change and confirm the target before applying.")

        self.app.start("Teach a goal", "manual", "--config", self.source, "--teach-goal", on_line=line, on_exit=done)
        self.teach.configure(state="disabled")

    def pick_change(self, event):
        key, before, after = self.diffs[self.changes.current()]
        self.var.set(key)
        self.kind.current(self.kinds.index("reach" if after > before else "below"))
        self.target.set(f"{after:g}")
        self.changed(event)

    def plan(self):
        goal = {}
        mode = self.mode.get()
        if mode == "guided":
            goal = dict(kind=self.kinds[self.kind.current()], target=float(self.target.get()))
            if goal["kind"] != "survive":
                goal["var"] = self.var.get()
            validate_goal(self.cfg, goal)
        return dict(goal=goal, curiosity="off" if goal else mode, start=self.start)

    def apply(self):
        try:
            plan = self.plan()
        except ValueError as exc:
            self.status.configure(text=str(exc), style="Err.TLabel")
            return
        self.home.plans[self.token] = plan
        self.home.update_actions()
        self.win.destroy()

    def test(self):
        try:
            plan = self.plan()
        except ValueError as exc:
            self.status.configure(text=str(exc), style="Err.TLabel")
            return
        def launch(states):
            self.app.start("Test scoring", "manual", "--config", self.source, "--state", ",".join(states),
                           "--test-goal", json.dumps(plan["goal"]))
        self.win.grab_release()
        picker = StartPoint(self.app, self.cfg, self.source, launch, self.start, bool(self.run))
        picker.confirm.configure(text="Run test")
        picker.win.bind("<Destroy>", lambda e: self.win.grab_set() if e.widget == picker.win and
                        self.win.winfo_exists() else None, add="+")
