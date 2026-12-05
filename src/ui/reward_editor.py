"""Reward editor: a form for a game's config (configs/<console>/<Game>.json), so rewards never need JSON.

Three parts, top to bottom:
  1. RAM values: named numbers read from game memory (lives, x position ...). Found with the RAM inspector
     (Play yourself + F2; its F8 adds them here) or typed in.
  2. Rewards: "When lives goes down: -25 points", "x_pos changes: +0.1 points per unit".
  3. A try ends when: "lives goes down", or the game's own game over.
"""
from __future__ import annotations

import copy
import re
import tkinter as tk
from tkinter import messagebox, ttk

from src.tools.config_edit import (DONE_OPS, NEEDS_VALUE, REWARD_OPS, TYPES, ConfigError, describe_condition,
                                   describe_rule, describe_type, ensure_config, format_formula, load_raw,
                                   parse_formula, rename_var, save_raw, users_of, var_names)
from src.ui.options import CURIOSITY
from src.ui.widgets import ChoiceBox, help_icon, tip
from src.ui.theme import color

NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _num(text: str, what: str) -> float:
    try:
        return float(str(text).strip().replace(",", "."))
    except ValueError:
        raise ValueError(f"{what}: '{text}' is not a number") from None


def _g(x) -> str:
    return f"{float(x):g}"


class Dialog:
    """Small modal form. Subclasses fill self.body and implement result() (raise ValueError to complain)."""

    def __init__(self, master, title: str, on_ok):
        self.on_ok = on_ok
        self.win = w = tk.Toplevel(master)
        w.title(title)
        w.transient(master)
        w.resizable(False, False)
        self.body = ttk.Frame(w, padding=10)
        self.body.pack(fill="both", expand=True)
        bar = ttk.Frame(w, padding=(10, 0, 10, 10))
        bar.pack(fill="x")
        ttk.Button(bar, text="OK", command=self.ok).pack(side="right")
        ttk.Button(bar, text="Cancel", command=w.destroy).pack(side="right", padx=6)
        self.err = ttk.Label(bar, foreground=color("err"))
        self.err.pack(side="left")
        w.bind("<Return>", lambda _e: self.ok())
        w.bind("<Escape>", lambda _e: w.destroy())

    def ok(self):
        try:
            res = self.result()
        except ValueError as e:
            self.err.configure(text=str(e))
            return
        self.win.destroy()
        self.on_ok(res)

    def result(self):
        raise NotImplementedError

    def modal(self):
        self.win.grab_set()
        return self


class VarDialog(Dialog):
    def __init__(self, master, on_ok, name="", spec=None, taken=()):
        super().__init__(master, "RAM value", on_ok)
        spec = spec or {"address": "", "type": "u1"}
        self.taken = set(taken) - {name}
        b = self.body
        ttk.Label(b, text="Name").grid(row=0, column=0, sticky="w", pady=3)
        self.name = tk.StringVar(value=name)
        e = ttk.Entry(b, textvariable=self.name, width=24)
        e.grid(row=0, column=1, sticky="w", padx=6)
        e.focus_set()
        help_icon(b, "A short name like lives, x_pos or score (letters, digits and _).").grid(row=0, column=2)
        ttk.Label(b, text="Type").grid(row=1, column=0, sticky="w", pady=3)
        typ = "info" if "info" in spec else spec.get("type", "u1")
        types = dict(TYPES)
        if typ not in types:
            types[typ] = typ
        self.type = ChoiceBox(b, types, typ, width=46, on_change=self._typ)
        self.type.grid(row=1, column=1, sticky="w", padx=6)
        help_icon(b, "How the number is stored. The RAM inspector tells you the size it found. Most counters "
                     "are 1 byte. Scores and timers are often decimal digits, one per byte.").grid(row=1, column=2)
        self.addr_lab = ttk.Label(b, text="Address")
        self.addr_lab.grid(row=2, column=0, sticky="w", pady=3)
        self.addr = tk.StringVar(value=spec.get("info", spec.get("address", "")))
        ttk.Entry(b, textvariable=self.addr, width=24).grid(row=2, column=1, sticky="w", padx=6)
        self.addr_help = help_icon(b, "")
        self.addr_help.grid(row=2, column=2)
        self._typ()

    def _typ(self):
        info = self.type.value == "info"
        self.addr_lab.configure(text="Data name" if info else "Address")

    def result(self):
        name = self.name.get().strip()
        if not NAME_RE.match(name):
            raise ValueError("Name: use letters, digits and _ (no spaces), starting with a letter")
        if name in self.taken:
            raise ValueError(f"There is already a value called {name}")
        a = self.addr.get().strip()
        if self.type.value == "info":
            if not a:
                raise ValueError("Data name is empty")
            return name, {"info": a}
        try:
            addr = int(a, 0) if a.lower().startswith("0x") or a.isdigit() else int(a, 16)
        except ValueError:
            raise ValueError(f"Address: '{a}' is not a memory address (like 0x075A)") from None
        return name, {"address": f"0x{addr:04X}", "type": self.type.value}


class CombinedDialog(Dialog):
    def __init__(self, master, on_ok, name="", terms=None, available=(), taken=()):
        super().__init__(master, "Combined value", on_ok)
        self.available, self.taken = set(available) - {name}, set(taken) - {name}
        b = self.body
        ttk.Label(b, text="Some numbers are split over two values, for example a level's x position is\n"
                          "'page' * 256 + 'position on screen'. A combined value adds them up.",
                  justify="left").grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ttk.Label(b, text="Name").grid(row=1, column=0, sticky="w", pady=3)
        self.name = tk.StringVar(value=name)
        ttk.Entry(b, textvariable=self.name, width=24).grid(row=1, column=1, sticky="w", padx=6)
        ttk.Label(b, text="Formula").grid(row=2, column=0, sticky="w", pady=3)
        self.formula = tk.StringVar(value=format_formula(terms or {}))
        ttk.Entry(b, textvariable=self.formula, width=40).grid(row=2, column=1, sticky="w", padx=6)
        ttk.Label(b, text="Values you can use: " + (", ".join(sorted(self.available)) or "none yet"),
                  foreground=color("muted")).grid(row=3, column=0, columnspan=2, sticky="w")

    def result(self):
        name = self.name.get().strip()
        if not NAME_RE.match(name):
            raise ValueError("Name: use letters, digits and _ (no spaces)")
        if name in self.taken:
            raise ValueError(f"There is already a value called {name}")
        terms = parse_formula(self.formula.get())
        unknown = [t for t in terms if t not in self.available]
        if unknown:
            raise ValueError(f"Unknown value: {', '.join(unknown)} (only plain RAM values can be combined)")
        return name, terms


class RuleDialog(Dialog):
    """Reward rule (done=False) or end-of-try condition (done=True)."""

    def __init__(self, master, on_ok, var_choices, rule=None, done=False):
        super().__init__(master, "End condition" if done else "Reward", on_ok)
        self.done = done
        rule = rule or {"var": var_choices[0] if var_choices else "", "op": "decrease" if done else "increase"}
        b = self.body
        ttk.Label(b, text="When").grid(row=0, column=0, sticky="w")
        self.var = ttk.Combobox(b, values=var_choices, state="readonly", width=18)
        self.var.set(rule.get("var", ""))
        self.var.grid(row=0, column=1, padx=4)
        self.op = ChoiceBox(b, DONE_OPS if done else REWARD_OPS, rule.get("op"), width=34, on_change=self._op)
        self.op.grid(row=0, column=2, padx=4)
        self.value = tk.StringVar(value=", ".join(_g(v) for v in rule.get("values", [])) if rule.get("op") == "in"
                                  else _g(rule.get("value", 0)))
        self.value_e = ttk.Entry(b, textvariable=self.value, width=12)
        self.value_e.grid(row=0, column=3, padx=4)
        tip(self.value_e, "The number to compare with. For 'is one of', list numbers with commas: 6, 11")
        self.extra = ttk.Frame(b)
        self.extra.grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))
        self.points = tk.StringVar(value=_g(rule.get("reward", 1.0)))
        self.scale = tk.StringVar(value=_g(rule.get("scale", 1.0)))
        clip = rule.get("clip") or [None, None]
        self.lo, self.hi = (tk.StringVar(value="" if c is None else _g(c)) for c in clip)
        self._op()

    def _op(self):
        op = self.op.value
        self.value_e.grid() if op in NEEDS_VALUE or op == "in" else self.value_e.grid_remove()
        for w in self.extra.winfo_children():
            w.destroy()
        if self.done:
            return
        e = self.extra
        if op in ("delta", "record"):
            ttk.Label(e, text="Points per unit").grid(row=0, column=0, sticky="w")
            ttk.Entry(e, textvariable=self.scale, width=10).grid(row=0, column=1, sticky="w", padx=4)
            help_icon(e, "Each step, the AI gets (new value - old value) x this. For x position 0.1 is typical; "
                         "use a negative number to punish increases.").grid(row=0, column=2, sticky="w")
            ttk.Label(e, text="Limit per step (optional)  min").grid(row=1, column=0, sticky="w", pady=(4, 0))
            ttk.Entry(e, textvariable=self.lo, width=8).grid(row=1, column=1, sticky="w", padx=4)
            ttk.Label(e, text="max").grid(row=1, column=2, sticky="w")
            ttk.Entry(e, textvariable=self.hi, width=8).grid(row=1, column=3, sticky="w", padx=4)
            help_icon(e, "Caps the reward of a single step, so jumps like a level change or a respawn moving "
                         "you back don't swamp everything. Leave empty for no limit.").grid(row=1, column=4)
        else:
            ttk.Label(e, text="Give").grid(row=0, column=0, sticky="w")
            ttk.Entry(e, textvariable=self.points, width=10).grid(row=0, column=1, sticky="w", padx=4)
            ttk.Label(e, text="points  (negative to punish, e.g. -25)").grid(row=0, column=2, sticky="w")

    def result(self):
        var, op = self.var.get(), self.op.value
        if not var:
            raise ValueError("Pick a value first (add one in the RAM values list)")
        rule: dict = {"var": var, "op": op}
        if op in NEEDS_VALUE:
            rule["value"] = _num(self.value.get(), "Value")
        elif op == "in":
            parts = [p for p in re.split(r"[,\s]+", self.value.get().strip()) if p]
            if not parts:
                raise ValueError("List at least one number, like 6, 11")
            rule["values"] = [_num(p, "Value") for p in parts]
            rule["values"] = [int(v) if v.is_integer() else v for v in rule["values"]]
        for k in ("value",):
            if k in rule and float(rule[k]).is_integer():
                rule[k] = int(rule[k])
        if self.done:
            return rule
        if op in ("delta", "record"):
            rule["scale"] = _num(self.scale.get(), "Points per unit")
            lo, hi = self.lo.get().strip(), self.hi.get().strip()
            if lo or hi:
                lo_v = _num(lo, "Limit min") if lo else None
                hi_v = _num(hi, "Limit max") if hi else None
                if lo_v is not None and hi_v is not None and lo_v > hi_v:
                    raise ValueError("Limit: min is bigger than max")
                rule["clip"] = [lo_v, hi_v]
        else:
            rule["reward"] = _num(self.points.get(), "Points")
        return rule


class RewardEditor:
    def __init__(self, launcher, game_name: str, on_saved=None):
        self.launcher, self.on_saved = launcher, on_saved
        self.name, self.path = ensure_config(game_name)
        if self.name != game_name:  # retro:<Game> just got its own config file
            launcher.select_game(self.name)
        self.raw = load_raw(self.path)
        self.dirty = False
        self.win = w = tk.Toplevel(launcher.root)
        w.title(f"Rewards: {self.raw['game']}")
        w.minsize(640, 600)
        w.protocol("WM_DELETE_WINDOW", self.close)
        pad = {"padx": 10, "pady": 4}

        ttk.Label(w, text=f"Settings file: {self.path}", foreground=color("muted")).pack(anchor="w", **pad)

        # 1. RAM values
        f1 = ttk.LabelFrame(w, text=" 1. Values from the game's memory ", padding=6)
        f1.pack(fill="both", expand=True, **pad)
        self.vars_tree = self._tree(f1, ("name", "where", "type"), ("Name", "Address", "Type"), (130, 110, 320))
        self.vars_tree.bind("<Double-1>", lambda _e: self.edit_var())
        b = ttk.Frame(f1)
        b.pack(fill="x", pady=(4, 0))
        ttk.Button(b, text="Add...", command=self.add_var).pack(side="left")
        ttk.Button(b, text="Combined value...", command=self.add_combined).pack(side="left", padx=4)
        ttk.Button(b, text="Edit...", command=self.edit_var).pack(side="left")
        ttk.Button(b, text="Remove", command=self.remove_var).pack(side="left", padx=4)
        tip(ttk.Button(b, text="Find values by playing...", command=self.find_values),
            "Opens the game with the RAM inspector. F3 starts a search; do something in the game (lose a life), "
            "press 4 (went down), repeat until few are left, F7 to keep one, F8 to send them here.").pack(
            side="right")

        # 2. Rewards
        f2 = ttk.LabelFrame(w, text=" 2. Rewards: what the AI gets points for ", padding=6)
        f2.pack(fill="both", expand=True, **pad)
        self.rules_tree = self._tree(f2, ("rule",), ("Rule",), (560,))
        self.rules_tree.bind("<Double-1>", lambda _e: self.edit_rule(False))
        b = ttk.Frame(f2)
        b.pack(fill="x", pady=(4, 0))
        ttk.Button(b, text="Add...", command=lambda: self.add_rule(False)).pack(side="left")
        ttk.Button(b, text="Edit...", command=lambda: self.edit_rule(False)).pack(side="left", padx=4)
        ttk.Button(b, text="Remove", command=lambda: self.remove_rule(False)).pack(side="left")

        self.penalty = tk.StringVar(value=_g(self.raw["reward"].get("step_penalty", 0.0)))
        ttk.Entry(b, textvariable=self.penalty, width=8).pack(side="right")
        lab = ttk.Label(b, text="Points lost every step")
        lab.pack(side="right", padx=4)
        tip(lab, "A small cost per step (like 0.01) makes the AI hurry instead of standing still. 0 = off.")
        b2 = ttk.Frame(f2)
        b2.pack(fill="x", pady=(6, 0))
        tip(ttk.Button(b2, text="Find rewards for me...", command=self.find_rewards),
            "Spots the score, how far you got and your lives in the game's memory, while you play or while it "
            "presses random buttons, and suggests rewards to tick. Or let it pick by itself.").pack(side="left")
        ttk.Label(b2, text="Not sure what to reward? RetroMLG can spot the score, progress and lives for you.",
                  foreground=color("muted")).pack(side="left", padx=8)

        # 3. End of a try
        f3 = ttk.LabelFrame(w, text=" 3. A try ends when ", padding=6)
        f3.pack(fill="both", expand=True, **pad)
        self.done_tree = self._tree(f3, ("rule",), ("Condition (any one is enough)",), (560,), height=3)
        self.done_tree.bind("<Double-1>", lambda _e: self.edit_rule(True))
        b = ttk.Frame(f3)
        b.pack(fill="x", pady=(4, 0))
        ttk.Button(b, text="Add...", command=lambda: self.add_rule(True)).pack(side="left")
        ttk.Button(b, text="Edit...", command=lambda: self.edit_rule(True)).pack(side="left", padx=4)
        ttk.Button(b, text="Remove", command=lambda: self.remove_rule(True)).pack(side="left")
        self.use_backend = tk.BooleanVar(value=bool(self.raw["done"].get("use_backend", False)))
        tip(ttk.Checkbutton(f3, text="...or when the game's built-in game over happens", variable=self.use_backend,
                            command=self.touch), "Stable-Retro knows game over for most games. Keep this on unless "
            "your own conditions cover it.").pack(anchor="w", pady=(4, 0))
        row = ttk.Frame(f3)
        row.pack(anchor="w", pady=(2, 0))
        ttk.Label(row, text="...or after this many steps").pack(side="left")
        self.max_steps = tk.StringVar(value=str(self.raw.get("max_episode_steps", 4500)))
        ttk.Entry(row, textvariable=self.max_steps, width=8).pack(side="left", padx=4)
        help_icon(row, "A safety limit so a stuck AI doesn't play one try forever. With 4 frames per step, "
                       "4500 steps is about 5 minutes of game time.").pack(side="left")

        # curiosity + buttons
        f4 = ttk.Frame(w)
        f4.pack(fill="x", **pad)
        ttk.Label(f4, text="Curiosity").pack(side="left")
        self.curiosity = ChoiceBox(f4, CURIOSITY, self.raw["reward"].get("curiosity", "auto"),
                                   on_change=self.touch)
        self.curiosity.pack(side="left", padx=6)
        help_icon(f4, "The game's default. Auto: with no rewards above, the AI learns by exploring new "
                      "screens; once you add rewards it uses them instead. The Train tab can override this.").pack(
            side="left")

        bar = ttk.Frame(w)
        bar.pack(fill="x", padx=10, pady=(4, 10))
        ttk.Button(bar, text="Save", command=self.save, style="Accent.TButton").pack(side="left")
        tip(ttk.Button(bar, text="Save and try it", command=self.save_and_play),
            "Saves, then opens the game so you can play and watch the values (F1) change.").pack(side="left", padx=6)
        ttk.Button(bar, text="Close", command=self.close).pack(side="right")
        self.msg = ttk.Label(bar, text="", foreground=color("ok"))
        self.msg.pack(side="left", padx=10)
        for v in (self.penalty, self.max_steps):
            v.trace_add("write", lambda *_a: self.touch())
        self.fill()
        self.dirty = False

    # ---- helpers ---------------------------------------------------------------------------------------
    @staticmethod
    def _tree(parent, cols, heads, widths, height=5):
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        t = ttk.Treeview(frame, columns=cols, show="headings", height=height, selectmode="browse")
        for c, h, wd in zip(cols, heads, widths):
            t.heading(c, text=h, anchor="w")
            t.column(c, width=wd, anchor="w", stretch=True)
        sb = ttk.Scrollbar(frame, orient="vertical", command=t.yview)
        t.configure(yscrollcommand=sb.set)
        t.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        return t

    def touch(self, *_a):
        self.dirty = True
        self.msg.configure(text="")

    def fill(self):
        ram = self.raw["ram"]
        self.vars_tree.delete(*self.vars_tree.get_children())
        for name, spec in ram["vars"].items():
            self.vars_tree.insert("", "end", iid=f"v:{name}", values=(name, spec.get("address", ""),
                                                                    describe_type(spec)))
        for name, terms in ram["derived"].items():
            self.vars_tree.insert("", "end", iid=f"d:{name}", values=(name, "", "combined: " + format_formula(terms)))
        self.rules_tree.delete(*self.rules_tree.get_children())
        for i, r in enumerate(self.raw["reward"]["rules"]):
            self.rules_tree.insert("", "end", iid=str(i), values=(describe_rule(r),))
        if not self.raw["reward"]["rules"]:
            self.rules_tree.insert("", "end", iid="none", values=("(none yet: the AI learns by curiosity)",))
        self.done_tree.delete(*self.done_tree.get_children())
        for i, r in enumerate(self.raw["done"]["any"]):
            self.done_tree.insert("", "end", iid=str(i), values=(describe_condition(r),))

    def _selected(self, tree):
        sel = tree.selection()
        return sel[0] if sel else None

    def _changed(self):
        self.touch()
        self.fill()

    # ---- RAM values ------------------------------------------------------------------------------------
    def add_var(self):
        def ok(res):
            name, spec = res
            self.raw["ram"]["vars"][name] = spec
            self._changed()
        VarDialog(self.win, ok, taken=var_names(self.raw)).modal()

    def add_combined(self):
        def ok(res):
            name, terms = res
            self.raw["ram"]["derived"][name] = terms
            self._changed()
        CombinedDialog(self.win, ok, available=self.raw["ram"]["vars"], taken=var_names(self.raw)).modal()

    def edit_var(self):
        sel = self._selected(self.vars_tree)
        if not sel:
            return
        kind, old = sel.split(":", 1)

        def ok(res):
            name, val = res
            section = self.raw["ram"]["vars" if kind == "v" else "derived"]
            if name != old:
                rename_var(self.raw, old, name)
            section[name] = val
            self._changed()
        if kind == "v":
            VarDialog(self.win, ok, old, self.raw["ram"]["vars"][old], taken=var_names(self.raw)).modal()
        else:
            CombinedDialog(self.win, ok, old, self.raw["ram"]["derived"][old], available=self.raw["ram"]["vars"],
                           taken=var_names(self.raw)).modal()

    def remove_var(self):
        sel = self._selected(self.vars_tree)
        if not sel:
            return
        kind, name = sel.split(":", 1)
        used = users_of(self.raw, name)
        if used:
            messagebox.showwarning("Still in use", f"{name} is used by:\n\n" + "\n".join(used) +
                                   "\n\nRemove or change those first.", parent=self.win)
            return
        del self.raw["ram"]["vars" if kind == "v" else "derived"][name]
        self._changed()

    def find_values(self):
        """Play with the RAM inspector; values exported with F8 are merged in when the game closes."""
        if self.dirty and not self.save(quiet=True):
            return
        self.msg.configure(text="Playing... press F8 in the inspector to send values here.", foreground=color("muted"))

        def done(_code):
            if not self.win.winfo_exists():
                return
            fresh = load_raw(self.path)["ram"]["vars"]
            new = {k: v for k, v in fresh.items() if k not in self.raw["ram"]["vars"]}
            self.raw["ram"]["vars"].update(fresh)
            self.fill()
            self.msg.configure(text=f"Added {len(new)} value(s) from the inspector." if new else
                               "No new values (F8 in the inspector sends your watch list here).",
                               foreground=color("ok"))
        self.launcher.manual(inspect=True, on_exit=done, game=self.name)

    def find_rewards(self):
        """Reward finder window; what it adds is merged in here when it saves."""
        if self.dirty and not self.save(quiet=True):
            return

        def saved(_name):
            if not self.win.winfo_exists():
                return
            self.raw = load_raw(self.path)
            self.penalty.set(_g(self.raw["reward"].get("step_penalty", 0.0)))
            self.curiosity.value = self.raw["reward"].get("curiosity", "auto")
            self.fill()
            self.dirty = False
            self.msg.configure(text="Added what the reward finder found.", foreground=color("ok"))
        self.launcher.open_reward_finder(self.name, on_saved=saved)

    # ---- rules -----------------------------------------------------------------------------------------
    def _rules(self, done):
        return self.raw["done"]["any"] if done else self.raw["reward"]["rules"]

    def add_rule(self, done):
        names = var_names(self.raw)
        if not names:
            messagebox.showinfo("RetroMLG", "First add a value from the game's memory (section 1), like lives or "
                                "x position. 'Find values by playing...' helps you find them.", parent=self.win)
            return

        def ok(rule):
            self._rules(done).append(rule)
            self._changed()
        RuleDialog(self.win, ok, names, done=done).modal()

    def edit_rule(self, done):
        sel = self._selected(self.done_tree if done else self.rules_tree)
        if sel is None or sel == "none":
            return
        i = int(sel)

        def ok(rule):
            self._rules(done)[i] = rule
            self._changed()
        RuleDialog(self.win, ok, var_names(self.raw), copy.deepcopy(self._rules(done)[i]), done=done).modal()

    def remove_rule(self, done):
        sel = self._selected(self.done_tree if done else self.rules_tree)
        if sel is None or sel == "none":
            return
        del self._rules(done)[int(sel)]
        self._changed()

    # ---- save ------------------------------------------------------------------------------------------
    def collect(self) -> dict:
        raw = copy.deepcopy(self.raw)
        raw["reward"]["step_penalty"] = _num(self.penalty.get() or 0, "Points lost every step")
        raw["reward"]["curiosity"] = self.curiosity.value
        raw["done"]["use_backend"] = bool(self.use_backend.get())
        try:
            steps = int(float(self.max_steps.get()))
        except ValueError:
            raise ValueError(f"Max steps: '{self.max_steps.get()}' is not a number") from None
        if steps < 1:
            raise ValueError("Max steps must be at least 1")
        raw["max_episode_steps"] = steps
        if not raw["done"]["any"] and not raw["done"]["use_backend"]:
            raise ValueError("Nothing ends a try except the step limit. Add an end condition or tick the "
                             "built-in game over.")
        return raw

    def save(self, quiet: bool = False) -> bool:
        try:
            raw = self.collect()
            save_raw(self.path, raw)
        except (ValueError, ConfigError) as e:
            messagebox.showerror("Can't save", str(e), parent=self.win)
            return False
        self.raw, self.dirty = raw, False
        self.msg.configure(text="Saved.", foreground=color("ok"))
        self.launcher.write(f"Saved rewards for {raw['game']} to {self.path}\n")
        self.launcher.refresh()
        if self.on_saved:
            self.on_saved(self.name)
        return True

    def save_and_play(self):
        if self.save():
            self.launcher.manual(game=self.name)

    def close(self):
        if self.dirty:
            ans = messagebox.askyesnocancel("RetroMLG", "Save your changes?", parent=self.win)
            if ans is None or (ans and not self.save()):
                return
        self.win.destroy()
