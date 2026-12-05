"""New game wizard: add a ROM, pick where tries start, set up rewards (or use curiosity), start training."""
from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, ttk

from src.ui.widgets import tip
from src.ui.theme import color, heading_font

STEPS = ["Add the game", "Where each try starts", "Rewards", "Start training"]


def _values(box):
    from src.app import _values as v
    return v(box)


class NewGameWizard:
    def __init__(self, launcher):
        from src.app import installed_games
        self.l = launcher
        self.game_id: str | None = None  # Stable-Retro id, e.g. SuperMarioBros-Nes-v0
        self.step = 0
        self.win = w = tk.Toplevel(launcher.root)
        w.title("New game wizard")
        w.minsize(600, 430)
        w.transient(launcher.root)

        self.header = ttk.Label(w, font=heading_font(12))
        self.header.pack(anchor="w", padx=14, pady=(12, 0))
        self.crumbs = ttk.Label(w, foreground=color("muted"))
        self.crumbs.pack(anchor="w", padx=14)
        self.body = ttk.Frame(w, padding=14)
        self.body.pack(fill="both", expand=True)
        bar = ttk.Frame(w, padding=(14, 0, 14, 12))
        bar.pack(fill="x")
        self.back_btn = ttk.Button(bar, text="< Back", command=lambda: self.go(self.step - 1))
        self.back_btn.pack(side="left")
        self.next_btn = ttk.Button(bar, text="Next >", command=lambda: self.go(self.step + 1), style="Accent.TButton")
        self.next_btn.pack(side="right")
        ttk.Button(bar, text="Cancel", command=w.destroy).pack(side="right", padx=6)

        self.pages = [self._page_game(installed_games()), self._page_state(), self._page_rewards(),
                      self._page_train()]
        self.go(0)

    # ---- navigation -------------------------------------------------------------------------------
    def go(self, i: int):
        if i < 0 or i >= len(self.pages):
            return
        if i > self.step and self.step == 0 and not self.game_id:
            self.game_msg.configure(text="Add a ROM or pick a game first.", foreground=color("err"))
            return
        for p in self.pages:
            p.pack_forget()
        self.step = i
        self.pages[i].pack(fill="both", expand=True)
        self.header.configure(text=f"Step {i + 1} of {len(STEPS)}: {STEPS[i]}")
        self.crumbs.configure(text="  >  ".join(STEPS))
        self.back_btn.configure(state="normal" if i else "disabled")
        self.next_btn.configure(state="normal" if i < len(STEPS) - 1 else "disabled")
        enter = {1: self._enter_state, 2: self._enter_rewards, 3: self._enter_train}.get(i)
        if enter:
            enter()

    @property
    def config_name(self) -> str | None:
        """Launcher game-list entry for the chosen game."""
        from src.app import config_name_for, list_configs
        return config_name_for(self.game_id, list_configs()) if self.game_id else None

    def _text(self, parent, text):
        ttk.Label(parent, text=text, justify="left", wraplength=560).pack(anchor="w", pady=(0, 8))

    # ---- 1. game ----------------------------------------------------------------------------------
    def _page_game(self, installed):
        p = ttk.Frame(self.body)
        self._text(p, "Pick the ROM file of a game you own (a .zip works too). If it's a version Stable-Retro "
                      "knows, it comes with a ready-made setup; any other version is added as your own custom game.")
        ttk.Button(p, text="Pick ROM file...", command=self.pick_rom).pack(anchor="w", ipadx=8, ipady=2)
        if self.l.dnd:
            ttk.Label(p, text="(or drag the file onto the main window)", foreground=color("muted")).pack(anchor="w")
        ttk.Separator(p).pack(fill="x", pady=12)
        self._text(p, "Or pick a game you've already added:")
        self.installed = ttk.Combobox(p, values=installed, state="readonly", width=44)
        self.installed.pack(anchor="w")
        self.installed.bind("<<ComboboxSelected>>", lambda _e: self.set_game(self.installed.get()))
        cur = self.l.game.get()
        from src.app import config_game
        cur_id = config_game(cur) if cur else None
        self.game_msg = ttk.Label(p, text="")
        self.game_msg.pack(anchor="w", pady=10)
        if cur_id in installed:
            self.installed.set(cur_id)
            self.set_game(cur_id)
        return p

    def pick_rom(self):
        from src.app import ROM_FILETYPES
        from src.config import ROMS_DIR
        files = filedialog.askopenfilenames(parent=self.win, title="Pick your ROM file", initialdir=ROMS_DIR,
                                            filetypes=ROM_FILETYPES)
        if not files:
            return
        self.game_msg.configure(text="Checking...", foreground=color("muted"))

        def done(found):
            if not self.win.winfo_exists():
                return
            if found:
                from src.app import installed_games
                self.installed["values"] = installed_games()
                self.installed.set(found[0])
                self.set_game(found[0])
            else:
                self.game_msg.configure(text="That file isn't a ROM of a console RetroMLG supports. See "
                                             "the log in the main window.", foreground=color("err"))
        self.l.import_paths(list(files), on_done=done)

    def set_game(self, game_id: str):
        self.game_id = game_id
        self.l.select_game(self.config_name)
        self.game_msg.configure(text=f"Ready: {game_id}. Click Next.", foreground=color("ok"))

    # ---- 2. start state ---------------------------------------------------------------------------
    def _page_state(self):
        p = ttk.Frame(self.body)
        self._text(p, "Every try starts from the same spot. The game's normal start often means title screens "
                      "and menus the AI has to learn to get past, so it's usually better to start in the action.")
        self._text(p, "To make your own start: click Play, get to where the AI should begin (for example the "
                      "first level), press F5, then close the game window. Your save appears in the list.")
        row = ttk.Frame(p)
        row.pack(anchor="w")
        ttk.Button(row, text="Play to make a save state", command=self.play_for_state).pack(side="left")
        ttk.Button(row, text="Refresh list", command=self._enter_state).pack(side="left", padx=6)
        row = ttk.Frame(p)
        row.pack(anchor="w", pady=12)
        ttk.Label(row, text="Start at").pack(side="left")
        self.state_box = ttk.Combobox(row, state="readonly", width=34)
        self.state_box.pack(side="left", padx=6)
        self.state_box.bind("<<ComboboxSelected>>", lambda _e: self.l.state.set(self.state_box.get()))
        self.state_msg = ttk.Label(p, foreground=color("muted"))
        self.state_msg.pack(anchor="w")
        return p

    def _enter_state(self):
        from src.app import DEFAULT_STATE, state_choices
        vals = state_choices(self.game_id)
        self.state_box["values"] = vals
        if self.l.state.get() in vals:
            self.state_box.set(self.l.state.get())
        else:
            self.state_box.set(DEFAULT_STATE)
            self.l.state.set(DEFAULT_STATE)

    def play_for_state(self):
        before = set(_values(self.state_box))
        self.state_msg.configure(text="Playing... press F5 at the spot, then close the game window.")

        def done(_code):
            if not self.win.winfo_exists():
                return
            self._enter_state()
            new = [s for s in _values(self.state_box) if s not in before]
            if new:
                self.state_box.set(new[-1])
                self.l.state.set(new[-1])
                self.state_msg.configure(text=f"Using your save '{new[-1]}'.", foreground=color("ok"))
            else:
                self.state_msg.configure(text="No new save found (F5 saves while playing).", foreground=color("muted"))
        self.l.refresh_states()
        self.l.manual(on_exit=done, game=self.config_name)

    # ---- 3. rewards -------------------------------------------------------------------------------
    def _page_rewards(self):
        p = ttk.Frame(self.body)
        self._text(p, "The AI learns by chasing points. You can tell it what's good (moving right, scoring) "
                      "and bad (losing a life), or skip this and let it learn by curiosity: it gets points for "
                      "reaching screens it hasn't seen. Curiosity works for any game but learns slower.")
        self.reward_mode = tk.StringVar(value="curiosity")
        ttk.Radiobutton(p, text="Skip: learn by curiosity", value="curiosity", variable=self.reward_mode).pack(
            anchor="w")
        row = ttk.Frame(p)
        row.pack(anchor="w", pady=4)
        ttk.Radiobutton(row, text="Set up rewards:", value="rules", variable=self.reward_mode).pack(side="left")
        tip(ttk.Button(row, text="Find rewards for me...", command=self.find_rewards),
            "Spots the score, how far you got and your lives in the game's memory while you play (or while it "
            "presses random buttons), then you tick which ones to use.").pack(side="left", padx=6)
        tip(ttk.Button(row, text="Open reward editor...", command=self.edit_rewards),
            "A form for what the AI gets points for. 'Find values by playing' in there opens the RAM inspector "
            "to find lives, score or position.").pack(side="left")
        tip(ttk.Radiobutton(p, text="Let the AI find rewards by itself when training starts (best guess)",
                            value="auto", variable=self.reward_mode),
            "Before training, it presses random buttons for a moment, guesses the score, progress and lives, and "
            "saves them as rewards (marked 'found automatically' in Edit rewards). Curiosity stays on in case a "
            "guess is wrong.").pack(anchor="w")
        self.rules_msg = ttk.Label(p, justify="left", foreground=color("muted"), wraplength=560)
        self.rules_msg.pack(anchor="w", pady=10)
        return p

    def _rules(self) -> list[str]:
        from src.config import AUTO_PREFIX, load_config
        from src.tools.config_edit import describe_rule
        name = self.config_name
        if not name or name.startswith(AUTO_PREFIX):
            return []
        try:
            return [describe_rule(r) for r in load_config(name)["reward"]["rules"]]
        except Exception:  # noqa: BLE001
            return []

    def _enter_rewards(self):
        rules = self._rules()
        if rules and not getattr(self, "_rewards_seen", False):
            self.reward_mode.set("rules")
        self._rewards_seen = True
        if rules:
            self.rules_msg.configure(text="This game's rewards:\n  " + "\n  ".join(rules))
        else:
            self.rules_msg.configure(text="No rewards set up yet.")

    def find_rewards(self):
        self.reward_mode.set("rules")
        self.l.select_game(self.config_name)
        self.l.open_reward_finder(self.config_name,
                                  on_saved=lambda _n: self.win.winfo_exists() and self._enter_rewards())

    def edit_rewards(self):
        self.reward_mode.set("rules")
        self.l.select_game(self.config_name)
        self.l.open_reward_editor(on_saved=lambda _n: self.win.winfo_exists() and self._enter_rewards())

    # ---- 4. train ---------------------------------------------------------------------------------
    def _page_train(self):
        from src.ui.options import BUILTIN_PRESETS
        p = ttk.Frame(self.body)
        self._text(p, "All set. Pick how long to train; you can watch it live and stop any time (Stop all saves "
                      "the AI first). Later, continue the run from the Train tab or watch it on Watch agent.")
        row = ttk.Frame(p)
        row.pack(anchor="w")
        ttk.Label(row, text="Preset").pack(side="left")
        names = [*BUILTIN_PRESETS["train"], *self.l.store.presets("train")]
        self.preset = ttk.Combobox(row, values=names, state="readonly", width=28)
        self.preset.set(names[0])
        self.preset.pack(side="left", padx=6)
        self.summary = ttk.Label(p, justify="left", foreground=color("muted"))
        self.summary.pack(anchor="w", pady=12)
        ttk.Button(p, text="Start training", command=self.start, style="Accent.TButton").pack(anchor="w")
        return p

    def _enter_train(self):
        from src.config import AUTO_PREFIX
        name = self.config_name or "?"
        mode = self.reward_mode.get()
        cur = "rewards it finds by itself (+ curiosity)" if mode == "auto" and not self._rules() else \
            "curiosity" if mode == "curiosity" or not self._rules() else "your rewards"
        self.summary.configure(text=f"Game: {name}\nStarts at: {self.l.state.get()}\nLearns from: {cur}" +
                               ("\n(The game appears as retro:... in the list until it has a settings file.)"
                                if name.startswith(AUTO_PREFIX) else ""))

    def start(self):
        self.l.select_game(self.config_name)
        if self.state_box.get():
            self.l.state.set(self.state_box.get())
        self.l.apply_preset("train", self.preset.get())
        self.l.resume_run.set("New run")
        mode = self.reward_mode.get()
        self.l.forms["train"].widgets["curiosity"].value = "only" if mode == "curiosity" else "game"
        self.l.forms["train"].vars["auto_rewards"].set(mode == "auto")
        self.l.tabs.select(0)
        self.win.destroy()
        self.l.train()
