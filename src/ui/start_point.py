"""Explicit start selection shared by the launcher, wizard and checkpoint manager."""
from __future__ import annotations

import tkinter as tk
import zlib
from pathlib import Path
from tkinter import ttk

from src.env.states import as_list, find_state, game_dir, list_states, read_state
from src.ui import theme


def capture(app, config, done, state=None):
    """Accept only a save reported by the player we just opened."""
    result = []

    def line(text):
        if text.startswith("START_POINT "):
            result.append(text.split(" ", 1)[1].strip())
            return False

    args = ["--state", state] if state else []
    return app.start("Set starting point", "manual", "--config", config, "--pick-start", *args, on_line=line,
                     on_exit=lambda code: done(result[-1] if code == 0 and result else None))


def check_start(game, names):
    if not names:
        raise ValueError("Select a save or play to a starting point first.")
    for name in names:
        if "," in name or not read_state(find_state(game, name)):
            raise ValueError("Choose a nonempty save with no commas in its path.")


class StartPoint:
    def __init__(self, app, cfg, config, launch, preferred=None, resume=False):
        self.app, self.game, self.config, self.launch = app, cfg["game"], config, launch
        self.win = win = tk.Toplevel(app.root)
        win.transient(app.root)
        win.title("Training start")
        win.resizable(False, False)
        body = ttk.Frame(win, padding=22)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Where should the AI start?", font=theme.heading_font(14)).pack(anchor="w")
        self.subtitle = ttk.Label(body, text=f"{self.game}    /    Every attempt starts here.", style="Muted.TLabel")
        self.subtitle.pack(anchor="w", pady=(4, 18))
        self.resume = resume
        self.practice = None
        self.body = body
        self.box = ttk.Combobox(body, state="readonly", width=52)
        self.box.pack(fill="x")
        self.box.bind("<<ComboboxSelected>>", lambda e: self.change())
        self.note = ttk.Label(body, text="", wraplength=440)
        self.note.pack(anchor="w", pady=(5, 12))
        ttk.Separator(body).pack(fill="x", pady=6)
        self.play = ttk.Button(body, text="Play to a new starting point", command=self.capture)
        self.play.pack(anchor="w", pady=(8, 5))
        ttk.Label(body, text="Press Enter to start and use the arrows, Z and X to play.\n"
                  "F5 saves this position and returns here. Esc cancels.", style="Muted.TLabel").pack(anchor="w")
        row = ttk.Frame(body)
        row.pack(fill="x", pady=(20, 0))
        self.cancel = ttk.Button(row, text="Cancel", command=win.destroy)
        self.cancel.pack(side="left")
        self.confirm = ttk.Button(row, text="Continue training" if resume else "Start training",
                                  command=self.accept, style="Accent.TButton")
        self.confirm.pack(side="right")
        self.options = {"Choose a starting point...": []}
        saved = as_list(cfg.get("state"))
        if saved and (resume or len(saved) > 1 or Path(saved[0]).suffix == ".state"):
            title = "Last training start" if resume else "Configured start"
            self.options[title + "  /  " + ", ".join(Path(p).stem for p in saved)] = saved
        self.populate(preferred)
        win.update_idletasks()
        x = app.root.winfo_rootx() + (app.root.winfo_width() - win.winfo_reqwidth()) // 2
        y = app.root.winfo_rooty() + (app.root.winfo_height() - win.winfo_reqheight()) // 2
        win.geometry(f"+{max(0,x)}+{max(0,y)}")
        win.bind("<Escape>", lambda e: win.destroy())
        win.grab_set()

    def enable_practice(self):
        self.win.title("Platformer training")
        self.subtitle.configure(text="Primary start for validation and full attempts. Use a playable level.")
        self.confirm.configure(text="Check and train" if not self.resume else "Check and continue")
        panel = ttk.Frame(self.body)
        panel.pack(fill="x", before=self.confirm.master, pady=(12, 0))
        ttk.Label(panel, text="Practice difficult sections (optional)", font=theme.heading_font(10)).pack(anchor="w")
        ttk.Label(panel, text="Select extra saves. Practice fades out for the final 20% of training.\n"
                  "Only new ground earns points. Death or 5 seconds stuck ends a try.",
                  style="Muted.TLabel").pack(anchor="w", pady=4)
        self.practice = tk.Listbox(panel, height=4, selectmode="multiple", exportselection=False,
                                   bg=theme.color("field"), fg=theme.color("fg"),
                                   selectbackground=theme.color("accent"), selectforeground=theme.color("accent_fg"),
                                   relief="flat", highlightthickness=1, highlightbackground=theme.color("border"))
        self.practice.pack(fill="x")
        self.fill_practice()
        self.win.update_idletasks()
        self.win.geometry(f"+{max(0,self.win.winfo_x())}+{max(0,(self.win.winfo_screenheight()-self.win.winfo_reqheight())//2)}")

    def fill_practice(self):
        if self.practice is None:
            return
        self.practice.delete(0, "end")
        for name in list_states(self.game):
            self.practice.insert("end", name)

    def populate(self, selected=None):
        self.fill_practice()
        for name in list_states(self.game):
            if [name] in self.options.values():
                continue
            own = game_dir(self.game) / (name + ".state")
            group = "My save" if own.is_file() else "Included save"
            self.options[f"{group}  /  {name}"] = [name]
        self.box.configure(values=list(self.options))
        self.box.current(next((i for i, names in enumerate(self.options.values()) if names == [selected]), 0))
        self.change()

    def change(self):
        ready = bool(self.options.get(self.box.get()))
        self.play.configure(text="Play from this save" if len(self.options.get(self.box.get(), [])) == 1
                            else "Play to a new starting point")
        self.confirm.configure(state="normal" if ready else "disabled")
        self.note.configure(text="Ready to train from this save." if ready else "Select an existing save or play below.",
                            style="Ok.TLabel" if ready else "Muted.TLabel")

    def capture(self):
        def done(name):
            if not self.win.winfo_exists():
                return
            self.box.configure(state="readonly")
            self.play.configure(state="normal")
            self.win.lift()
            self.populate(name)
            if not name:
                self.note.configure(text="No position saved. Choose a save or try again.", style="Muted.TLabel")
        selected = self.options.get(self.box.get(), [])
        capture(self.app, self.config, done, selected[0] if len(selected) == 1 else None)
        self.confirm.configure(state="disabled")
        self.play.configure(state="disabled")
        self.box.configure(state="disabled")
        self.note.configure(text="Playing… Press F5 in the game to save your position.")

    def accept(self):
        names = list(self.options.get(self.box.get(), []))
        if self.practice is not None and names:
            for i in self.practice.curselection():
                state = self.practice.get(i)
                if state not in names:
                    names.append(state)
        try:
            check_start(self.game, names)
        except (OSError, EOFError, ValueError, zlib.error) as e:
            self.note.configure(text=f"Cannot use this save. {e}", style="Err.TLabel")
            return
        self.win.destroy()
        self.launch(names)
