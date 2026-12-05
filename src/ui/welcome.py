"""First-run welcome: what the launcher's buttons do, and a one-click start (wizard or free demo game).

Shown the first time the launcher opens (remembered in launcher_settings.json as "welcome_seen").
Help > About > 'Show the welcome screen again' brings it back.
"""
from __future__ import annotations

from src.ui.theme import color, heading_font

TOUR = [
    ("Add ROMs... / New game wizard...", "Add your games. The wizard walks you through everything step by step."),
    ("Train tab", "Pick a preset and click 'Start training'. You'll see the AI play and a graph of its progress."),
    ("Watch agent tab", "Watch a trained AI play, at any speed, and look at its graphs."),
    ("Play yourself tab", "Play with your keyboard. F5 saves a state you can train from (for example level 2)."),
    ("Edit rewards...", "What the AI gets points for. Optional: games without rewards learn by curiosity."),
    ("Stop all", "Stops everything safely. Training saves the AI first."),
    ("Help (F1)", "Every hotkey, a getting-started guide, and the version number."),
]


class WelcomeWindow:
    def __init__(self, app, on_close=None):
        import tkinter as tk
        from tkinter import ttk

        from src.version import version_string
        self.app = app
        self.on_close = on_close
        self.win = win = tk.Toplevel(app.root)
        win.title("Welcome to RetroMLG")
        win.transient(app.root)
        win.resizable(False, False)
        body = ttk.Frame(win, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="Welcome to RetroMLG", font=heading_font(16)).pack(anchor="w")
        ttk.Label(body, text=f"Version {version_string()}", foreground=color("muted")).pack(anchor="w")
        ttk.Label(body, wraplength=560, justify="left", text=(
            "Teach an AI to play retro games, watch it learn, and play them yourself. "
            "Here's what the buttons do:")).pack(anchor="w", pady=(10, 6))
        grid = ttk.Frame(body)
        grid.pack(fill="x")
        for i, (what, does) in enumerate(TOUR):
            ttk.Label(grid, text=what, font=("TkDefaultFont", 9, "bold")).grid(row=i, column=0, sticky="nw",
                                                                                 pady=2, padx=(0, 12))
            ttk.Label(grid, text=does, wraplength=360, justify="left").grid(row=i, column=1, sticky="w", pady=2)
        ttk.Label(body, wraplength=560, justify="left", foreground=color("muted"), text=(
            "Tip: hover over anything (or its (?) icon) for an explanation.")).pack(anchor="w", pady=(10, 4))

        ttk.Label(body, text="How do you want to start?", font=("TkDefaultFont", 10, "bold")).pack(anchor="w",
                                                                                                pady=(10, 4))
        row = ttk.Frame(body)
        row.pack(fill="x")
        b = ttk.Button(row, text="Add my first game (wizard)", command=self.wizard, style="Accent.TButton")
        b.pack(side="left", ipadx=8, ipady=3)
        b.focus_set()
        ttk.Button(row, text="Try the free demo game", command=self.demo).pack(side="left", padx=8, ipady=3)
        ttk.Button(row, text="Look around first", command=self.close).pack(side="left", ipady=3)

        self.show_again = tk.BooleanVar(value=False)
        ttk.Checkbutton(body, text="Show this every time RetroMLG starts", variable=self.show_again).pack(
            anchor="w", pady=(12, 0))
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.bind("<Escape>", lambda _e: self.close())

    def close(self):
        self.app.store.set("welcome_seen", not self.show_again.get())
        self.app.store.save()
        self.win.destroy()
        if self.on_close:
            self.on_close()

    def wizard(self):
        self.close()
        self.app.open_wizard()

    def demo(self):
        """Select Airstriker (ships free with RetroMLG) on the Train tab with the Quick test preset."""
        self.close()
        app = self.app
        demo = next((c for c in app.game_names() if "Airstriker" in c), None)
        if demo:
            app.select_game(demo)
        app.tabs.select(0)
        quick = next((n for n in app._preset_names("train")[0] if n.startswith("Quick test")), None)
        if quick:
            app.apply_preset("train", quick)
        app.write("Demo ready: Airstriker with the Quick test preset. Click 'Start training' to watch the AI learn "
                  "(a few minutes).\n")
