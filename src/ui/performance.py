"""Rolling hardware history. Only the main window schedules samples and redraws."""
import time
import tkinter as tk
from collections import deque
from tkinter import ttk

from src.ui import theme


class Performance:
    def __init__(self, app):
        self.app = app
        self.history = deque(maxlen=960)
        self.win = None
        self.speed = None
        self.last = None

    def record(self, sample):
        if sample is self.last:
            return
        self.last = sample
        now = time.monotonic()
        speed = self.speed[1] if self.speed and now - self.speed[0] < 5 else None
        rows = [*sample.meters(), ("Training speed", f"{speed:,} steps/s" if speed is not None else "Idle", speed)]
        self.history.append((now, rows))
        if self.win:
            self.draw()

    def show(self):
        if self.win:
            self.win.deiconify()
            self.win.lift()
            return
        self.win = win = tk.Toplevel(self.app.root)
        win.title("System performance")
        win.geometry("800x650")
        win.minsize(660, 520)
        win.bind("<Destroy>", self.closed)
        win.bind("<Escape>", lambda e: win.destroy())
        header = ttk.Frame(win, padding=(18, 14))
        header.pack(fill="x")
        ttk.Label(header, text="Performance", font=theme.heading_font(15)).pack(side="left")
        self.span = ttk.Combobox(header, state="readonly", width=14, values=["1 minute", "5 minutes", "15 minutes"])
        self.span.current(0)
        self.span.pack(side="right")
        self.span.bind("<<ComboboxSelected>>", lambda e: self.draw())
        self.caption = ttk.Label(win, style="Muted.TLabel", text="Waiting for hardware readings...")
        self.caption.pack(anchor="w", padx=18)
        body = ttk.Frame(win, padding=10)
        body.pack(fill="both", expand=True)
        self.tiles = []
        for i in range(5):
            tile = tk.Canvas(body, bg=self.app.theme.header, highlightthickness=0, width=220, height=125)
            tile.grid(row=i//2, column=i%2, columnspan=2 if i == 4 else 1, sticky="nsew", padx=5, pady=5)
            tile.bind("<Configure>", lambda e, index=i: self.draw(index))
            tile.bind("<Motion>", lambda e, index=i: self.draw(index, e.x))
            tile.bind("<Leave>", lambda e, index=i: self.draw(index))
            self.tiles.append(tile)
        for i in range(3):
            body.rowconfigure(i, weight=1)
        for i in range(2):
            body.columnconfigure(i, weight=1, uniform="tile")
        ttk.Label(win, style="Muted.TLabel", text="System-wide usage   /   Hover to inspect   /   Gaps mean no reading").pack(
            anchor="w", padx=16, pady=(0, 12))
        self.draw()

    def closed(self, event):
        if event.widget == self.win:
            self.win = None
            self.tiles = []

    def draw(self, index=None, cursor=None):
        if not self.win or not self.history:
            return
        if index is None:
            self.caption.configure(text=self.last.gpu.name)
            for i in range(len(self.tiles)):
                self.draw(i)
            return
        c, th = self.tiles[index], self.app.theme
        w, h = c.winfo_width(), c.winfo_height()
        if w < 100 or h < 85:
            return
        c.delete("all")
        color = (th.link, th.accent, th.ok, th.header_fg, th.link)[index]
        end = self.history[-1][0]
        span = (60, 300, 900)[self.span.current()]
        data = [(t, rows[index]) for t, rows in self.history if t >= end - span]
        values = [row[2] for _, row in data if row[2] is not None]
        maximum = max(values, default=0)
        scale = 100 if index < 4 else max(1, maximum * 1.08)
        l, r, top, bottom = 16, w-16, 52, h-24
        for fraction in (0, .5, 1):
            y = bottom - (bottom-top)*fraction
            c.create_line(l, y, r, y, fill=th.border)
        def x(t):
            return r - (end-t) / span * (r-l)
        prev = None
        for t, (_, _, val) in data:
            if val is None:
                prev = None
                continue
            point = (x(t), bottom - (bottom-top) * min(1, val/scale))
            if prev:
                c.create_line(*prev, *point, fill=color, width=2)
            prev = point
        if prev:
            a, b = prev
            c.create_oval(a-3, b-3, a+3, b+3, fill=color, outline="")
        t, (name, text, _) = data[-1] if cursor is None else min(data, key=lambda row: abs(x(row[0])-cursor))
        if cursor is not None:
            c.create_line(x(t), top, x(t), bottom, fill=th.header_fg, dash=(2, 3))
        c.create_text(l, 16, anchor="w", text=name.upper(), fill=color, font=("Segoe UI", 9, "bold"))
        c.create_text(l, 36, anchor="w", text=text, fill=th.header_fg, font=("Segoe UI", 12, "bold"))
        if values:
            suffix = "%" if index < 4 else "/s"
            c.create_text(r, 16, anchor="e", fill=th.header_muted, font=("Segoe UI", 9),
                          text=f"Avg {sum(values)/len(values):,.0f}{suffix}   Peak {maximum:,.0f}{suffix}")
        for px, label, anchor in [(l, f"{span//60} min ago", "w"), (r, "Now" if cursor is None else f"{end-t:.0f}s ago", "e")]:
            c.create_text(px, h-12, anchor=anchor, text=label, fill=th.header_muted, font=("Segoe UI", 9))
