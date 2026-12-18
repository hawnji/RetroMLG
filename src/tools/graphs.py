"""Live training graphs for a run: episode reward and length over timesteps, refreshed while training.

    python -m src.tools.graphs --run runs/SuperMarioBros-Nes/20261204-120000
    python -m src.tools.graphs --run ... --text        # print a summary instead of opening a window

Reads the run's monitor CSVs (written as episodes finish), so it works for a run that is still training,
needs nothing beyond tkinter, and works in the exe. Source installs also log to TensorBoard:
    tensorboard --logdir runs
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from src.runs import Episodes, load_episodes, rolling_mean

# Single-series charts: one blue, raw episodes as a light tint, the rolling mean as the solid line.
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e8e8e8"
BLUE, BLUE_LIGHT = "#257de0", "#b9d5f5"
FONT = "Segoe UI"
REFRESH_MS = 2000


def smooth_window(n: int) -> int:
    return int(min(100, max(5, n // 20)))


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if not math.isfinite(lo) or not math.isfinite(hi):
        return []
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step) * step
    return [start + i * step for i in range(int((hi - start) / step) + 1)]


def fmt_num(v: float) -> str:
    a = abs(v)
    if a >= 1e6:
        return f"{v / 1e6:g}M"
    if a >= 1e3:
        return f"{v / 1e3:g}k"
    return f"{v:g}" if a >= 1 or v == 0 else f"{v:.2g}"


def summary(ep: Episodes) -> dict:
    if not len(ep):
        return {"episodes": 0}
    w = min(100, len(ep))
    return {"episodes": len(ep), "timesteps": int(ep.steps[-1]), "best_reward": float(ep.rewards.max()),
            f"mean_reward_last_{w}": float(ep.rewards[-w:].mean()),
            f"mean_length_last_{w}": float(ep.lengths[-w:].mean())}


class Chart:
    """One line chart on a tk Canvas: faint raw points + a rolling-mean line, with hover readout."""
    PAD_L, PAD_R, PAD_T, PAD_B = 58, 16, 28, 26

    def __init__(self, parent, title: str, height: int = 220):
        import tkinter as tk
        self.title = title
        self.canvas = tk.Canvas(parent, height=height, bg=SURFACE, highlightthickness=0)
        self.canvas.bind("<Configure>", lambda _e: self.draw())
        self.canvas.bind("<Motion>", self._hover)
        self.canvas.bind("<Leave>", lambda _e: self.canvas.delete("hover"))
        self.x = self.y = self.avg = np.zeros(0)
        self.window, self.sessions = 0, []

    def set_data(self, x, y, window: int, sessions=()):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.window, self.sessions = window, list(sessions)
        self.avg = rolling_mean(self.y, window)
        self.draw()

    def _scale(self):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        x0, x1 = 0.0, float(self.x[-1]) if len(self.x) else 1.0
        lo, hi = (float(self.y.min()), float(self.y.max())) if len(self.y) else (0.0, 1.0)
        if hi - lo < 1e-9:
            lo, hi = lo - 1, hi + 1
        pad = (hi - lo) * 0.05
        lo, hi = lo - pad, hi + pad
        pw, ph = max(1, w - self.PAD_L - self.PAD_R), max(1, h - self.PAD_T - self.PAD_B)
        sx = lambda v: self.PAD_L + (v - x0) / max(1e-9, x1 - x0) * pw  # noqa: E731
        sy = lambda v: self.PAD_T + (hi - v) / (hi - lo) * ph  # noqa: E731
        return sx, sy, (x0, x1, lo, hi), (w, h)

    def draw(self):
        c = self.canvas
        c.delete("all")
        sx, sy, (x0, x1, lo, hi), (w, h) = self._scale()
        label = self.title + (f"   /   {self.window}-attempt average" if len(self.y) else "")
        c.create_text(self.PAD_L, 6, anchor="nw", text=label, fill=TEXT, font=(FONT, 10, "bold"))
        for t in nice_ticks(lo, hi, 5):
            y = sy(t)
            c.create_line(self.PAD_L, y, w - self.PAD_R, y, fill=GRID)
            c.create_text(self.PAD_L - 6, y, anchor="e", text=fmt_num(t), fill=TEXT_2, font=(FONT, 8))
        for t in nice_ticks(x0, x1, 6):
            c.create_text(sx(t), h - self.PAD_B + 6, anchor="n", text=fmt_num(t), fill=TEXT_2,
                          font=(FONT, 8))
        c.create_line(self.PAD_L, h - self.PAD_B, w - self.PAD_R, h - self.PAD_B, fill=TEXT_2)
        if not len(self.y):
            c.create_text(w / 2, h / 2, text="No finished episodes yet", fill=TEXT_2, font=(FONT, 10))
            return
        for s in self.sessions:
            c.create_line(sx(s), self.PAD_T, sx(s), h - self.PAD_B, fill=TEXT_2, dash=(3, 3))
            c.create_text(sx(s) + 3, self.PAD_T, anchor="nw", text="resumed", fill=TEXT_2, font=(FONT, 8))
        stride = max(1, len(self.y) // 3000)
        for xv, yv in zip(self.x[::stride], self.y[::stride]):
            px, py = sx(xv), sy(yv)
            c.create_oval(px - 1.5, py - 1.5, px + 1.5, py + 1.5, fill=BLUE_LIGHT, outline="")
        stride = max(1, len(self.avg) // max(1, w))
        pts = [v for xv, yv in zip(self.x[::stride], self.avg[::stride]) for v in (sx(xv), sy(yv))]
        if len(pts) >= 4:
            c.create_line(*pts, fill=BLUE, width=2, capstyle="round", joinstyle="round")
        c.create_text(w - self.PAD_R, 6, anchor="ne", fill=TEXT, font=(FONT, 9),
                      text=f"latest avg {self.avg[-1]:.1f}")

    def _hover(self, ev):
        c = self.canvas
        c.delete("hover")
        if not len(self.x) or ev.x < self.PAD_L:
            return
        sx, sy, (x0, x1, _, _), (w, h) = self._scale()
        xv = x0 + (ev.x - self.PAD_L) / max(1, w - self.PAD_L - self.PAD_R) * (x1 - x0)
        i = int(min(len(self.x) - 1, np.searchsorted(self.x, xv)))
        px = sx(self.x[i])
        c.create_line(px, self.PAD_T, px, h - self.PAD_B, fill=TEXT_2, tags="hover")
        c.create_oval(px - 4, sy(self.avg[i]) - 4, px + 4, sy(self.avg[i]) + 4, fill=BLUE, outline=SURFACE,
                      width=2, tags="hover")
        text = f"step {int(self.x[i]):,}\nepisode {i + 1:,}: {self.y[i]:.1f}\navg {self.avg[i]:.1f}"
        tx = px + 10 if px < w - 150 else px - 10
        t = c.create_text(tx, self.PAD_T + 8, anchor="nw" if tx > px else "ne", text=text, fill=TEXT,
                          font=(FONT, 9), tags="hover")
        x_a, y_a, x_b, y_b = c.bbox(t)
        r = c.create_rectangle(x_a - 5, y_a - 4, x_b + 5, y_b + 4, fill=SURFACE, outline=GRID, tags="hover")
        c.tag_lower(r, t)


def use_theme(root=None) -> None:
    """Draw in the launcher's look (RETROMLG_THEME, set by the launcher) when there is one.
    `root`: a fresh Tk root to style (graphs opened as their own process)."""
    import os
    from src.ui import theme
    global SURFACE, TEXT, TEXT_2, GRID, BLUE, BLUE_LIGHT, FONT
    if root is not None and os.environ.get("RETROMLG_THEME"):
        theme.load_fonts()
        theme.apply(root, os.environ["RETROMLG_THEME"])
    t = theme.current
    if t is None:
        return
    SURFACE, TEXT, TEXT_2, GRID = t.panel, t.fg, t.muted, t.field
    BLUE, BLUE_LIGHT = t.link, _mix(t.link, t.panel, 0.35)
    FONT = theme.font(t.body)[0]


def _mix(a: str, b: str, k: float) -> str:
    """Colour k of the way from b to a (hex strings)."""
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#" + "".join(f"{round(y + (x - y) * k):02x}" for x, y in zip(ca, cb))


def read_records(file):
    """A concurrent writer can leave the last record incomplete until the next refresh."""
    rows = []
    if file.exists():
        with file.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    return rows


class GraphWindow:
    """Toplevel (or root) window with the run's charts; re-reads the run every REFRESH_MS while open."""

    def __init__(self, run: Path, master=None):
        import tkinter as tk
        from tkinter import ttk
        self.run = Path(run)
        if master is None:
            master = getattr(tk, "_default_root", None)
        self.win = tk.Toplevel(master) if master is not None else tk.Tk()
        self._timer = None
        self.win.bind("<Destroy>", self._destroyed, add="+")
        use_theme(self.win if master is None else None)
        self.win.title(f"RetroMLG graphs: {self.run.parent.name}/{self.run.name}")
        self.win.configure(bg=SURFACE)
        self.win.minsize(680, 480)
        self.win.geometry("780x540")
        self.stats = ttk.Label(self.win, text="", background=SURFACE, foreground=TEXT, padding=(10, 8))
        self.stats.pack(fill="x")
        self.goal_stats = ttk.Label(self.win, background=SURFACE, foreground=BLUE, padding=(10, 4))
        self.metrics = ttk.Frame(self.win)
        self.choice = ttk.Combobox(self.metrics, values=["Distance and idle time", "Deaths and completions",
                                                         "Reward and duration"], state="readonly", width=27)
        self.choice.current(0)
        self.choice.pack(side="left", padx=10, pady=3)
        self.choice.bind("<<ComboboxSelected>>", lambda e: self.change_chart())
        self.check = ttk.Label(self.metrics)
        self.check.pack(side="left", padx=6)
        self.reward = Chart(self.win, "Reward per attempt")
        self.reward.canvas.pack(fill="both", expand=True, padx=8)
        self.length = Chart(self.win, "Steps per attempt", height=160)
        self.length.canvas.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        ttk.Label(self.win, text="Training steps   •   Dots show attempts   •   Hover over a chart for details",
                  background=SURFACE, foreground=TEXT_2, padding=(14, 6)).pack(fill="x")
        self.alive = True
        self.win.protocol("WM_DELETE_WINDOW", self.close)
        self._sig = None
        self._timer = self.win.after_idle(self.refresh)

    def _signature(self):
        files = list((self.run / "monitor").rglob("*.monitor.csv"))
        files.extend(self.run.glob("*.jsonl"))
        return tuple(sorted((str(p), p.stat().st_size) for p in files))

    def change_chart(self):
        self._sig = None
        self.refresh()

    def platform_charts(self):
        rows = [r for r in read_records(self.run / "platform.jsonl") if not r["start"]]
        if not rows:
            return
        if not self.metrics.winfo_manager():
            self.metrics.pack(fill="x", after=self.stats)
        tests = read_records(self.run / "evaluation.jsonl")
        if tests:
            self.check.configure(text=f"Latest check   {tests[-1]['distance']:.0f} px   /   {tests[-1]['event']}")
        recent = rows[-100:]
        n = len(recent)
        self.stats.configure(text=f"Primary start   /   {len(rows):,} attempts    Last {n}    "
                             f"{sum(r['reason']=='death' for r in recent)} deaths    "
                             f"{sum(r['reason']=='stall' for r in recent)} stalls    "
                             f"{sum(r['success'] for r in recent)/n:.0%} finished")
        x = [r["step"] for r in rows]
        mode = self.choice.current()
        if mode == 0:
            charts = [("New ground (pixels)", [r["distance"] for r in rows]),
                      ("Time without progress (seconds)", [r["idle"] for r in rows])]
        elif mode == 1:
            charts = [("Death rate (%)", [100*(r["reason"] == "death") for r in rows]),
                      ("Completion rate (%)", [100*r["success"] for r in rows])]
        else:
            return
        for chart, (title, values) in zip((self.reward, self.length), charts):
            chart.title = title
            chart.set_data(x, values, smooth_window(len(rows)))

    def _destroyed(self, event):
        if event.widget == self.win:
            self.alive = False
            self._cancel()

    def _cancel(self):
        if self._timer is not None:
            self.win.after_cancel(self._timer)
            self._timer = None

    def refresh(self):
        if not self.alive:
            return
        self._cancel()
        self._timer = self.win.after(REFRESH_MS, self.refresh)
        try:
            sig = self._signature()
        except OSError:
            sig = None
        if sig != self._sig:
            self._sig = sig
            from src.rewards.goals import summary as goal_summary
            report = goal_summary(self.run / "goals.jsonl")
            if report:
                self.goal_stats.configure(text=report)
                if not self.goal_stats.winfo_manager():
                    self.goal_stats.pack(fill="x", after=self.stats)
            ep = load_episodes(self.run)
            win = smooth_window(len(ep))
            self.reward.title, self.length.title = "Reward per attempt", "Steps per attempt"
            self.reward.set_data(ep.steps, ep.rewards, win, ep.sessions)
            self.length.set_data(ep.steps, ep.lengths, win, ep.sessions)
            s = summary(ep)
            self.stats.configure(text="No finished episodes yet. The graphs update as training runs."
                                 if not s["episodes"] else
                                 f"{s['episodes']:,} attempts      {s['timesteps']:,} steps      "
                                 f"Best reward  {s['best_reward']:.1f}      Recent average  {ep.rewards[-100:].mean():.1f}")

            if (self.run / "platform.jsonl").exists():
                self.platform_charts()

    def close(self):
        if self.alive:
            self.alive = False
            self._cancel()
            self.win.destroy()


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True, help="run dir, e.g. runs/SuperMarioBros-Nes/20261204-120000")
    p.add_argument("--text", action="store_true", help="print a summary and exit (no window)")
    a = p.parse_args(argv)
    run = Path(a.run)
    if not (run / "monitor").exists():
        raise SystemExit(f"not a run dir: {run}")
    s = summary(load_episodes(run))
    if a.text:
        for k, v in s.items():
            print(f"{k}: {v:,.1f}" if isinstance(v, float) else f"{k}: {v:,}")
        return s
    GraphWindow(run).win.mainloop()
    return s


if __name__ == "__main__":
    main()
