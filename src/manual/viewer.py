"""pygame window that tiles 1..16 emulator screens. Shared by manual, play and train --watch.

Views (V cycles them while running):
  grid       every instance the same size
  spotlight  the best running instance large, the rest small beside it
  solo       only the best running instance
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

MAX_W, MAX_H = 1600, 960
VIEWS = ("grid", "spotlight", "solo")


def pick_best(returns, active=None, current: int | None = None) -> int:
    """Index of the best running instance: highest current episode return among active ones.
    Keeps `current` on ties so the spotlight doesn't flicker between equal instances."""
    r = np.asarray(returns, dtype=float)
    ok = np.ones(len(r), bool) if active is None else np.asarray(active, bool)
    if not ok.any():
        ok = np.ones(len(r), bool)
    r = np.where(ok, r, -np.inf)
    best = int(np.argmax(r))
    if current is not None and 0 <= current < len(r) and ok[current] and r[current] >= r[best]:
        return current
    return best


class GridViewer:
    def __init__(self, n: int, frame_shape: tuple[int, int], title: str = "RetroMLG",
                 scale: float | None = None, view: str = "grid"):
        pygame.init()
        if view not in VIEWS:
            raise ValueError(f"view must be one of {VIEWS}")
        self.n = n
        self.frame_wh = (frame_shape[1], frame_shape[0])
        self.scale = scale
        self.title = title
        pygame.display.set_caption(title)
        self._caption, self._caption_t = title, 0.0
        self.pacer = FramePacer()
        self.closed = False
        self.paused = False
        self.hidden = False  # 'H' stops drawing (max training speed) but keeps the window responsive
        self.focus = 0       # instance shown large in spotlight/solo views
        self.notice = ""     # hint drawn at the top of the main tile (e.g. "AI still learning")
        self.panel_w = 0     # width of a text side panel on the right (RAM inspector), 0 = none
        self.keys_enabled = True  # False while a text prompt has the keyboard (SPACE/H/V/ESC ignored)
        self.set_view(view)

    def set_panel(self, width: int) -> None:
        if width != self.panel_w:
            self.panel_w = width
            self.set_view(self.view)

    def set_view(self, view: str) -> None:
        """Lay out the window for `view`; rects[i] is where instance i is drawn (None = not shown)."""
        self.view = view
        fw, fh = self.frame_wh
        n = self.n if view == "grid" else 1
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        scale = self.scale or min(3.0, MAX_W / (fw * cols), MAX_H / (fh * rows))
        tile = (max(1, int(fw * scale)), max(1, int(fh * scale)))
        win = [tile[0] * cols, tile[1] * rows]
        self.cells = [(i % cols * tile[0], i // cols * tile[1], *tile) for i in range(n)]
        if view == "spotlight" and self.n > 1:
            # Big tile on the left, the other n-1 in a column strip (2 columns past 4) on the right.
            k = self.n - 1
            scols = 1 if k <= 4 else 2
            srows = math.ceil(k / scols)
            big = (self.scale or min(3.0, MAX_W * 0.75 / fw, MAX_H / fh))
            bw, bh = int(fw * big), int(fh * big)
            ss = min(big / 2, bh / (srows * fh), (MAX_W - bw) / (scols * fw))
            sw, sh = max(1, int(fw * ss)), max(1, int(fh * ss))
            self.cells = [(0, 0, bw, bh)] + [(bw + j % scols * sw, j // scols * sh, sw, sh) for j in range(k)]
            win = [bw + scols * sw, bh]
        self.game_w = win[0]
        if self.panel_w:
            win = [win[0] + self.panel_w, max(win[1], 560)]
        self.screen = pygame.display.set_mode(tuple(win))
        self.panel_font = pygame.font.SysFont("consolas,dejavusansmono,menlo,couriernew,monospace", 15)
        self.font = pygame.font.Font(None, max(14, self.cells[-1][3] // 10))
        self.big_font = pygame.font.Font(None, max(16, self.cells[0][3] // 14))

    def _rects(self) -> list:
        """Screen rect per instance index for the current view and focus."""
        if self.view == "grid":
            return list(self.cells)
        rects = [None] * self.n
        rects[self.focus] = self.cells[0]
        if self.view == "spotlight":
            others = [i for i in range(self.n) if i != self.focus]
            for i, cell in zip(others, self.cells[1:]):
                rects[i] = cell
        return rects

    def poll(self) -> list:
        """Handle window events. Returns the events so callers can read their own keys."""
        events = pygame.event.get()
        for ev in events:
            if ev.type == pygame.QUIT:
                self.closed = True
            elif not self.keys_enabled:
                continue
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                self.closed = True
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_h:
                self.hidden = not self.hidden
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_v and self.n > 1:
                self.set_view(VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)])
        return events

    def smooth_set(self, limit: int = 4) -> set[int]:
        """Instances drawn large enough to be worth showing every frame (see take_frames)."""
        if self.view == "grid":
            return set(range(self.n)) if self.n <= limit else set()
        return {self.focus}

    def show(self, frames: list[np.ndarray], labels: list[str] | None = None, status: str = "",
             focus: int | None = None, dim: list[bool] | None = None, panel: list | None = None,
             banner: str = "", progress: float | None = None) -> None:
        """Draw frames. `focus` = instance for the big tile (spotlight/solo); `dim[i]` greys out
        instance i (e.g. finished and waiting in sync mode); `panel` = (text, rgb) lines for the side panel;
        `banner` = message across the middle of the game area, with a bar when `progress` (0..1) is given."""
        if focus is not None and 0 <= focus < self.n:
            self.focus = focus
        if self.hidden:
            self.screen.fill((0, 0, 0))
            self._text("drawing paused (H) - running at full speed", (8, 8))
        elif frames:
            if self.view != "grid":
                self.screen.fill((0, 0, 0))
            for i, rect in enumerate(self._rects()):
                if rect is None or i >= len(frames):
                    continue
                x, y, w, h = rect
                surf = pygame.surfarray.make_surface(np.ascontiguousarray(frames[i].swapaxes(0, 1)))
                self.screen.blit(pygame.transform.scale(surf, (w, h)), (x, y))
                if dim and i < len(dim) and dim[i]:
                    shade = pygame.Surface((w, h))
                    shade.set_alpha(140)
                    self.screen.blit(shade, (x, y))
                if self.notice and i == (self.focus if self.view != "grid" else 0):
                    self._text(self.notice, (x + 4, y + 4))
                big = self.view != "grid" and i == self.focus
                if big:
                    pygame.draw.rect(self.screen, (255, 215, 0), (x, y, w, h), 3)
                text = (labels[i] if labels and i < len(labels) else "") or ""
                if big and self.n > 1:
                    text = f"BEST  {text}"
                if text:
                    font = self.big_font if big else self.font
                    self._text(text, (x + 4, y + h - font.get_height() - 4), font)
        if banner:
            self._banner(banner, progress)
        if self.panel_w:
            x0 = self.game_w
            self.screen.fill((18, 18, 24), (x0, 0, self.panel_w, self.screen.get_height()))
            y = 6
            for text, color in panel or []:
                if text:
                    self.screen.blit(self.panel_font.render(text, True, color), (x0 + 8, y))
                y += self.panel_font.get_linesize()
        self._set_caption(f"{self.title}  {status}".strip())
        pygame.display.flip()

    def _set_caption(self, caption: str) -> None:
        # Changing the title is a slow, synchronous call on Windows; the status text changes every
        # frame, so only push it a few times a second.
        now = time.perf_counter()
        if caption != self._caption and now - self._caption_t >= 0.25:
            pygame.display.set_caption(caption)
            self._caption, self._caption_t = caption, now

    def _banner(self, text: str, progress: float | None) -> None:
        w, h = self.game_w, self.screen.get_height()
        img = self.big_font.render(text, True, (255, 255, 255))
        bw = min(w - 20, max(img.get_width() + 40, w // 2))
        bh = img.get_height() + (34 if progress is not None else 20)
        x, y = (w - bw) // 2, (h - bh) // 2
        bg = pygame.Surface((bw, bh))
        bg.fill((10, 10, 30))
        bg.set_alpha(200)
        self.screen.blit(bg, (x, y))
        self.screen.blit(img, (x + (bw - img.get_width()) // 2, y + 10))
        if progress is not None:
            bar = (x + 20, y + bh - 18, bw - 40, 8)
            pygame.draw.rect(self.screen, (70, 70, 90), bar)
            pygame.draw.rect(self.screen, (255, 215, 0),
                             (bar[0], bar[1], int(bar[2] * max(0.0, min(1.0, progress))), bar[3]))

    def _text(self, s: str, pos, font=None) -> None:
        img = (font or self.font).render(s, True, (255, 255, 0))
        bg = pygame.Surface((img.get_width() + 4, img.get_height() + 2))
        bg.set_alpha(150)
        self.screen.blit(bg, (pos[0] - 2, pos[1] - 1))
        self.screen.blit(img, pos)

    def tick(self, fps: float) -> None:
        """Throttle to `fps` (0 = uncapped)."""
        self.pacer.wait(fps)

    def close(self) -> None:
        pygame.display.quit()


class FramePacer:
    """Steady frame timing. pygame's Clock.tick sleeps in whole milliseconds and restarts from 'now'
    each frame, so every late wake-up is added on top (uneven frames, slower than asked, worst on
    Windows). This keeps a running deadline instead: sleep until just before it, then spin the last
    bit, so frames land evenly and the average rate is exact."""

    SPIN = 0.0015  # seconds before the deadline when sleeping stops and spinning starts

    def __init__(self):
        self.deadline = None
        self.dt = 0.0

    def wait(self, fps: float) -> None:
        now = time.perf_counter()
        if fps <= 0:
            self.deadline = None
            return
        dt = 1.0 / fps
        if self.deadline is None or dt != self.dt or now - self.deadline > 0.1:
            self.deadline = now  # first frame, speed change, or fell far behind: start over from now
        self.dt = dt
        self.deadline += dt
        left = self.deadline - now
        if left > self.SPIN:
            time.sleep(left - self.SPIN)
        while time.perf_counter() < self.deadline:
            pass


class RateLimiter:
    """Draw at most `fps` times per wall-clock second (used while training so drawing doesn't slow it)."""

    def __init__(self, fps: float):
        self.dt = 1.0 / fps if fps > 0 else 0.0
        self.last = 0.0

    def ready(self) -> bool:
        now = time.perf_counter()
        # 10% slack: a caller paced at exactly `fps` would otherwise miss every other frame on jitter.
        if now - self.last >= self.dt * 0.9:
            self.last = now
            return True
        return False
