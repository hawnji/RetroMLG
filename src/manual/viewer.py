"""pygame window that tiles 1..16 emulator screens. Shared by manual, play and train --watch.

Views (V cycles them while running):
  grid       every instance the same size
  spotlight  the best running instance large, the rest small beside it
  solo       only the best running instance

I shows or hides the controller under the main screen (the pad with the buttons held right now), when
the caller gave it the console's buttons (set_controller). See src/manual/controller.py.

F11 or Alt+Enter switches fullscreen on and off (ESC also leaves it). Fullscreen fills the monitor the
window is on: the same layout, scaled up as far as it fits (whole-number scaling when that loses
little space, so pixels stay even), centred with black bars. See src/manual/fullscreen.py.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

from src.manual import fullscreen as fs  # noqa: E402

MAX_W, MAX_H = 1600, 960
PAD_SHARE = 0.3            # controller strip height, as a share of the game area's height
PAD_MIN, PAD_MAX = 80, 260  # ... in pixels
VIEWS = ("grid", "spotlight", "solo")


def snap_scale(s: float, keep: float = 0.8) -> float:
    """Whole-number scale when it keeps at least `keep` of the size (crisp, even pixels), else `s`."""
    whole = math.floor(s)
    return float(whole) if whole >= 1 and whole / s >= keep else s


def is_fullscreen_key(ev) -> bool:
    """F11, or Alt+Enter."""
    if ev.type != pygame.KEYDOWN:
        return False
    return ev.key == pygame.K_F11 or (ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER)
                                      and bool(ev.mod & pygame.KMOD_ALT))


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
                 scale: float | None = None, view: str = "grid", fullscreen: bool = False,
                 controller: bool = False):
        fs.make_dpi_aware()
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
        self.fullscreen = fullscreen
        self.pad = None           # ControllerPad, once set_controller() gave the console and buttons
        self.show_pad = controller  # I toggles
        self.pad_rect = None      # where the controller is drawn (x, y, w, h), None = not shown
        self._pads = None         # last pad state per instance
        self.offset = (0, 0)      # where the layout sits on the monitor in fullscreen
        self._display = None      # the real window surface (self.screen is what we draw on)
        self._is_fs = False       # whether the window is currently fullscreen
        self._win_pos = None      # window position to go back to when leaving fullscreen
        self._hint_until = 0.0
        self._status = ""
        self._last = None         # last frames drawn, to repaint at once after a layout change
        self._fresh = False
        self.set_view(view)

    def set_controller(self, console: str, buttons: list[str]) -> None:
        """Enable the controller overlay (drawn when show_pad is on) for this console's buttons."""
        from src.manual.controller import ControllerPad
        self.pad = ControllerPad(console, buttons)
        if self.show_pad:
            self.set_view(self.view)

    def toggle_controller(self) -> None:
        if self.pad is not None:
            self.show_pad = not self.show_pad
            self.set_view(self.view)

    def set_panel(self, width: int) -> None:
        if width != self.panel_w:
            self.panel_w = width
            self.set_view(self.view)

    def set_view(self, view: str) -> None:
        """Lay out the window for `view`; rects[i] is where instance i is drawn (None = not shown)."""
        self.view = view
        if self.fullscreen:
            dw, dh = self._enter_fullscreen()
            max_w, max_h, cap, fixed, snap = dw - self.panel_w, dh, 1e9, None, snap_scale
        else:
            dpi = fs.dpi_scale()
            dw, dh = self._desktop()
            max_w, max_h = min(MAX_W * dpi, dw * 0.92) - self.panel_w, min(MAX_H * dpi, dh * 0.85)
            cap, fixed, snap = 3.0 * dpi, self.scale, (lambda s: s)
        max_w, max_h = max(64, max_w), max(64, max_h)
        padded = self.pad is not None and self.show_pad
        if padded:
            max_h = max(64, (max_h - PAD_MIN) if max_h * PAD_SHARE < PAD_MIN else max_h / (1 + PAD_SHARE))
        fw, fh = self.frame_wh
        n = self.n if view == "grid" else 1
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)
        scale = fixed or snap(min(cap, max_w / (fw * cols), max_h / (fh * rows)))
        tile = (max(1, int(fw * scale)), max(1, int(fh * scale)))
        win = [tile[0] * cols, tile[1] * rows]
        self.cells = [(i % cols * tile[0], i // cols * tile[1], *tile) for i in range(n)]
        if view == "spotlight" and self.n > 1:
            # Big tile on the left, the other n-1 in a column strip (2 columns past 4) on the right.
            k = self.n - 1
            scols = 1 if k <= 4 else 2
            srows = math.ceil(k / scols)
            big = fixed or snap(min(cap, max_w * 0.75 / fw, max_h / fh))
            bw, bh = int(fw * big), int(fh * big)
            ss = min(big / 2, bh / (srows * fh), (max_w - bw) / (scols * fw))
            ss = ss if fixed else snap(ss)
            sw, sh = max(1, int(fw * ss)), max(1, int(fh * ss))
            self.cells = [(0, 0, bw, bh)] + [(bw + j % scols * sw, j // scols * sh, sw, sh) for j in range(k)]
            win = [bw + scols * sw, bh]
        self.game_w = win[0]
        self.pad_rect = None
        if padded:
            # Strip under the games: under the big tile in spotlight/solo, under the whole grid otherwise.
            ph = int(max(PAD_MIN, min(PAD_MAX, win[1] * PAD_SHARE)))
            span = self.cells[0][2] if view != "grid" else win[0]
            self.pad_rect = (0, win[1], span, ph)
            win[1] += ph
        if self.panel_w:
            win = [win[0] + self.panel_w, max(win[1], 560)]
        if self.fullscreen:
            if self.panel_w:  # side panel fills the right edge of the monitor, games centred beside it
                ox = max(0, (dw - self.panel_w - self.game_w) // 2)
                oy = max(0, (dh - win[1]) // 2)
                self.cells = [(x + ox, y + oy, w, h) for x, y, w, h in self.cells]
                if self.pad_rect:
                    x, y, w, h = self.pad_rect
                    self.pad_rect = (x + ox, y + oy, w, h)
                self.game_w = max(self.game_w, dw - self.panel_w)
                win = [self.game_w + self.panel_w, max(win[1], dh)]
            self.screen = pygame.Surface(tuple(win))
            self.offset = ((dw - win[0]) // 2, max(0, (dh - win[1]) // 2))
        else:
            self._leave_fullscreen()
            self.screen = self._display = pygame.display.set_mode(tuple(win))
            self.offset = (0, 0)
            if self._win_pos:
                fs.move_window(*self._win_pos)
                self._win_pos = None
        self._fresh = True
        self.panel_font = pygame.font.SysFont("consolas,dejavusansmono,menlo,couriernew,monospace", 15)
        self.font = pygame.font.Font(None, max(14, self.cells[-1][3] // 10))
        self.big_font = pygame.font.Font(None, max(16, self.cells[0][3] // 14))
        self.status_font = pygame.font.Font(None, 22)

    @staticmethod
    def _desktop() -> tuple[int, int]:
        w, h = fs.desktop_size()
        return (w, h) if w >= 320 and h >= 240 else (MAX_W, MAX_H)  # headless/dummy display: no limit

    def _enter_fullscreen(self) -> tuple[int, int]:
        """Make the window fill its monitor (once); returns the monitor size."""
        if not self._is_fs:
            self._win_pos = None
            r = fs.window_rect()
            if r:
                self._win_pos = r[:2]
            mon = fs.monitor_rect()
            disp = None
            if mon:  # Windows: borderless window exactly covering the monitor
                try:
                    disp = pygame.display.set_mode(mon[2:], pygame.NOFRAME)
                    fs.move_window(mon[0], mon[1])
                except pygame.error:
                    disp = None
            if disp is None:
                disp = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            self._display, self._is_fs = disp, True
            self._hint_until = time.perf_counter() + 4.0
            pygame.mouse.set_visible(False)
        return self._display.get_size()

    def _leave_fullscreen(self) -> None:
        if self._is_fs:
            self._is_fs = False
            pygame.mouse.set_visible(True)

    def toggle_fullscreen(self) -> None:
        self.fullscreen = not self.fullscreen
        self.set_view(self.view)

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
            elif is_fullscreen_key(ev):
                self.toggle_fullscreen()
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                if self.fullscreen:
                    self.toggle_fullscreen()  # ESC first leaves fullscreen, a second ESC closes
                else:
                    self.closed = True
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_h:
                self.hidden = not self.hidden
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_i:
                self.toggle_controller()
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
             banner: str = "", progress: float | None = None, pads: list | None = None) -> None:
        """Draw frames. `focus` = instance for the big tile (spotlight/solo); `dim[i]` greys out
        instance i (e.g. finished and waiting in sync mode); `panel` = (text, rgb) lines for the side panel;
        `banner` = message across the middle of the game area, with a bar when `progress` (0..1) is given;
        `pads[i]` = buttons instance i holds (0/1 per button, None = nothing), for the controller overlay."""
        if focus is not None and 0 <= focus < self.n:
            self.focus = focus
        if pads is not None:
            self._pads = pads
        if frames:
            self._last = (frames, labels, dim)
        elif self._fresh and self._last and not self.hidden:
            frames, labels, dim = self._last  # layout just changed (e.g. fullscreen while paused): repaint
        self._fresh = False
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
            if self.pad_rect:
                self._draw_pad(dim)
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
        if self._is_fs:
            self._present_fullscreen(status)
        pygame.display.flip()

    def _draw_pad(self, dim) -> None:
        """Controller for the focused instance (the big one; the best one in grid view)."""
        x, y, w, h = self.pad_rect
        self.screen.fill((0, 0, 0), self.pad_rect)
        i = self.focus if self.n > 1 else 0
        pads = self._pads or []
        held = dim and i < len(dim) and dim[i]  # finished and waiting: its moves do nothing
        pad = None if held or i >= len(pads) else pads[i]
        m = max(4, h // 14)
        self.pad.draw(self.screen, (x + m, y + m, w - 2 * m, h - 2 * m), pad)
        if self.n > 1:
            self._text(f"#{i}", (x + 6, y + 6), self.status_font)

    def _present_fullscreen(self, status: str) -> None:
        """Put the drawn layout in the middle of the monitor, and show what the title bar would."""
        disp = pygame.display.get_surface() or self._display
        disp.fill((0, 0, 0))
        disp.blit(self.screen, self.offset)
        W, H = disp.get_size()
        # title + status (steps, speed...) bottom right: in the black bar if there is room, else over the games
        img = self.status_font.render(f"{self.title}  {status}".strip(), True, (200, 200, 200))
        bg = pygame.Surface((img.get_width() + 12, img.get_height() + 6))
        bg.set_alpha(150)
        margin = W - self.offset[0] - self.screen.get_width()
        x = W - bg.get_width() - 6 if margin >= bg.get_width() + 12 else self.offset[0] + self.game_w - bg.get_width() - 6
        disp.blit(bg, (x, H - bg.get_height() - 6))
        disp.blit(img, (x + 6, H - bg.get_height() - 3))
        if time.perf_counter() < self._hint_until:
            img = self.big_font.render("Fullscreen  -  F11 or ESC for a window", True, (255, 255, 255))
            bg = pygame.Surface((img.get_width() + 30, img.get_height() + 16))
            bg.fill((10, 10, 30))
            bg.set_alpha(210)
            x = (W - bg.get_width()) // 2
            disp.blit(bg, (x, 24))
            disp.blit(img, (x + 15, 32))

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
        self._leave_fullscreen()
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
