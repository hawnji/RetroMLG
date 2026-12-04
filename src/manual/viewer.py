"""pygame window that tiles 1..16 emulator screens in a grid. Shared by manual, play and train --watch."""
from __future__ import annotations

import math
import os
import time

import numpy as np

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402

MAX_W, MAX_H = 1600, 960


class GridViewer:
    def __init__(self, n: int, frame_shape: tuple[int, int], title: str = "RetroMLG",
                 scale: float | None = None):
        pygame.init()
        self.n = n
        self.cols = math.ceil(math.sqrt(n))
        self.rows = math.ceil(n / self.cols)
        fh, fw = frame_shape[:2]
        if scale is None:  # fit the grid on screen, up to 3x for a single instance
            scale = min(3.0, MAX_W / (fw * self.cols), MAX_H / (fh * self.rows))
        self.tile = (max(1, int(fw * scale)), max(1, int(fh * scale)))
        self.screen = pygame.display.set_mode((self.tile[0] * self.cols, self.tile[1] * self.rows))
        self.title = title
        pygame.display.set_caption(title)
        self.font = pygame.font.Font(None, max(14, self.tile[1] // 12))
        self.clock = pygame.time.Clock()
        self.closed = False
        self.paused = False
        self.hidden = False  # 'H' stops drawing (max training speed) but keeps the window responsive

    def poll(self) -> list:
        """Handle window events. Returns the events so callers can read their own keys."""
        events = pygame.event.get()
        for ev in events:
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                self.closed = True
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE:
                self.paused = not self.paused
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_h:
                self.hidden = not self.hidden
        return events

    def show(self, frames: list[np.ndarray], labels: list[str] | None = None, status: str = "") -> None:
        if self.hidden:
            self.screen.fill((0, 0, 0))
            self._text("drawing paused (H) - running at full speed", (8, 8))
        else:
            for i, f in enumerate(frames[: self.n]):
                surf = pygame.surfarray.make_surface(np.ascontiguousarray(f.swapaxes(0, 1)))
                x, y = (i % self.cols) * self.tile[0], (i // self.cols) * self.tile[1]
                self.screen.blit(pygame.transform.scale(surf, self.tile), (x, y))
                if labels and i < len(labels) and labels[i]:
                    self._text(labels[i], (x + 4, y + self.tile[1] - self.font.get_height() - 4))
        pygame.display.set_caption(f"{self.title}  {status}".strip())
        pygame.display.flip()

    def _text(self, s: str, pos) -> None:
        img = self.font.render(s, True, (255, 255, 0))
        bg = pygame.Surface((img.get_width() + 4, img.get_height() + 2))
        bg.set_alpha(150)
        self.screen.blit(bg, (pos[0] - 2, pos[1] - 1))
        self.screen.blit(img, pos)

    def tick(self, fps: float) -> None:
        """Throttle to `fps` (0 = uncapped)."""
        self.clock.tick(fps if fps > 0 else 0)

    def close(self) -> None:
        pygame.display.quit()


class RateLimiter:
    """Draw at most `fps` times per wall-clock second (used while training so drawing doesn't slow it)."""

    def __init__(self, fps: float):
        self.dt = 1.0 / fps if fps > 0 else 0.0
        self.last = 0.0

    def ready(self) -> bool:
        now = time.perf_counter()
        if now - self.last >= self.dt:
            self.last = now
            return True
        return False
