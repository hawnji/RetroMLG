"""Fullscreen live view (F11 / Alt+Enter, ESC leaves it): layout fills the monitor, toggling back works."""
import numpy as np
import pygame
import pytest

from src.manual.manual_play import pad_from_keys
from src.manual.viewer import VIEWS, GridViewer, is_fullscreen_key, snap_scale


def key(k, mod=0):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=mod, unicode="")


def test_snap_scale():
    assert snap_scale(4.5) == 4.0      # 4x keeps 89%: whole-number pixels
    assert snap_scale(1.9) == 1.9      # 1x would lose half the size
    assert snap_scale(0.7) == 0.7
    assert snap_scale(3.0) == 3.0


def test_fullscreen_keys():
    assert is_fullscreen_key(key(pygame.K_F11))
    assert is_fullscreen_key(key(pygame.K_RETURN, pygame.KMOD_LALT))
    assert not is_fullscreen_key(key(pygame.K_RETURN))
    # Alt+Enter must not also press START in Play yourself
    pressed = type("P", (), {"__getitem__": lambda s, k: k == pygame.K_RETURN})()
    assert pad_from_keys(pressed, ["START"]).tolist() == [1]
    assert pad_from_keys(pressed, ["START"], pygame.KMOD_LALT).tolist() == [0]


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("n", [1, 5, 16])
def test_fullscreen_layout_and_toggle(view, n):
    v = GridViewer(n, (224, 320, 3), view=view, fullscreen=True)
    W, H = pygame.display.get_surface().get_size()
    frames = [np.full((224, 320, 3), i * 10, np.uint8) for i in range(n)]
    v.show(frames, [f"#{i}" for i in range(n)], status="steps 1", focus=n - 1)
    shown = [r for r in v._rects() if r]
    cw, ch = v.screen.get_size()
    ox, oy = v.offset
    assert cw <= W and ch <= H and ox >= 0 and oy >= 0
    assert all(x + w <= cw and y + h <= ch for x, y, w, h in shown)
    # the layout uses the screen: the limiting side is (nearly) filled
    assert max(cw / W, ch / H) > 0.7
    windowed = None
    v.poll()
    pygame.event.post(key(pygame.K_ESCAPE))
    v.poll()
    assert not v.closed and not v.fullscreen  # ESC leaves fullscreen, doesn't close
    windowed = pygame.display.get_surface().get_size()
    assert windowed == v.screen.get_size()
    v.show([], status="paused")  # repaints the last frames after the layout change
    pygame.event.post(key(pygame.K_F11))
    v.poll()
    assert v.fullscreen
    v.set_panel(300)  # RAM inspector panel in fullscreen: full height, beside the games
    v.show(frames, panel=[("hello", (255, 255, 255))], banner="Learning...", progress=0.5)
    assert v.screen.get_height() == H and v.screen.get_width() <= W
    pygame.event.post(key(pygame.K_RETURN, pygame.KMOD_LALT))
    v.poll()
    assert not v.fullscreen
    pygame.event.post(key(pygame.K_ESCAPE))
    v.poll()
    assert v.closed
    v.close()
