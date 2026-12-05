"""Platform helpers for the live view's fullscreen (F11 / Alt+Enter): sharp pixels on high-DPI Windows
screens, and borderless fullscreen on whichever monitor the window is on.

Windows: the window becomes a borderless window exactly covering its monitor (like most games'
"borderless fullscreen"): no resolution change, Alt+Tab and the other monitors work normally.
Elsewhere, or if anything Windows-specific fails, pygame's FULLSCREEN at desktop resolution is used,
with the 'minimize when focus is lost' behaviour switched off so it acts the same way.
"""
from __future__ import annotations

import os
import sys

# Clicking another monitor or Alt+Tab must not minimize the live view (SDL does that by default
# for fullscreen windows). Must be set before pygame creates the window.
os.environ.setdefault("SDL_VIDEO_MINIMIZE_ON_FOCUS_LOSS", "0")

IS_WINDOWS = sys.platform == "win32"
_dpi_done = False


def make_dpi_aware() -> None:
    """Tell Windows we draw at real pixel size. Without this, on a screen scaled to 125-200% Windows
    stretches the whole window (blurry pixels) and reports a smaller 'desktop' than the real one, so
    fullscreen would be upscaled twice. Call before pygame.init(). Safe to call more than once."""
    global _dpi_done
    if _dpi_done or not IS_WINDOWS:
        return
    _dpi_done = True
    import ctypes
    try:
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # per-monitor v2
            return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor (Windows 8.1+)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def dpi_scale() -> float:
    """Windows display scaling of the main monitor (1.0 = 100%, 1.5 = 150%). 1.0 elsewhere."""
    if not IS_WINDOWS:
        return 1.0
    try:
        import ctypes
        return max(1.0, ctypes.windll.user32.GetDpiForSystem() / 96)
    except Exception:
        return 1.0


def _hwnd():
    import pygame
    try:
        if pygame.display.get_surface() is None:
            return None
        return (pygame.display.get_wm_info() or {}).get("window")
    except Exception:
        return None


def window_rect() -> tuple[int, int, int, int] | None:
    """Outer window rect (left, top, right, bottom) in screen pixels, Windows only."""
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        from ctypes import wintypes
        r = wintypes.RECT()
        if ctypes.windll.user32.GetWindowRect(wintypes.HWND(_hwnd()), ctypes.byref(r)):
            return r.left, r.top, r.right, r.bottom
    except Exception:
        pass
    return None


def monitor_rect() -> tuple[int, int, int, int] | None:
    """(x, y, w, h) of the monitor the window is mostly on, Windows only (None elsewhere)."""
    if not IS_WINDOWS:
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                        ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]

        user32 = ctypes.windll.user32
        user32.MonitorFromWindow.restype = wintypes.HMONITOR
        user32.MonitorFromPoint.restype = wintypes.HMONITOR
        hwnd = _hwnd()
        if hwnd:
            mon = user32.MonitorFromWindow(wintypes.HWND(hwnd), 2)  # MONITOR_DEFAULTTONEAREST
        else:
            # No window yet (starting fullscreen): use the monitor the mouse is on, which is where
            # the launcher button was just clicked.
            pt = wintypes.POINT()
            user32.GetCursorPos(ctypes.byref(pt))
            mon = user32.MonitorFromPoint(pt, 2)
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if not user32.GetMonitorInfoW(mon, ctypes.byref(info)):
            return None
        r = info.rcMonitor
        return r.left, r.top, r.right - r.left, r.bottom - r.top
    except Exception:
        return None


def move_window(x: int, y: int, on_top: bool = False) -> bool:
    """Move the window to screen position (x, y). Windows only."""
    if not IS_WINDOWS:
        return False
    try:
        import ctypes
        from ctypes import wintypes
        SWP_NOSIZE, SWP_NOZORDER, SWP_SHOWWINDOW = 0x1, 0x4, 0x40
        flags = SWP_NOSIZE | SWP_SHOWWINDOW | (0 if on_top else SWP_NOZORDER)
        return bool(ctypes.windll.user32.SetWindowPos(wintypes.HWND(_hwnd()), wintypes.HWND(0), x, y, 0, 0,
                                                      flags))
    except Exception:
        return False


def desktop_size() -> tuple[int, int]:
    """Size of the monitor the window is on (or the first monitor before there is a window)."""
    r = monitor_rect()
    if r:
        return r[2], r[3]
    import pygame
    try:
        sizes = pygame.display.get_desktop_sizes()
        if sizes:
            return sizes[0]
    except Exception:
        pass
    info = pygame.display.Info()
    return info.current_w, info.current_h
