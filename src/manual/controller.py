"""Controller overlay: a picture of the console's pad under the main game screen, lighting up the
buttons held right now (by the AI, or by you in Play yourself). I toggles it; --controller starts with it on.

Layouts are drawn in design units on a 260 x 110 body and scaled to fit. Each console has its own
(NES, SNES, Genesis, Game Boy); anything else gets a generic pad built from the env's button list.
Colours come from the launcher look (RETROMLG_THEME, set by the launcher for every window it opens).
"""
from __future__ import annotations

import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pygame

UNIT_W, UNIT_H = 260, 110
SUPER = 2  # draw at 2x and smooth-scale down: round buttons without jagged edges
FONT = Path(__file__).resolve().parents[1] / "ui" / "fonts" / "BarlowCondensed-Bold.ttf"
DIRS = ("UP", "DOWN", "LEFT", "RIGHT")

# Controls: ("dpad", cx, cy, size) | ("round", name, cx, cy, r) | ("pill", name, cx, cy, w, h)
#           | ("shoulder", name, x, y, w, h).  "body" is the outline shape.
LAYOUTS: dict[str, dict] = {
    "nes": {"body": "rect", "controls": [
        ("dpad", 54, 58, 56),
        ("pill", "SELECT", 112, 70, 28, 10), ("pill", "START", 148, 70, 28, 10),
        ("round", "B", 196, 64, 15), ("round", "A", 234, 64, 15),
    ]},
    "snes": {"body": "dogbone", "controls": [
        ("shoulder", "L", 22, 0, 66, 18), ("shoulder", "R", 172, 0, 66, 18),
        ("dpad", 60, 62, 54),
        ("pill", "SELECT", 114, 70, 24, 9), ("pill", "START", 146, 70, 24, 9),
        ("round", "X", 202, 36, 12), ("round", "Y", 177, 62, 12),
        ("round", "A", 227, 62, 12), ("round", "B", 202, 88, 12),
    ]},
    "genesis": {"body": "genesis", "controls": [
        ("dpad", 58, 62, 56),
        ("pill", "MODE", 130, 84, 22, 8), ("pill", "START", 130, 40, 30, 10),
        ("round", "X", 172, 42, 10), ("round", "Y", 201, 38, 10), ("round", "Z", 230, 34, 10),
        ("round", "A", 172, 76, 14), ("round", "B", 203, 70, 14), ("round", "C", 234, 64, 14),
    ]},
    "gameboy": {"body": "rect", "controls": [
        ("dpad", 56, 56, 56),
        ("pill", "SELECT", 114, 84, 26, 9), ("pill", "START", 148, 84, 26, 9),
        ("round", "B", 198, 66, 15), ("round", "A", 232, 48, 15),
    ]},
}
LAYOUTS["gba"] = {"body": "dogbone", "controls": [
    ("shoulder", "L", 22, 0, 66, 18), ("shoulder", "R", 172, 0, 66, 18),
    ("dpad", 60, 62, 54),
    ("pill", "SELECT", 114, 84, 24, 9), ("pill", "START", 146, 84, 24, 9),
    ("round", "B", 192, 70, 14), ("round", "A", 226, 54, 14),
]}


def generic_layout(buttons: list[str]) -> dict:
    """Pad for consoles without a drawn layout: D-pad if it has directions, the rest as round buttons."""
    controls = []
    if any(d in buttons for d in DIRS):
        controls.append(("dpad", 56, 58, 56))
    rest = [b for b in buttons if b not in DIRS and not b.startswith("_")]
    small = [b for b in rest if b in ("SELECT", "START", "MODE", "RESET")]
    big = [b for b in rest if b not in small]
    for i, b in enumerate(small):
        controls.append(("pill", b, 128, 40 + i * 22, 30, 10))
    cols = max(1, min(4, -(-len(big) // 2)))  # up to 2 rows, up to 4 columns
    step = 72 / max(1, cols - 1) if cols > 1 else 0
    for i, b in enumerate(big[:8]):
        r, col = divmod(i, cols)
        controls.append(("round", b, (166 + col * step) if cols > 1 else 202, 44 + r * 34, 12))
    return {"body": "rect", "controls": controls}


def layout_for(console: str, buttons: list[str]) -> dict:
    lay = LAYOUTS.get((console or "").lower())
    if lay is None:
        return generic_layout(buttons)
    names = {c[1] for c in lay["controls"] if c[0] != "dpad"}
    if not names & set(buttons):
        return generic_layout(buttons)  # a config that says one console but runs another core
    return lay


def _rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def palette(theme: str | None = None) -> dict[str, tuple]:
    """Pad colours from the launcher look (same palette as the launcher windows)."""
    from src.ui.theme import DEFAULT, THEMES
    t = THEMES.get(theme or os.environ.get("RETROMLG_THEME", DEFAULT)) or THEMES[DEFAULT]
    return {"body": _rgb(t.panel), "edge": _rgb(t.border), "button": _rgb(t.button),
            "button_fg": _rgb(t.button_fg), "pressed": _rgb(t.accent), "pressed_fg": _rgb(t.accent_fg),
            "glow": _rgb(t.accent_hover), "label": _rgb(t.muted), "dpad": _rgb(t.field)}


class ControllerPad:
    """Draws one console pad with the pressed buttons lit. Pictures are cached per (size, pressed)."""

    def __init__(self, console: str, buttons: list[str], theme: str | None = None):
        self.console = console
        self.buttons = list(buttons)
        self.layout = layout_for(console, self.buttons)
        self.colors = palette(theme)
        self._cache: OrderedDict = OrderedDict()
        self._fonts: dict[int, pygame.font.Font] = {}

    def size_for(self, w: int, h: int) -> tuple[int, int]:
        """Largest pad size (keeping its shape) that fits in w x h."""
        k = max(0.1, min(w / UNIT_W, h / UNIT_H))
        return max(1, int(UNIT_W * k)), max(1, int(UNIT_H * k))

    def pressed_names(self, pad) -> frozenset[str]:
        if pad is None:
            return frozenset()
        p = np.asarray(pad).reshape(-1)
        return frozenset(b for b, on in zip(self.buttons, p) if on)

    def draw(self, surface: pygame.Surface, rect, pad) -> None:
        """Draw the pad centred in `rect` (x, y, w, h); `pad` = 0/1 per button, or None for nothing held."""
        x, y, w, h = rect
        size = self.size_for(w, h)
        img = self.render(size, self.pressed_names(pad))
        surface.blit(img, (x + (w - size[0]) // 2, y + (h - size[1]) // 2))

    def render(self, size: tuple[int, int], pressed: frozenset[str]) -> pygame.Surface:
        key = (size, pressed)
        img = self._cache.get(key)
        if img is None:
            img = self._paint(size, pressed)
            self._cache[key] = img
            if len(self._cache) > 128:
                self._cache.popitem(last=False)
        else:
            self._cache.move_to_end(key)
        return img

    # --- painting ------------------------------------------------------------------------
    def _font(self, px: int) -> pygame.font.Font:
        px = max(6, px)
        if px not in self._fonts:
            try:
                self._fonts[px] = pygame.font.Font(str(FONT), px)
            except (OSError, FileNotFoundError):
                self._fonts[px] = pygame.font.Font(None, int(px * 1.3))
        return self._fonts[px]

    def _paint(self, size: tuple[int, int], pressed: frozenset[str]) -> pygame.Surface:
        W, H = size[0] * SUPER, size[1] * SUPER
        k = min(W / UNIT_W, H / UNIT_H)
        s = pygame.Surface((W, H), pygame.SRCALPHA)
        c = self.colors

        def P(v):  # design units -> pixels
            return int(round(v * k))

        def on(name):
            return name in pressed

        def fill(name):
            return c["pressed"] if on(name) else c["button"]

        def text(label, cx, cy, px, color, fit=None):
            img = self._font(P(px)).render(label, True, color)
            if fit and img.get_width() > P(fit):  # long names (generic pads): shrink to fit the button
                img = self._font(int(P(px) * P(fit) / img.get_width())).render(label, True, color)
            s.blit(img, (P(cx) - img.get_width() // 2, P(cy) - img.get_height() // 2))

        edge = max(1, P(1.5))
        # shoulders first, so the body overlaps their lower half
        for ctl in self.layout["controls"]:
            if ctl[0] == "shoulder" and ctl[1] in self.buttons:
                _, name, x, y, w, h = ctl
                r = (P(x), P(y), P(w), P(h + 12))
                pygame.draw.rect(s, fill(name), r, border_radius=P(8))
                pygame.draw.rect(s, c["edge"], r, edge, border_radius=P(8))
                text(name, x + w / 2, y + 7, 11, c["pressed_fg"] if on(name) else c["button_fg"])
        self._body(s, P, edge)
        for ctl in self.layout["controls"]:
            kind = ctl[0]
            if kind == "dpad":
                self._dpad(s, P, ctl[1], ctl[2], ctl[3], pressed, edge)
            elif kind == "round" and ctl[1] in self.buttons:
                _, name, cx, cy, r = ctl
                if on(name):
                    pygame.draw.circle(s, (*c["glow"], 110), (P(cx), P(cy)), P(r + 4))
                pygame.draw.circle(s, fill(name), (P(cx), P(cy)), P(r))
                pygame.draw.circle(s, c["edge"], (P(cx), P(cy)), P(r), edge)
                text(name, cx, cy + 0.5, r * 1.25, c["pressed_fg"] if on(name) else c["button_fg"], fit=r * 1.7)
            elif kind == "pill" and ctl[1] in self.buttons:
                _, name, cx, cy, w, h = ctl
                r = (P(cx - w / 2), P(cy - h / 2), P(w), P(h))
                if on(name):
                    g = pygame.Rect(r).inflate(P(6), P(6))
                    pygame.draw.rect(s, (*c["glow"], 110), g, border_radius=P(h))
                pygame.draw.rect(s, fill(name), r, border_radius=P(h / 2))
                pygame.draw.rect(s, c["edge"], r, edge, border_radius=P(h / 2))
                text(name, cx, cy - h / 2 - 6, 8, c["pressed"] if on(name) else c["label"])
        return pygame.transform.smoothscale(s, size)

    def _body(self, s, P, edge) -> None:
        c, shape = self.colors, self.layout["body"]
        if shape == "dogbone":  # SNES / GBA: two round ends joined in the middle
            parts = [("circle", 60, 62, 46), ("circle", 200, 62, 46), ("rect", 60, 16, 140, 92)]
        elif shape == "genesis":  # bigger right side for the six buttons
            parts = [("circle", 58, 63, 45), ("circle", 202, 57, 51), ("rect", 58, 18, 144, 90)]
        else:
            parts = [("rrect", 2, 14, 256, 94)]
        for border in (True, False):  # outline pass under the fill pass: one outline round the union
            for p in parts:
                grow = edge if border else 0
                col = c["edge"] if border else c["body"]
                if p[0] == "circle":
                    pygame.draw.circle(s, col, (P(p[1]), P(p[2])), P(p[3]) + grow)
                elif p[0] == "rect":
                    pygame.draw.rect(s, col, pygame.Rect(P(p[1]), P(p[2]), P(p[3]), P(p[4])).inflate(0, 2 * grow))
                else:
                    pygame.draw.rect(s, col, pygame.Rect(P(p[1]), P(p[2]), P(p[3]), P(p[4])).inflate(2 * grow, 2 * grow),
                                     border_radius=P(14))

    def _dpad(self, s, P, cx, cy, size, pressed, edge) -> None:
        c = self.colors
        t = size / 3  # arm thickness
        h = size / 2
        arms = {"UP": (cx - t / 2, cy - h, t, h - t / 2), "DOWN": (cx - t / 2, cy + t / 2, t, h - t / 2),
                "LEFT": (cx - h, cy - t / 2, h - t / 2, t), "RIGHT": (cx + t / 2, cy - t / 2, h - t / 2, t)}

        def R(x, y, w, hh):
            return pygame.Rect(P(x), P(y), P(w), P(hh))

        cross = [R(cx - t / 2, cy - h, t, size), R(cx - h, cy - t / 2, size, t)]
        for r in cross:
            pygame.draw.rect(s, c["edge"], r.inflate(2 * edge, 2 * edge), border_radius=P(3))
        for r in cross:
            pygame.draw.rect(s, c["button"], r, border_radius=P(3))
        for name, (x, y, w, hh) in arms.items():
            if name in pressed:
                pygame.draw.rect(s, c["pressed"], R(x, y, w, hh), border_radius=P(3))
        pygame.draw.circle(s, c["dpad"], (P(cx), P(cy)), P(t / 4))
        # little arrow tips so a lit arm reads as a direction even when small
        for name, (dx, dy) in {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}.items():
            tip = (cx + dx * (h - 5), cy + dy * (h - 5))
            base = (cx + dx * (h - 11), cy + dy * (h - 11))
            px, py = -dy * 4, dx * 4
            pts = [(P(tip[0]), P(tip[1])), (P(base[0] + px), P(base[1] + py)), (P(base[0] - px), P(base[1] - py))]
            col = c["pressed_fg"] if name in pressed else c["button_fg"]
            pygame.draw.polygon(s, col, pts)


def action_pads(actions, combos: np.ndarray | None, n: int) -> list[np.ndarray | None]:
    """Agent actions for n instances -> pad state (0/1 per button) each. `combos` is the env's
    Discrete action -> buttons table (None for raw MultiBinary actions)."""
    a = np.asarray(actions)
    if combos is None:
        a = a.reshape(n, -1)
        return [row.astype(np.int8) for row in a]
    idx = a.reshape(n, -1)[:, 0].astype(int)
    return [combos[i] for i in idx]
