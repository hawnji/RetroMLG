"""RAM inspector: a side panel in manual mode for finding RAM addresses for a game's reward config.

    python -m src.manual.manual_play --config nes/SuperMarioBros-Nes --inspect     (or F2 while playing)

How to find e.g. the lives counter:
  F3 start a search, lose a life, press 4 (decreased); play on without dying, press 1 (unchanged);
  repeat until a few candidates are left. PgUp/PgDn select one, F7 adds it to the watch list
  (type a name, Enter). Watch it change live, then F8 writes the watch list into the config's ram.vars.

Keys (while the panel is open):
  F3 new search        F4 value size (1 byte / 2 bytes)
  1 unchanged  2 changed  3 increased  4 decreased  5 up by 1  6 down by 1  7 equals... (type value)
  PgUp/PgDn select     Tab switch candidates/watch list
  F7 watch selected    Del remove from watch     F8 export watch list to config
"""
from __future__ import annotations

import time

import numpy as np
import pygame

from src.tools.ram_search import (FILTERS, RamSearch, dumps_compact, export_vars, read_values, size_types,
                                  var_spec)

FILTER_KEYS = {pygame.K_1: "same", pygame.K_2: "changed", pygame.K_3: "up", pygame.K_4: "down",
               pygame.K_5: "up1", pygame.K_6: "down1"}
PANEL_W = 360
LIST_ROWS = 14
WHITE, GREY, YELLOW, GREEN, CYAN, RED = (230, 230, 230), (140, 140, 140), (255, 215, 0), (120, 230, 120), \
    (120, 200, 255), (255, 110, 110)


class RamInspector:
    def __init__(self, cfg: dict, visible: bool = False):
        self.cfg = cfg
        self.types = size_types(cfg["console"])
        self.search = RamSearch(self.types[0])
        self.visible = visible
        self.watch: list[dict] = []   # {"name", "addr", "type"}
        self.sel = 0                  # selected row in the focused list
        self.focus = "candidates"     # or "watch"
        self.prompt: tuple[str, str, dict] | None = None  # (kind, typed text, context) while typing
        self.msg, self.msg_t = "", 0.0

    @property
    def typing(self) -> bool:
        """True while a text prompt is open: the game is frozen and keys go to the prompt."""
        return self.prompt is not None

    def say(self, msg: str) -> None:
        self.msg, self.msg_t = msg, time.monotonic()
        print(msg)

    # --- input ------------------------------------------------------------------------
    def handle(self, ev, ram) -> bool:
        """Handle a KEYDOWN event. Returns True if the inspector used it."""
        if ev.type != pygame.KEYDOWN:
            return False
        if ev.key == pygame.K_F2:
            self.visible = not self.visible
            return True
        if not self.visible:
            return False
        if self.prompt:
            self._type(ev, ram)
            return True
        k = ev.key
        if k == pygame.K_F3:
            n = self.search.start(ram)
            self.sel, self.focus = 0, "candidates"
            self.say(f"new search ({self.search.typ}): {n:,} candidates")
        elif k == pygame.K_F4:
            typ = self.types[(self.types.index(self.search.typ) + 1) % len(self.types)]
            n = self.search.start(ram, typ)
            self.sel = 0
            self.say(f"value size {typ}, new search: {n:,} candidates")
        elif k in FILTER_KEYS:
            n = self.search.filter(ram, FILTER_KEYS[k])
            self.sel = 0
            self.say(f"{FILTERS[FILTER_KEYS[k]][0]}: {n:,} left")
        elif k == pygame.K_7:
            self.prompt = ("value", "", {})
        elif k == pygame.K_TAB:
            self.focus = "watch" if self.focus == "candidates" else "candidates"
            self.sel = 0
        elif k in (pygame.K_PAGEDOWN, pygame.K_PAGEUP):
            n = len(self._rows(ram))
            self.sel = max(0, min(n - 1, self.sel + (1 if k == pygame.K_PAGEDOWN else -1)))
        elif k == pygame.K_F7:
            rows = self.search.candidates(ram, LIST_ROWS * 20)
            if self.focus == "candidates" and rows:
                addr = rows[min(self.sel, len(rows) - 1)][0]
                self.prompt = ("name", f"ram_{addr:04X}", {"addr": addr, "type": self.search.typ})
        elif k == pygame.K_DELETE:
            if self.focus == "watch" and self.watch:
                gone = self.watch.pop(min(self.sel, len(self.watch) - 1))
                self.sel = max(0, min(self.sel, len(self.watch) - 1))
                self.say(f"removed {gone['name']}")
        elif k == pygame.K_F8:
            self.export()
        else:
            return False
        return True

    def _type(self, ev, ram) -> None:
        kind, text, ctx = self.prompt
        if ev.key == pygame.K_ESCAPE:
            self.prompt = None
        elif ev.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.prompt = None
            if kind == "value":
                try:
                    v = int(text, 0)
                except ValueError:
                    self.say(f"not a number: {text!r}")
                    return
                n = self.search.filter(ram, "eq", v)
                self.sel = 0
                self.say(f"equals {v}: {n:,} left")
            elif kind == "name" and text:
                self.watch = [w for w in self.watch if w["name"] != text]
                self.watch.append({"name": text, "addr": ctx["addr"], "type": ctx["type"]})
                self.say(f"watching {text} at 0x{ctx['addr']:04X}")
        elif ev.key == pygame.K_BACKSPACE:
            self.prompt = (kind, text[:-1], ctx)
        elif ev.unicode and (ev.unicode.isalnum() or ev.unicode in "_-x"):
            self.prompt = (kind, text + ev.unicode, ctx)

    def export(self) -> None:
        if not self.watch:
            self.say("watch list is empty (F7 adds the selected candidate)")
            return
        path = self.cfg.get("_path")
        if not path:  # retro:<Game> with no config yet: start configs/<console>/<Game>.json
            from src.config import CONFIG_DIR
            path = CONFIG_DIR / self.cfg["console"] / f"{self.cfg['_slug']}.json"
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(dumps_compact({"game": self.cfg["game"], "console": self.cfg["console"],
                                               "done": {"use_backend": True}, "ram": {"vars": {}}}) + "\n")
            self.cfg["_path"] = str(path)
        new = {w["name"]: var_spec(w["addr"], w["type"]) for w in self.watch}
        export_vars(path, new)
        self.cfg["ram"]["vars"].update(new)
        self.say(f"exported {len(new)} var(s) to {path}")

    # --- drawing ----------------------------------------------------------------------
    def _rows(self, ram) -> list:
        if self.focus == "watch":
            return self.watch
        return self.search.candidates(ram, LIST_ROWS * 20)

    def lines(self, ram) -> list[tuple[str, tuple]]:
        """Panel text as (line, colour) pairs."""
        out = [("RAM INSPECTOR  (F2 hide)", YELLOW)]
        s = self.search
        if not s.active:
            out += [("F3 starts a search over all", WHITE), (f"{len(ram):,} bytes of RAM.", WHITE)]
        else:
            out.append((f"size {s.typ}   candidates {len(s.addrs):,}", WHITE))
            out.append((" > ".join(s.history[-4:]), GREY))
        out.append(("F3 new  F4 size  1 same  2 changed", GREY))
        out.append(("3 up  4 down  5 +1  6 -1  7 equals", GREY))
        out.append(("", WHITE))

        cands = s.candidates(ram, LIST_ROWS * 20)
        head = CYAN if self.focus == "candidates" else GREY
        out.append((f"Candidates{'  (PgUp/PgDn, F7 watch)' if self.focus == 'candidates' else ''}", head))
        if s.active and len(s.addrs) > len(cands):
            out.append((f"  narrow down: showing {len(cands)} of {len(s.addrs):,}", GREY))
        start = max(0, self.sel - LIST_ROWS + 1) if self.focus == "candidates" else 0
        for i, (a, cur, prev) in enumerate(cands[start:start + LIST_ROWS], start):
            mark = ">" if self.focus == "candidates" and i == self.sel else " "
            changed = f"  (was {prev})" if cur != prev else ""
            out.append((f"{mark} 0x{a:04X}  {cur:>5}{changed}", YELLOW if mark == ">" else WHITE))

        out.append(("", WHITE))
        head = CYAN if self.focus == "watch" else GREY
        out.append((f"Watch{'  (Del remove)' if self.focus == 'watch' else ''}   F8 export   Tab switch", head))
        for i, w in enumerate(self.watch):
            v = int(read_values(ram, np.array([w["addr"]]), w["type"])[0])
            mark = ">" if self.focus == "watch" and i == self.sel else " "
            out.append((f"{mark} {w['name'][:14]:<14} 0x{w['addr']:04X} {w['type']:>3} = {v}", GREEN))
        if not self.watch:
            out.append(("  (empty)", GREY))

        if self.prompt:
            kind, text, _ = self.prompt
            label = "equals value" if kind == "value" else "var name"
            out += [("", WHITE), (f"{label}: {text}_", YELLOW), ("Enter OK   Esc cancel", GREY)]
        elif self.msg and time.monotonic() - self.msg_t < 4:
            out += [("", WHITE)] + [(self.msg[i:i + 40], GREEN) for i in range(0, len(self.msg), 40)]
        return out
