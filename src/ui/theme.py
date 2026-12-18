"""Launcher looks. One palette + font set per theme, applied to every ttk widget through ttk.Style,
so windows built anywhere in src/ui pick it up without per-widget colours.

Fonts ship in src/ui/fonts (all SIL Open Font License) and are loaded privately for this process:
AddFontResourceEx on Windows, fontconfig on Linux. If a font can't load, Tk falls back to its default.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

FONT_DIR = Path(__file__).with_name("fonts")


@dataclass(frozen=True)
class Theme:
    name: str
    label: str
    bg: str          # window
    panel: str       # tab body / cards
    header: str      # top band behind the game picker
    header_fg: str
    header_muted: str
    fg: str
    muted: str
    field: str       # entry / combobox background
    field_fg: str
    border: str
    accent: str      # the one primary action per tab (Start training, Watch, Play)
    accent_fg: str
    accent_hover: str
    button: str
    button_fg: str
    button_hover: str
    link: str        # (?) icons, focus ring
    log_bg: str
    log_fg: str
    tip_bg: str
    tip_fg: str
    ok: str          # "Saved." and other good news
    err: str         # problems in a form
    warn: str        # the warning sign on error popups
    note_bg: str     # "What to do next" / "How to fix it" boxes
    body: tuple      # (family, size[, "bold"]) or a list of those: the first installed family wins
    body_bold: tuple | list
    title: tuple | list  # wordmark and window headings
    tab: tuple | list    # tab labels and the main buttons
    mono: tuple
    wordmark: str = "RetroMLG"
    stripe: str | None = None  # thin band under the header
    relief: str = "flat"


THEMES: dict[str, Theme] = {
    # A: arcade cabinet at night. Indigo bezel, marquee magenta for the one action, pixel type for the
    # wordmark and tabs only (too hard to read for body text), phosphor log.
    "arcade": Theme(
        name="arcade", label="Arcade night",
        bg="#17142B", panel="#211D3D", header="#0F0D1F", header_fg="#FFD84A", header_muted="#8A84C0",
        fg="#E9E5FF", muted="#9590C2", field="#2E2952", field_fg="#F2EFFF", border="#3D3770",
        accent="#FF4FA3", accent_fg="#1A0B16", accent_hover="#FF7DBB",
        button="#352F63", button_fg="#E9E5FF", button_hover="#463F80",
        link="#4FE3F0", log_bg="#0C0A18", log_fg="#7CF7C8", tip_bg="#2E2952", tip_fg="#F2EFFF",
        ok="#7CF7C8", err="#FF6B8B", warn="#FFD84A", note_bg="#2E2952",
        body=("Chakra Petch", 10), body_bold=[("Chakra Petch SemiBold", 10), ("Chakra Petch", 10, "bold")],
        title=("Press Start 2P", 14), tab=("Press Start 2P", 8), mono=("VT323", 14),
    ),
    # B: console shell. Warm grey moulded plastic, charcoal label stripe, red like a power switch,
    # condensed industrial type like the moulded lettering on a cartridge slot.
    "console": Theme(
        name="console", label="Console shell",
        bg="#CDCAC4", panel="#E6E4DF", header="#38373D", header_fg="#ECEAE5", header_muted="#A9A6AE",
        fg="#232227", muted="#6E6B73", field="#F7F6F3", field_fg="#232227", border="#A9A5AD",
        accent="#C42B36", accent_fg="#FFFFFF", accent_hover="#D84550",
        button="#8F8A9C", button_fg="#FFFFFF", button_hover="#A29DB0",
        link="#5A4FA8", log_bg="#2C302A", log_fg="#C9D6B4", tip_bg="#38373D", tip_fg="#ECEAE5",
        ok="#2E7D32", err="#B00020", warn="#C77700", note_bg="#D6E3CF",
        body=("Barlow", 10), body_bold=[("Barlow SemiBold", 10), ("Barlow", 10, "bold")],
        stripe="#C42B36",
        title=("Barlow Condensed", 20, "bold"),
        tab=[("Barlow Condensed SemiBold", 12), ("Barlow Condensed", 12, "bold")], mono=("Share Tech Mono", 10),
    ),
    # C: studio. Calm slate for long sessions, a type family designed for legibility, and one
    # coin-yellow button so the next step is never in doubt.
    "studio": Theme(
        name="studio", label="Studio",
        bg="#1D2330", panel="#252C3B", header="#1D2330", header_fg="#F2F4F8", header_muted="#8C96AA",
        fg="#DCE2EC", muted="#8C96AA", field="#323B4E", field_fg="#F2F4F8", border="#3A4459",
        accent="#F2C14E", accent_fg="#221A05", accent_hover="#F7D27A",
        button="#343E53", button_fg="#DCE2EC", button_hover="#414C64",
        link="#8FB3FF", log_bg="#161B25", log_fg="#B9C3D4", tip_bg="#F2F4F8", tip_fg="#1D2330",
        ok="#7FD48A", err="#FF7A85", warn="#F2C14E", note_bg="#323B4E",
        body=("Atkinson Hyperlegible", 10), body_bold=("Atkinson Hyperlegible", 10, "bold"),
        title=("Atkinson Hyperlegible", 15, "bold"), tab=("Atkinson Hyperlegible", 10, "bold"),
        mono=("IBM Plex Mono", 9),
    ),
}
DEFAULT = "arcade"
current: Theme | None = None  # set by apply(); widgets read colours from here
font = None  # set by apply(): font(spec) -> a Tk font tuple using an installed family

# Colours code used before themes existed, kept for windows opened without apply() (tests, tools).
_FALLBACK = {"ok": "#2e7d32", "err": "#b00020", "warn": "#c77700", "muted": "#555555", "note_bg": "#eef5ea",
             "fg": "#000000", "panel": "#ececec", "link": "#3a6ea5", "field": "#ffffff", "border": "#a0a0a0",
             "accent": "#2461a2", "accent_fg": "#ffffff"}


def color(name: str) -> str:
    """A colour of the current look, e.g. color("ok") for success messages."""
    return getattr(current, name) if current else _FALLBACK[name]


def heading_font(size: int = 12):
    """Font for window headings: the look's title face at `size` (pixel fonts get smaller)."""
    if not current or font is None:
        return ("TkDefaultFont", size, "bold")
    fam, base, *rest = font(current.title)
    if fam == "Press Start 2P":
        size = max(8, size - 3)
    return (fam, size, *rest)


def names() -> dict[str, str]:
    """Look key -> name shown in the launcher."""
    return {k: t.label for k, t in THEMES.items()}


def load_fonts() -> None:
    fonts = [str(p) for p in sorted(FONT_DIR.glob("*.ttf"))]
    if not fonts:
        return
    try:
        if sys.platform == "win32":
            import ctypes
            for f in fonts:
                ctypes.windll.gdi32.AddFontResourceExW(f, 0x10, 0)  # FR_PRIVATE: only this process
        else:
            import ctypes
            import ctypes.util
            lib = ctypes.CDLL(ctypes.util.find_library("fontconfig") or "libfontconfig.so.1")
            lib.FcConfigAppFontAddFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            for f in fonts:
                lib.FcConfigAppFontAddFile(None, f.encode())
    except Exception:  # noqa: BLE001 - fonts are cosmetic
        pass


def apply(root, name: str | None = None) -> Theme:
    """Style the whole app. Call once, right after the Tk root is made."""
    global current
    from tkinter import font as tkfont
    from tkinter import ttk
    t = current = THEMES.get(name or "", THEMES[DEFAULT])

    have = set(tkfont.families(root))

    def f(spec):
        for cand in spec if isinstance(spec, list) else [spec]:
            if cand[0] in have:
                return tuple(cand)
        fam, size, *rest = spec[-1] if isinstance(spec, list) else spec
        return ("TkDefaultFont", size, *rest)
    global font
    font = f

    for named, spec in (("TkDefaultFont", t.body), ("TkTextFont", t.body), ("TkMenuFont", t.body),
                        ("TkHeadingFont", t.body_bold)):
        fam, size, *rest = f(spec)
        if fam != "TkDefaultFont":
            tkfont.nametofont(named).configure(family=fam, size=size, weight="bold" if "bold" in rest else "normal")

    os.environ["RETROMLG_THEME"] = t.name  # tasks started from the launcher (graphs) use the same look
    root.configure(background=t.panel)
    for opt, val in (("*Toplevel.background", t.panel), ("*Text.background", t.field), ("*Text.foreground", t.field_fg),
                     ("*Text.insertBackground", t.field_fg), ("*Text.selectBackground", t.accent),
                     ("*Text.selectForeground", t.accent_fg), ("*Text.relief", "flat"),
                     ("*Text.highlightThickness", 0), ("*Canvas.background", t.panel),
                     ("*Canvas.highlightThickness", 0),
                     ("*Label.background", t.panel), ("*Label.foreground", t.fg), ("*Frame.background", t.panel)):
        root.option_add(opt, val)
    root.option_add("*TCombobox*Listbox.background", t.field)
    root.option_add("*TCombobox*Listbox.foreground", t.field_fg)
    root.option_add("*TCombobox*Listbox.selectBackground", t.accent)
    root.option_add("*TCombobox*Listbox.selectForeground", t.accent_fg)
    root.option_add("*TCombobox*Listbox.font", f(t.body))

    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=t.panel, foreground=t.fg, fieldbackground=t.field, bordercolor=t.border,
                lightcolor=t.bg, darkcolor=t.bg, troughcolor=t.field, focuscolor=t.link,
                selectbackground=t.accent, selectforeground=t.accent_fg, insertcolor=t.fg, font=f(t.body))
    s.configure("TFrame", background=t.panel)
    s.configure("Header.TFrame", background=t.header)
    s.configure("TLabel", background=t.panel, foreground=t.fg)
    s.configure("Muted.TLabel", foreground=t.muted)
    s.configure("Header.TLabel", background=t.header, foreground=t.header_fg, font=f(t.body_bold))
    s.configure("HeaderMuted.TLabel", background=t.header, foreground=t.header_muted)
    s.configure("HeaderHelp.TLabel", background=t.header, foreground=t.link)
    s.configure("Wordmark.TLabel", background=t.header, foreground=t.header_fg, font=f(t.title))
    s.configure("Help.TLabel", foreground=t.link)

    s.configure("TButton", background=t.button, foreground=t.button_fg, borderwidth=0, padding=(10, 5),
                relief="flat", lightcolor=t.button, darkcolor=t.button, bordercolor=t.button, focusthickness=1)
    s.map("TButton", background=[("pressed", t.accent), ("active", t.button_hover)],
          lightcolor=[("active", t.button_hover)], darkcolor=[("active", t.button_hover)],
          bordercolor=[("focus", t.link)])
    s.configure("Accent.TButton", background=t.accent, foreground=t.accent_fg, padding=(18, 8),
                font=f(t.tab) if t.name == "arcade" else f(t.body_bold),
                lightcolor=t.accent, darkcolor=t.accent, bordercolor=t.accent)
    accent_states = [("disabled", t.field), ("active", t.accent_hover)]
    s.map("Accent.TButton", background=accent_states, lightcolor=accent_states, darkcolor=accent_states,
          bordercolor=accent_states, foreground=[("disabled", t.muted), ("active", t.accent_fg)])
    s.configure("Header.TButton", background=t.header if t.name != "studio" else t.button)
    s.configure("Link.TButton", background=t.panel, foreground=t.link, padding=(0, 4))
    s.map("Link.TButton", background=[("active", t.panel)])

    for w in ("TCombobox", "TSpinbox", "TEntry"):
        s.configure(w, fieldbackground=t.field, foreground=t.field_fg, background=t.button, arrowcolor=t.fg,
                    bordercolor=t.border, lightcolor=t.field, darkcolor=t.field, padding=(6, 3))
        s.map(w, fieldbackground=[("readonly", t.field)], foreground=[("readonly", t.field_fg)],
              bordercolor=[("focus", t.link)], selectbackground=[("readonly", t.field)],
              selectforeground=[("readonly", t.field_fg)], background=[("active", t.button_hover)])
    import tkinter as tk
    if not hasattr(root, "_theme_images"):  # keep references: Tk drops images Python forgets
        root._theme_images = (tk.PhotoImage(master=root, width=24, height=16),
                              tk.PhotoImage(master=root, width=24, height=16))
    off, on = root._theme_images
    _box(off, t, False)  # redrawn in place, so a look change updates every tick box
    _box(on, t, True)
    if "Themed.Checkbutton.indicator" not in s.element_names():
        s.element_create("Themed.Checkbutton.indicator", "image", off, ("selected", on), border=0, sticky="w")
    s.layout("TCheckbutton", [("Checkbutton.padding", {"sticky": "nswe", "children": [
        ("Themed.Checkbutton.indicator", {"side": "left", "sticky": ""}),
        ("Checkbutton.focus", {"side": "left", "sticky": "w", "children": [
            ("Checkbutton.label", {"sticky": "nswe"})]})]})])
    s.configure("TCheckbutton", background=t.panel, foreground=t.fg, padding=(0, 2))
    s.map("TCheckbutton", background=[("active", t.panel)])

    s.configure("TNotebook", background=t.header, borderwidth=0, tabmargins=(0, 0, 0, 0))
    s.configure("TNotebook.Tab", background=t.header, foreground=t.header_muted, padding=(16, 8), font=f(t.tab),
                borderwidth=0, lightcolor=t.header, darkcolor=t.header, bordercolor=t.header)
    s.map("TNotebook.Tab", background=[("selected", t.panel), ("active", t.header)],
          foreground=[("selected", t.fg), ("active", t.header_fg)],
          lightcolor=[("selected", t.panel)], darkcolor=[("selected", t.panel)], bordercolor=[("selected", t.panel)],
          expand=[("selected", (0, 0, 0, 0))])
    s.layout("TNotebook.Tab", [("Notebook.tab", {"sticky": "nswe", "children": [
        ("Notebook.padding", {"side": "top", "sticky": "nswe", "children": [
            ("Notebook.label", {"side": "top", "sticky": ""})]})]})])
    s.configure("TNotebook", lightcolor=t.panel, darkcolor=t.panel, bordercolor=t.panel)
    s.configure("Title.TLabel", font=heading_font(14), foreground=t.header_fg if t.name == "arcade" else t.fg)
    s.configure("Ok.TLabel", foreground=t.ok)
    s.configure("Err.TLabel", foreground=t.err)
    s.configure("TLabelframe", background=t.panel, bordercolor=t.border, lightcolor=t.panel, darkcolor=t.panel)
    s.configure("TLabelframe.Label", background=t.panel, foreground=t.header_fg if t.name == "arcade" else t.fg,
                font=f(t.body_bold))
    s.configure("TRadiobutton", background=t.panel, foreground=t.fg, indicatorbackground=t.field,
                indicatorforeground=t.accent, upperbordercolor=t.border, lowerbordercolor=t.border)
    s.map("TRadiobutton", background=[("active", t.panel)], indicatorbackground=[("selected", t.field)])
    s.configure("TSeparator", background=t.border)
    s.configure("Treeview", background=t.field, fieldbackground=t.field, foreground=t.field_fg, bordercolor=t.border,
                lightcolor=t.field, darkcolor=t.field, rowheight=24)
    s.map("Treeview", background=[("selected", t.accent)], foreground=[("selected", t.accent_fg)])
    s.configure("Treeview.Heading", background=t.button, foreground=t.button_fg, relief="flat",
                lightcolor=t.button, darkcolor=t.button, bordercolor=t.border, font=f(t.body_bold))
    s.map("Treeview.Heading", background=[("active", t.button_hover)])
    for sb in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        s.configure(sb, background=t.button, troughcolor=t.field, arrowcolor=t.fg, bordercolor=t.field,
                    lightcolor=t.button, darkcolor=t.button, gripcount=0, arrowsize=12)
        s.map(sb, background=[("active", t.button_hover)])
    return t


def _box(img, t: Theme, checked: bool) -> None:
    """Draw a 16x16 tick box (plus 8px gap) pixel by pixel into `img` (no image files to bundle)."""
    n = 16
    img.put(t.panel, to=(0, 0, n + 8, n))
    img.put(t.accent if checked else t.border, to=(0, 0, n, n))
    if not checked:
        img.put(t.field, to=(2, 2, n - 2, n - 2))
        return
    for x, y in [(4, 8), (5, 9), (6, 10), (7, 9), (8, 8), (9, 7), (10, 6), (11, 5)]:
        img.put(t.accent_fg, to=(x, y, x + 2, y + 2))


def mono_font(size: int = 10):
    """Fixed-width font for logs and copyable details."""
    if not current or font is None:
        return ("Consolas", size - 1)
    fam, base, *rest = font(current.mono)
    return (fam, base + size - 10, *rest) if fam != "TkDefaultFont" else ("TkFixedFont", size - 1)
