"""Launcher looks: every look is complete, its fonts ship with the app, and switching looks works."""
import os
import re
from dataclasses import fields
from pathlib import Path

import pytest

from src.ui import theme
from tests.test_launcher_ui import _has_display

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _families(spec):
    return [c[0] for c in (spec if isinstance(spec, list) else [spec])]


def test_every_look_is_complete():
    assert theme.DEFAULT in theme.THEMES
    for key, t in theme.THEMES.items():
        assert t.name == key and t.label
        for f in fields(t):
            v = getattr(t, f.name)
            if f.type == "str" and f.name not in ("name", "label", "wordmark", "relief"):
                assert HEX.match(v), (key, f.name, v)


def test_look_fonts_are_bundled():
    shipped = {p.name for p in theme.FONT_DIR.glob("*.ttf")}
    assert (theme.FONT_DIR / "LICENSES.txt").exists()
    file_prefix = {fam.replace(" ", "").replace("SemiBold", "-SemiBold") for t in theme.THEMES.values()
                   for spec in (t.body, t.body_bold, t.title, t.tab, t.mono) for fam in _families(spec)}
    for prefix in file_prefix:
        base = prefix.split("-")[0]
        assert any(n.startswith(base) for n in shipped), f"no font file for {prefix}"
    spec = (Path(__file__).parents[1] / "packaging" / "retromlg.spec").read_text()
    assert '"src", "ui", "fonts"' in spec


def test_colour_fallbacks_without_a_look(monkeypatch):
    monkeypatch.setattr(theme, "current", None)
    assert HEX.match(theme.color("ok"))
    assert theme.heading_font(12)[0] == "TkDefaultFont"


@pytest.mark.skipif(not (os.environ.get("DISPLAY") or os.name == "nt") or not _has_display(),
                    reason="needs tkinter and a display")
def test_switching_looks(tmp_path):
    from src.app import Launcher
    from src.ui.store import Store
    app = Launcher(store=Store(tmp_path / "s.json"))
    try:
        for key in theme.THEMES:
            app.set_look(key)
            app.root.update()
            assert app.theme.name == key and theme.current.name == key
            assert app.log.cget("background").lower() == app.theme.log_bg.lower()
            assert os.environ["RETROMLG_THEME"] == key  # graphs started from here follow the look
        assert Store(tmp_path / "s.json").get("theme") == key
    finally:
        app.root.destroy()
