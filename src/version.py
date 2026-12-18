"""RetroMLG's version, shown in the launcher title bar, its bottom bar and Help > About.

Bump VERSION before tagging a release (tag v0.4.0 -> VERSION = "0.4.0"). The windows-exe workflow
writes src/_build.py with the tag (or commit) it built from, so every exe can say exactly what it is.
"""
from __future__ import annotations

VERSION = "0.4.0"


def build_info() -> dict:
    try:
        from src import _build  # written by the windows-exe workflow, not in git
        return {"tag": getattr(_build, "TAG", ""), "commit": getattr(_build, "COMMIT", ""),
                "date": getattr(_build, "DATE", "")}
    except ImportError:
        return {}


def version_string() -> str:
    """'0.2.0' for a tagged release build, '0.1.0 (test build 1a2b3c4)' for an on-demand build,
    '0.1.0 (dev)' when run from source."""
    b = build_info()
    if b.get("tag"):
        return b["tag"].removeprefix("v")
    if b.get("commit"):
        return f"{VERSION} (test build {b['commit'][:7]})"
    return f"{VERSION} (dev)"
