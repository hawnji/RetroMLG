"""Import your own ROMs into Stable-Retro. In the launcher: Add ROMs... (or drag ROM files onto the window).

    python -m src.tools.import_roms roms/                  a folder (searched recursively)
    python -m src.tools.import_roms "Super Mario Bros.nes" any.zip   single files work too

Files are matched by SHA-1 against Stable-Retro's integration data, so only the exact dumps it knows
are accepted. Each file gets a one-line result; zips are searched inside.
"""
from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path

from src.config import ROMS_DIR

ROM_EXTENSIONS = (".nes", ".sfc", ".smc", ".md", ".gen", ".smd", ".bin", ".gb", ".gbc", ".gba", ".sms",
                  ".gg", ".pce", ".a26", ".32x", ".zip")


def _files(paths):
    for p in map(Path, paths):
        if p.is_dir():
            for root, _dirs, files in os.walk(p):
                for f in sorted(files):
                    yield Path(root) / f
        elif p.is_file():
            yield p
        else:
            print(f"  not found: {p}")


def import_paths(paths) -> dict[str, list]:
    """Import every ROM found under `paths`. Returns {"imported": [(file, game)], "unknown": [file]}."""
    from src.env.retro_backend import _retro
    data = _retro().data
    known = data.get_known_hashes()
    imported, unknown = [], []

    def try_rom(name: str, f) -> str | None:
        try:
            rom, sha = data.groom_rom(name, f)
        except (OSError, ValueError):
            return None
        if sha not in known:
            return None
        game, ext, curpath = known[sha]
        game_path = Path(curpath) / game
        (game_path / f"rom{ext}").write_bytes(rom)
        try:  # some integrations also look for the ROM under its original file name
            original = json.loads((game_path / "metadata.json").read_text()).get("original_rom_name")
            if original:
                (game_path / original).write_bytes(rom)
        except (OSError, ValueError):
            pass
        return game

    def walk_zip(f, label: str) -> list[str]:
        found = []
        with zipfile.ZipFile(f) as zf:
            for entry in zf.infolist():
                with zf.open(entry) as inner:
                    if entry.filename.lower().endswith(".zip"):
                        found += walk_zip(inner, label)
                    elif (g := try_rom(entry.filename, inner)):
                        found.append(g)
        return found

    for path in _files(paths):
        with open(path, "rb") as f:
            games = [g] if (g := try_rom(path.name, f)) else []
            if not games and path.suffix.lower() == ".zip":
                f.seek(0)
                try:
                    games = walk_zip(f, path.name)
                except zipfile.BadZipFile:
                    pass
        if games:
            for g in games:
                imported.append((path, g))
                print(f"  OK  {path.name}  ->  {g}")
        elif path.suffix.lower() in ROM_EXTENSIONS:
            unknown.append(path)
            print(f"  --  {path.name}: not a ROM version Stable-Retro knows (it needs the exact dump, "
                  "e.g. the 'World' or 'USA' release with no hacks or headers)")
    return {"imported": imported, "unknown": unknown}


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:]) or [str(ROMS_DIR)]
    print("Importing ROMs from: " + ", ".join(argv))
    res = import_paths(argv)
    n = len(res["imported"])
    print(f"Imported {n} game{'s' * (n != 1)}." + (" Pick it in the Game list." if n else ""))
    for _f, g in res["imported"]:
        print(f"IMPORTED_GAME {g}")  # read by the launcher to select the new game


if __name__ == "__main__":
    main()
