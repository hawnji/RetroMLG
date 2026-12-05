"""Import your own ROMs. In the launcher: Add ROMs... (or drag ROM files onto the window).

    python -m src.tools.import_roms roms/                  a folder (searched recursively)
    python -m src.tools.import_roms "Super Mario Bros.nes" any.zip   single files work too

A ROM that Stable-Retro knows (matched by SHA-1) is installed as that game, with its RAM map and
scenario. Any other ROM of a supported console (another release, a multicart, a hack, homebrew) is
added as a custom game (see src/tools/custom_games.py). Each file gets a one-line result; zips are
searched inside.
"""
from __future__ import annotations

import io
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
    """Import every ROM found under `paths`. Returns {"imported": [(file, game)], "custom": [(file, game,
    similar_known_game_or_None)], "unknown": [(file, reason)]}. Custom games are also in "imported"."""
    from src.env.retro_backend import _retro
    from src.tools import custom_games as cg
    data = _retro().data
    known = data.get_known_hashes()
    all_games = set(data.list_games(data.Integrations.ALL))
    stable_games = data.list_games(data.Integrations.STABLE)
    imported, custom, unknown = [], [], []

    def install_known(name: str, raw: bytes) -> str | None:
        try:
            rom, sha = data.groom_rom(name, io.BytesIO(raw))
        except (OSError, ValueError, TypeError, IndexError):
            return None
        if sha not in known:
            return None
        game, ext, curpath = known[sha]
        game_path = Path(curpath) / game
        if not game_path.is_absolute():
            game_path = Path(data.path()) / game_path
        (game_path / f"rom{ext}").write_bytes(rom)
        try:  # some integrations also look for the ROM under its original file name
            original = json.loads((game_path / "metadata.json").read_text()).get("original_rom_name")
            if original:
                (game_path / original).write_bytes(rom)
        except (OSError, ValueError):
            pass
        return game

    def add_custom(name: str, raw: bytes, label: str) -> str | None:
        try:
            platform = cg.detect_platform(name, raw)
            rom, sha = cg.clean_rom(name, raw, platform)
        except cg.NotARom as e:
            unknown.append((label, str(e)))
            print(f"  --  {label}: {e}")
            return None
        if sha in known:  # already added (as a custom game) under another file name
            game = known[sha][0]
            print(f"  OK  {label}  ->  {game} (already added)")
            return game
        game = cg.game_id_for(name, platform, all_games)
        similar = cg.similar_game(name, platform, stable_games)
        cg.create(Path(name).name, rom, sha, platform, game, similar)
        all_games.add(game)
        known[sha] = (game, cg.ROM_EXT[platform], str(cg.CUSTOM_DIR))
        custom.append((label, game, similar))
        note = f"; looks like a different version of {similar}" if similar else ""
        print(f"  OK  {label}  ->  {game} (custom game: Stable-Retro doesn't know this exact ROM{note})")
        print(f"CUSTOM_GAME {game}|{similar or ''}")  # read by the launcher
        return game

    def is_rom_name(name: str) -> bool:
        return Path(name).suffix.lower() in ROM_EXTENSIONS

    def one(name: str, raw: bytes, label: str) -> list[str]:
        if name.lower().endswith(".zip"):
            try:
                return walk_zip(io.BytesIO(raw), label)
            except zipfile.BadZipFile:
                unknown.append((label, "not a valid .zip file"))
                print(f"  --  {label}: not a valid .zip file")
                return []
        if (g := install_known(name, raw)):
            print(f"  OK  {label}  ->  {g}")
            return [g]
        if is_rom_name(name):
            return [g] if (g := add_custom(name, raw, label)) else []
        return []

    def walk_zip(f, label: str) -> list[str]:
        found = []
        with zipfile.ZipFile(f) as zf:
            for entry in zf.infolist():
                if entry.is_dir() or entry.file_size > cg.MAX_ROM:
                    continue
                if is_rom_name(entry.filename):
                    found += one(entry.filename, zf.read(entry), f"{label} / {Path(entry.filename).name}")
        return found

    for path in _files(paths):
        if not is_rom_name(path.name):
            continue
        try:
            raw = path.read_bytes() if path.stat().st_size <= 4 * cg.MAX_ROM else b""
        except OSError as e:
            unknown.append((path.name, f"can't read the file ({e.strerror})"))
            print(f"  --  {path.name}: can't read the file ({e.strerror})")
            continue
        games = one(path.name, raw, path.name)
        if not games and path.suffix.lower() == ".zip" and not any(u[0].startswith(path.name) for u in unknown):
            unknown.append((path.name, "no ROM files inside"))
            print(f"  --  {path.name}: no ROM files inside")
        imported += [(path, g) for g in games]
    return {"imported": imported, "custom": custom, "unknown": unknown}


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:]) or [str(ROMS_DIR)]
    print("Importing ROMs from: " + ", ".join(argv))
    res = import_paths(argv)
    n = len(res["imported"])
    print(f"Imported {n} game{'s' * (n != 1)}." + (" Pick it in the Game list." if n else ""))
    if res["custom"]:
        print("Custom games start from power-on (menus included): use Play myself and F5 to save a start "
              "state, and Edit rewards... to say what is good (or train with curiosity).")
    for _f, g in res["imported"]:
        print(f"IMPORTED_GAME {g}")  # read by the launcher to select the new game


if __name__ == "__main__":
    main()
