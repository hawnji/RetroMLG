"""Custom games: ROMs that Stable-Retro doesn't know (other dumps, multicarts, hacks, homebrew).

Stable-Retro only accepts the exact ROM dumps it has integration data for. Any other ROM of a supported
console gets its own "custom integration" folder instead, in custom_games/ next to RetroMLG (the exe or
the repo):

    custom_games/<Name>-<Console>-v0/
        rom.<ext>        the ROM (copier headers removed, .smd de-interleaved)
        rom.sha          its SHA-1, so Stable-Retro lists it as installed
        data.json        no named RAM values yet (find them with the RAM inspector, F2)
        scenario.json    no built-in reward or game over: RetroMLG's own config or curiosity decide
        metadata.json    where it came from, and a known game it looks like (if any)

Such a game boots from power-on (menus included), so make a save state (Play myself, F5) where tries
should start. It shows up in the Game list as retro:<Name>-<Console>-v0 until it gets a config.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from src.config import REPO_ROOT

CUSTOM_DIR = REPO_ROOT / "custom_games"

# File extension -> Stable-Retro platform. .bin is checked by content (Genesis vs Atari 2600).
PLATFORMS = {".nes": "Nes", ".sfc": "Snes", ".smc": "Snes", ".md": "Genesis", ".gen": "Genesis",
             ".smd": "Genesis", ".gb": "GameBoy", ".gbc": "GbColor", ".gba": "GbAdvance", ".sms": "Sms",
             ".gg": "GameGear", ".pce": "PCEngine", ".a26": "Atari2600", ".32x": "32x"}
CONSOLE_NAMES = {"Nes": "NES", "Snes": "SNES", "Genesis": "Genesis / Mega Drive", "GameBoy": "Game Boy",
                 "GbColor": "Game Boy Color", "GbAdvance": "Game Boy Advance", "Sms": "Master System",
                 "GameGear": "Game Gear", "PCEngine": "PC Engine", "Atari2600": "Atari 2600", "32x": "32X"}
# The extension Stable-Retro looks for (rom.<ext>) on each platform.
ROM_EXT = {"Nes": ".nes", "Snes": ".sfc", "Genesis": ".md", "GameBoy": ".gb", "GbColor": ".gbc",
           "GbAdvance": ".gba", "Sms": ".sms", "GameGear": ".gg", "PCEngine": ".pce", "Atari2600": ".a26",
           "32x": ".32x"}
MAX_ROM = 0x2000000  # 32 MiB, Stable-Retro's own limit


class NotARom(ValueError):
    """The file can't be used as a custom game; str() is a one-line reason for the user."""


def register(retro) -> None:
    """Make Stable-Retro see custom_games/ (called by every process before it lists or opens games)."""
    path = str(CUSTOM_DIR)
    retro.data.Integrations._init()
    if path not in retro.data.Integrations.CUSTOM_PATHS:
        CUSTOM_DIR.mkdir(exist_ok=True)
        retro.data.add_custom_integration(path)


def detect_platform(name: str, data: bytes) -> str:
    ext = Path(name).suffix.lower()
    if ext == ".bin":
        if data[0x100:0x104] == b"SEGA" or data[0x300:0x304] == b"SEGA":
            return "Genesis"
        if len(data) <= 0x10000:
            return "Atari2600"
        raise NotARom("a .bin file RetroMLG can't place (not a Genesis or Atari 2600 ROM)")
    if ext not in PLATFORMS:
        raise NotARom(f"'{ext or 'no extension'}' files aren't a console RetroMLG supports "
                      "(NES, SNES, Genesis, Game Boy, GBA, Master System, Game Gear, PC Engine, Atari 2600)")
    return PLATFORMS[ext]


def _deinterleave_smd(body: bytes) -> bytes:
    """.smd (Super Magic Drive) stores 16 KB blocks as odd bytes then even bytes."""
    out = bytearray()
    for i in range(0, len(body), 0x4000):
        block = body[i:i + 0x4000]
        half = len(block) // 2
        for j in range(half):
            out.append(block[half + j])
            out.append(block[j])
    return bytes(out)


def clean_rom(name: str, data: bytes, platform: str) -> tuple[bytes, str]:
    """ROM bytes as the emulator wants them, and the SHA-1 Stable-Retro would compute for them."""
    if not data:
        raise NotARom("the file is empty")
    if len(data) > MAX_ROM:
        raise NotARom("the file is too big to be a ROM of these consoles")
    ext = Path(name).suffix.lower()
    if platform == "Nes":
        if data[:4] != b"NES\x1a":
            raise NotARom("this .nes file has no iNES header, which the NES emulator needs; "
                          "try another copy of the game")
        return data, hashlib.sha1(data[16:]).hexdigest()  # Stable-Retro hashes NES ROMs without the header
    if platform == "Snes" and len(data) % 1024 == 512:
        data = data[512:]  # copier header
    if platform == "Genesis" and ext == ".smd" and (len(data) % 0x4000 == 512 or data[8:10] == b"\xaa\xbb"):
        data = _deinterleave_smd(data[512:])
    return data, hashlib.sha1(data).hexdigest()


def _words(stem: str) -> list[str]:
    stem = re.sub(r"[(\[{].*?[)\]}]", " ", stem)  # (USA), [!], {hack}...
    return [w for w in re.split(r"[^0-9A-Za-z]+", stem) if w]


def base_name(file_name: str) -> str:
    """'Super Mario Bros. + Duck Hunt (USA).nes' -> 'SuperMarioBrosDuckHunt'."""
    words = _words(Path(file_name).stem)
    name = "".join(w[0].upper() + w[1:] for w in words) or "Game"
    return ("Game" + name) if name[0].isdigit() else name


def _stem(game: str) -> str:
    """'SuperMarioBros-Nes-v0' -> 'SuperMarioBros'."""
    return re.sub(r"-v\d+$", "", game).rsplit("-", 1)[0]


def game_id_for(file_name: str, platform: str, taken: set[str]) -> str:
    """A new game id that clashes with no installed or known game (a clash would hide the other one)."""
    name = base_name(file_name)
    for i in range(1, 1000):
        cand = f"{name}{'Custom' if i > 1 else ''}{i if i > 2 else ''}-{platform}-v0"
        if cand not in taken:
            return cand
    raise NotARom("too many custom games with this name")


def similar_game(file_name: str, platform: str, known_games) -> str | None:
    """A known Stable-Retro game this file looks like by name (e.g. a multicart or other release)."""
    me = base_name(file_name).lower()
    best = None
    for g in known_games:
        if not re.search(rf"-{re.escape(platform)}(-v\d+)?$", g):
            continue
        stem = _stem(g).lower()
        if len(stem) >= 4 and me.startswith(stem) and (best is None or len(stem) > len(_stem(best))):
            best = g
    return best


def create(file_name: str, data: bytes, sha: str, platform: str, game: str, similar: str | None) -> Path:
    folder = CUSTOM_DIR / game
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"rom{ROM_EXT[platform]}").write_bytes(data)
    (folder / "rom.sha").write_text(sha + "\n")
    (folder / "data.json").write_text(json.dumps({"info": {}}, indent=2))
    (folder / "scenario.json").write_text(json.dumps({"done": {"variables": {}}, "reward": {"variables": {}}},
                                                     indent=2))
    meta = {"retromlg": {"source_file": file_name, "console": platform}}
    if similar:
        meta["retromlg"]["similar_to"] = similar
    (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
    return folder


def info(game: str) -> dict:
    """RetroMLG's notes on a custom game ({} for a normal Stable-Retro game)."""
    try:
        return json.loads((CUSTOM_DIR / game / "metadata.json").read_text()).get("retromlg", {})
    except (OSError, ValueError):
        return {}


def is_custom(game: str) -> bool:
    return (CUSTOM_DIR / game / "rom.sha").exists()


def copy_config(similar: str, game: str) -> Path | None:
    """Copy the tuned config of `similar` (rewards, RAM values) for the custom `game`. None if it has none.
    The start state is dropped (save states of another ROM don't load into this one), and the known
    game's RAM map and scenario are copied into the custom game's folder."""
    from src.config import CONFIG_DIR, console_of
    for p in sorted(CONFIG_DIR.glob("*/*.json")):
        try:
            raw = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if raw.get("game") != similar:
            continue
        raw["game"] = game
        raw.pop("state", None)
        raw["notes"] = (f"Copied from {p.relative_to(CONFIG_DIR).as_posix()} ({similar}). This ROM is a different "
                        "version, so the RAM addresses may not match: check them with the RAM inspector.")
        out = CONFIG_DIR / console_of(game) / (re.sub(r"-v\d+$", "", game) + ".json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(raw, indent=2) + "\n")
        _copy_ram_map(similar, game)
        return out
    return None


def _copy_ram_map(similar: str, game: str) -> None:
    """Use the known game's Stable-Retro RAM map (data.json) and scenario too, so config values read
    through it ({"info": "score"}) and its game-over check work, if the RAM layout is the same."""
    from src.env.retro_backend import _retro
    data = _retro().data
    for name in ("data.json", "scenario.json"):
        src = data.get_file_path(similar, name, data.Integrations.STABLE)
        if src and (CUSTOM_DIR / game).is_dir():
            (CUSTOM_DIR / game / name).write_bytes(Path(src).read_bytes())
