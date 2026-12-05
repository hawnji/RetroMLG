"""ROMs Stable-Retro doesn't know become custom games (src/tools/custom_games.py)."""
import json
import zipfile

import numpy as np
import pytest

from src.tools import custom_games as cg


@pytest.fixture
def custom_dir(tmp_path, monkeypatch):
    """custom_games/ in a temp folder (and Stable-Retro told about it) so tests never touch the real one."""
    from src.env.retro_backend import _retro
    retro = _retro()
    d = tmp_path / "custom_games"
    monkeypatch.setattr(cg, "CUSTOM_DIR", d)
    cg.register(retro)
    yield d
    retro.data.Integrations.CUSTOM_PATHS.remove(str(d))


def _airstriker() -> bytes:
    from src.env.retro_backend import _retro
    with open(_retro().data.get_romfile_path("Airstriker-Genesis-v0"), "rb") as f:
        return f.read()


def _tiny_nes() -> bytes:
    prg = bytearray(b"\xea" * 0x8000)  # NOPs, then JMP $8000 forever
    prg[0:3] = b"\x4c\x00\x80"
    prg[0x7FFC:0x7FFE] = b"\x00\x80"  # reset vector
    return b"NES\x1a\x02\x01" + b"\0" * 10 + bytes(prg) + b"\0" * 0x2000


def test_names_and_lookalikes():
    assert cg.base_name("Super Mario Bros. + Duck Hunt (USA).zip") == "SuperMarioBrosDuckHunt"
    assert cg.base_name("[!] (E).nes") == "Game" and cg.base_name("1942 (J).nes") == "Game1942"
    taken = {"SuperMarioBros-Nes-v0"}
    assert cg.game_id_for("Super Mario Bros (Hack).nes", "Nes", taken) == "SuperMarioBrosCustom-Nes-v0"
    taken.add("SuperMarioBrosCustom-Nes-v0")
    assert cg.game_id_for("Super Mario Bros.nes", "Nes", taken) == "SuperMarioBrosCustom3-Nes-v0"
    known = ["SuperMarioBros-Nes-v0", "SuperMarioBros3-Nes-v0", "SuperMarioBros-Snes-v0", "Duck-Nes-v0"]
    assert cg.similar_game("Super Mario Bros. + Duck Hunt (USA).nes", "Nes", known) == "SuperMarioBros-Nes-v0"
    assert cg.similar_game("Super Mario Bros. 3 (Rev 1).nes", "Nes", known) == "SuperMarioBros3-Nes-v0"
    assert cg.similar_game("Tetris.nes", "Nes", known) is None


def test_platforms_and_headers():
    nes = _tiny_nes()
    assert cg.detect_platform("x.nes", nes) == "Nes"
    rom, sha = cg.clean_rom("x.nes", nes, "Nes")
    assert rom == nes and sha == __import__("hashlib").sha1(nes[16:]).hexdigest()
    with pytest.raises(cg.NotARom, match="iNES"):
        cg.clean_rom("x.nes", nes[16:], "Nes")
    snes = bytes(range(256)) * 4 * 256  # 256 KB
    assert cg.clean_rom("x.smc", b"\0" * 512 + snes, "Snes")[0] == snes  # copier header dropped
    gen = _airstriker()
    assert cg.detect_platform("x.bin", gen) == "Genesis" and cg.detect_platform("x.bin", b"\0" * 4096) == "Atari2600"
    gen += b"\0" * (-len(gen) % 0x4000)  # real .smd files hold whole 16 KB blocks
    smd = bytearray()  # interleave Airstriker the .smd way and get the original back
    for i in range(0, len(gen), 0x4000):
        block = gen[i:i + 0x4000]
        smd += block[1::2] + block[0::2]
    assert cg.clean_rom("x.smd", b"\0" * 512 + bytes(smd), "Genesis")[0] == gen
    with pytest.raises(cg.NotARom, match="aren't a console"):
        cg.detect_platform("x.iso", b"1234")


def test_unknown_rom_becomes_a_playable_custom_game(custom_dir, tmp_path, capsys):
    from src.app import list_configs
    from src.env.retro_backend import RetroBackend
    from src.tools import import_roms
    tmp_path = tmp_path / "in"
    tmp_path.mkdir()
    hack = bytearray(_airstriker())
    hack[-1] ^= 0xFF  # one byte different: no longer the dump Stable-Retro knows
    (tmp_path / "Airstriker (Hack).md").write_bytes(bytes(hack))
    with zipfile.ZipFile(tmp_path / "Super Mario Bros. + Duck Hunt (USA).zip", "w") as z:
        z.writestr("Super Mario Bros. + Duck Hunt (USA).nes", _tiny_nes())
        z.writestr("readme.txt", "not a rom")
    res = import_roms.import_paths([tmp_path])
    games = {g: s for _f, g, s in res["custom"]}
    assert games == {"AirstrikerCustom-Genesis-v0": "Airstriker-Genesis-v0",
                     "SuperMarioBrosDuckHunt-Nes-v0": "SuperMarioBros-Nes-v0"}
    assert not res["unknown"]
    out = capsys.readouterr().out
    assert "CUSTOM_GAME SuperMarioBrosDuckHunt-Nes-v0|SuperMarioBros-Nes-v0" in out
    folder = custom_dir / "SuperMarioBrosDuckHunt-Nes-v0"
    assert (folder / "rom.nes").read_bytes() == _tiny_nes()
    assert cg.info("SuperMarioBrosDuckHunt-Nes-v0")["similar_to"] == "SuperMarioBros-Nes-v0"
    assert "retro:AirstrikerCustom-Genesis-v0" in list_configs()

    # importing the same files again reuses the games instead of making copies
    again = import_roms.import_paths([tmp_path])
    assert not again["custom"] and sorted(g for _f, g in again["imported"]) == sorted(games)

    for game in games:  # both boot and run in the emulator
        b = RetroBackend(game)
        b.reset()
        for _ in range(10):
            b.step(np.zeros(len(b.buttons), np.uint8))
        assert b.frame().ndim == 3 and b.ram().size > 0
        b.close()


def test_copy_rewards_from_the_known_game(custom_dir, tmp_path, monkeypatch):
    import src.config as config
    from src.config import load_config
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path / "configs")
    (tmp_path / "configs" / "nes").mkdir(parents=True)
    orig = {"game": "SuperMarioBros-Nes-v0", "console": "nes", "state": "Level1-1",
            "ram": {"vars": {"lives": {"address": 1882}}}, "reward": {"rules": [{"var": "lives", "on": "decrease",
                                                                                  "reward": -1}]}}
    (tmp_path / "configs" / "nes" / "SuperMarioBros-Nes.json").write_text(json.dumps(orig))
    (custom_dir / "SuperMarioBrosDuckHunt-Nes-v0").mkdir(parents=True)
    out = cg.copy_config("SuperMarioBros-Nes-v0", "SuperMarioBrosDuckHunt-Nes-v0")
    ram_map = json.loads((custom_dir / "SuperMarioBrosDuckHunt-Nes-v0" / "data.json").read_text())
    assert "lives" in ram_map["info"]  # Stable-Retro's own RAM map for Super Mario Bros came along
    assert out.name == "SuperMarioBrosDuckHunt-Nes.json"
    cfg = load_config(out)
    assert cfg["game"] == "SuperMarioBrosDuckHunt-Nes-v0" and cfg["state"] is None  # other ROM's states don't fit
    assert cfg["reward"]["rules"] == orig["reward"]["rules"] and "may not match" in cfg["notes"]
    assert cg.copy_config("Tetris-GameBoy-v0", "X-GameBoy-v0") is None


def test_custom_game_popup_text_and_broken_rom_error():
    from src.ui.custom_game import message, pretty
    from src.ui.errors import explain
    assert pretty("SuperMarioBrosDuckHunt-Nes-v0") == "Super Mario Bros Duck Hunt (NES)"
    assert pretty("SuperMarioBros3-Nes-v0") == "Super Mario Bros 3 (NES)"
    what, todo = message("SuperMarioBrosDuckHunt-Nes-v0", "SuperMarioBros-Nes-v0", True)
    assert "custom game" in what and "same memory spots" in what and "F5" in todo
    assert "copy" not in message("X-Nes-v0", None, False)[0].lower()
    p = explain("Traceback (most recent call last):\nRuntimeError: Could not load ROM")
    assert p.title == "The emulator couldn't start this game" and p.action == "add_roms"
