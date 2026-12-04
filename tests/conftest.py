import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pytest  # noqa: E402

from src.config import load_config  # noqa: E402

# Airstriker is a free homebrew ROM shipped inside Stable-Retro, so these tests need no user ROMs.
FREE_GAME = "genesis/Airstriker-Genesis"


def rom_available(cfg_name: str) -> bool:
    from src.env.retro_backend import _retro
    retro = _retro()
    game = load_config(cfg_name)["game"]
    try:
        retro.data.get_romfile_path(game)
        return True
    except FileNotFoundError:
        return False


@pytest.fixture
def free_cfg():
    return load_config(FREE_GAME)
