import json

import pytest

from src.config import CONFIG_DIR, ConfigError, load_config, validate

ALL = sorted(p for p in CONFIG_DIR.rglob("*.json"))


@pytest.mark.parametrize("path", ALL, ids=lambda p: p.stem)
def test_config_valid(path):
    cfg = load_config(path)
    assert cfg["console"] == path.parent.name


def test_name_lookup():
    assert load_config("nes/SuperMarioBros-Nes")["game"] == "SuperMarioBros-Nes-v0"


def test_bad_rule_rejected(free_cfg):
    free_cfg["reward"]["rules"].append({"var": "nope", "op": "delta"})
    with pytest.raises(ConfigError):
        validate(free_cfg)


def test_smb_actions_match_nes_pad():
    nes = {"B", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A"}
    cfg = json.loads((CONFIG_DIR / "nes/SuperMarioBros-Nes.json").read_text())
    assert {b for combo in cfg["actions"] for b in combo} <= nes
