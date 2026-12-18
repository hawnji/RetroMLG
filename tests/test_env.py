import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from src.env.base_env import RetroMLGEnv
from tests.conftest import rom_available


def test_gym_api(free_cfg):
    env = RetroMLGEnv(free_cfg)
    check_env(env, warn=False)
    obs, info = env.reset()
    assert obs.shape == (4, 84, 84) and obs.dtype == np.uint8
    assert set(info["vars"]) == {"score", "lives", "gameover", "player_x"}
    env.close()


def test_episode_ends_from_config_rules(free_cfg):
    env = RetroMLGEnv(free_cfg)
    env.reset()
    total, term = 0.0, False
    for _ in range(3000):
        _, r, term, trunc, info = env.step(0)  # do nothing -> lose all lives
        total += r
        if term or trunc:
            break
    assert term and info["vars"]["lives"] == 0
    assert total == pytest.approx(-15.0)  # 3 lives x -5 from the "decrease" rule
    env.close()


def test_buttons_mode(free_cfg):
    env = RetroMLGEnv(free_cfg, action_mode="buttons", frame_skip=1)
    env.reset()
    assert env.action_space.n == len(env.buttons)
    env.step(np.zeros(len(env.buttons), np.int8))
    assert env.render().ndim == 3
    env.close()


@pytest.mark.skipif(not rom_available("nes/SuperMarioBros-Nes"), reason="SMB ROM not imported")
def test_smb_moves_right_for_reward():
    env = RetroMLGEnv("nes/SuperMarioBros-Nes")
    _, info = env.reset()
    x0, total = info["vars"]["x_pos"], 0.0
    for _ in range(60):
        _, r, term, trunc, info = env.step(3)  # RIGHT + B (run)
        total += r
        if term:
            break
    assert info["vars"]["x_pos"] > x0 and total > 0
    env.close()
