"""RND curiosity: mode resolution, configs for untuned games, novelty actually drops for seen screens."""
import csv
from io import BytesIO
from zipfile import ZipFile

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents import train
from src.config import console_of, load_config
from src.rewards.curiosity import VecRND, resolve_mode

AUTO_GAME = "retro:Airstriker-Genesis-v0"


def test_resolve_mode(free_cfg):
    assert resolve_mode(free_cfg) == "off"            # tuned game: auto -> off
    assert resolve_mode(free_cfg, "mix") == "mix"
    untuned = load_config(AUTO_GAME)
    assert resolve_mode(untuned) == "only"            # no reward rules: auto -> only
    assert resolve_mode({**untuned, "reward": {**untuned["reward"], "curiosity": True}}) == "mix"
    with pytest.raises(ValueError):
        resolve_mode(free_cfg, "bogus")


def test_auto_config():
    cfg = load_config(AUTO_GAME)
    assert cfg["game"] == "Airstriker-Genesis-v0" and cfg["console"] == "genesis"
    assert cfg["_slug"] == "Airstriker-Genesis" and cfg["done"]["use_backend"] and not cfg["reward"]["rules"]
    assert console_of("SuperMarioBros-Nes-v0") == "nes" and console_of("Tetris-GameBoy") == "gameboy"


class _Screens(gym.Env):
    """Shows screen `pattern` (a fixed random image) every step."""
    observation_space = gym.spaces.Box(0, 255, (4, 84, 84), np.uint8)
    action_space = gym.spaces.Discrete(2)

    def __init__(self):
        self.pattern = 0
        self.images = np.random.default_rng(0).integers(0, 256, (3, 4, 84, 84), dtype=np.uint8)

    def reset(self, *, seed=None, options=None):
        return self.images[self.pattern], {}

    def step(self, action):
        return self.images[self.pattern], 1.0, False, False, {}


def test_novelty_drops_for_seen_screens():
    venv = VecRND(DummyVecEnv([_Screens]), "only", train_every=64, batch_size=32, epochs=4, device="cpu")
    venv.reset()
    imgs = venv.venv.envs[0].images[:, -1:]
    before = venv.intrinsic(imgs)
    for _ in range(400):                                  # only ever show screen 0
        venv.step(np.array([0]))
    after = venv.intrinsic(imgs)
    assert after[0] < 0.2 * before[0], (before, after)   # seen screen became predictable
    assert after[1] > 3 * after[0] and after[2] > 3 * after[0]  # unseen screens still novel
    _, rew, _, infos = venv.step(np.array([0]))
    assert infos[0]["r_ext"] == 1.0 and rew[0] == pytest.approx(infos[0]["r_int"])  # "only" drops ext


def test_train_untuned_game_with_curiosity(tmp_path):
    run = train.main(["--config", AUTO_GAME, "--timesteps", "256", "--n-envs", "2", "--n-steps", "64",
                      "--checkpoint-every", "128", "--curiosity-coef", "0.25",
                      "--runs-dir", str(tmp_path)])
    assert (run / "rnd.pt").exists()
    with open(run / "logs" / "progress.csv") as f:
        row = next(csv.DictReader(f))
    assert float(row["rnd/int_raw"]) > 0
    # resume by run dir (continues in place) reloads the saved RND state; mix mode also works
    saved = torch.load(run / "rnd.pt", weights_only=False)["obs_rms"][2]
    run2 = train.main(["--resume", str(run), "--curiosity", "mix", "--timesteps", "128", "--n-envs", "1",
                       "--n-steps", "64", "--runs-dir", str(tmp_path)])
    assert run2 == run
    assert load_config(run2 / "config.json")["reward"]["curiosity_coef"] == 0.25
    assert torch.load(run / "rnd.pt", weights_only=False)["obs_rms"][2] > saved  # kept counting, not reset
    # resume from a checkpoint file also finds it
    ckpt = run / "checkpoints" / "ppo_128_steps.zip"
    with ZipFile(ckpt) as archive:
        earlier = torch.load(BytesIO(archive.read("rnd.pt")), weights_only=False)["obs_rms"][2]
    assert earlier < saved
    run3 = train.main(["--resume", str(ckpt), "--timesteps", "64", "--n-envs", "1", "--n-steps", "64",
                       "--runs-dir", str(tmp_path)])
    assert (run3 / "rnd.pt").exists()
    branched = torch.load(run3 / "rnd.pt", weights_only=False)["obs_rms"][2]
    assert earlier < branched < saved
