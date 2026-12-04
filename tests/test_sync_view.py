"""Sync reset mode, masked PPO buffer and spotlight layout (headless, bundled Airstriker ROM)."""
from functools import partial

import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents import play, train
from src.agents.masked_buffer import FrozenMaskCallback, MaskedRolloutBuffer
from src.env.sync import HoldOnDone, SyncResetVecEnv
from src.env.vec import make_vec_env
from src.manual.viewer import VIEWS, GridViewer, pick_best
from tests.conftest import FREE_GAME


def test_pick_best():
    assert pick_best([1, 5, 3]) == 1
    assert pick_best([1, 5, 3], active=[True, False, True]) == 2
    assert pick_best([4, 4, 1], current=1) == 1          # ties keep the current focus
    assert pick_best([4, 6, 1], current=0) == 1
    assert pick_best([1, 2], active=[False, False]) == 1  # all finished: still pick one


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("n", [1, 2, 5, 16])
def test_viewer_layouts(view, n):
    v = GridViewer(n, (224, 320, 3), view=view)
    frames = [np.full((224, 320, 3), i * 10, np.uint8) for i in range(n)]
    v.show(frames, [f"#{i}" for i in range(n)], focus=n - 1, dim=[i % 2 == 0 for i in range(n)])
    rects = v._rects()
    shown = [r for r in rects if r]
    W, H = v.screen.get_size()
    assert all(x + w <= W and y + h <= H for x, y, w, h in shown)
    assert len(shown) == (1 if view == "solo" else n)
    if view != "grid" and n > 1:
        assert rects[n - 1] == v.cells[0]  # the focused instance gets the big tile
    v.close()


class Stub(gym.Env):
    """Tiny env whose episodes last `length` steps; obs = step count."""
    observation_space = gym.spaces.Box(0, 255, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, length):
        self.length, self.t = length, 0

    def reset(self, **kw):
        self.t = 0
        return np.array([0], np.float32), {}

    def step(self, a):
        self.t += 1
        return np.array([self.t], np.float32), 1.0, self.t >= self.length, False, {}


def stub_venv(*lengths):
    return SyncResetVecEnv(DummyVecEnv([partial(lambda n: HoldOnDone(Stub(n)), n) for n in lengths]))


def test_sync_holds_until_all_done():
    venv = stub_venv(2, 4)
    venv.reset()
    log = []
    for _ in range(8):
        obs, rew, dones, infos = venv.step(np.zeros(2, dtype=int))
        log.append((obs[:, 0].tolist(), rew.tolist(), dones.tolist(),
                    [i["held"] for i in infos], [i.get("frozen", False) for i in infos]))
    # step 2: env0 ends and holds; steps 3-4 it is frozen (reward 0); step 4: env1 ends -> both restart
    assert log[1][2] == [True, False] and log[1][3] == [True, False]
    assert log[2][1] == [0.0, 1.0] and log[2][4] == [True, False]
    assert log[3][2] == [False, True] and log[3][3] == [False, False]
    assert log[3][0] == [0, 0]            # both got fresh reset observations
    assert log[4][0] == [1, 1]            # and play again in step
    venv.close()


def test_sync_real_env(free_cfg):
    env = make_vec_env({**free_cfg, "max_episode_steps": 5}, 2, reset_mode="sync")
    env.reset()
    for _ in range(12):
        _, _, dones, infos = env.step(np.zeros(2, dtype=int))
        assert all("held" in i for i in infos)
    env.close()


def test_ppo_drops_frozen_steps():
    venv = stub_venv(3, 10)
    model = PPO("MlpPolicy", venv, n_steps=20, batch_size=8, n_epochs=1,
                rollout_buffer_class=MaskedRolloutBuffer, verbose=0)
    model.learn(20, callback=FrozenMaskCallback())
    buf = model.rollout_buffer
    # env0 plays 3 of every 10 steps, env1 all 10 -> 26 of 40 slots are real
    assert buf.valid[:, 1].all() and buf.valid[:, 0].sum() == 6
    venv.close()


def test_masked_buffer_skips_invalid():
    import torch as th
    buf = MaskedRolloutBuffer(4, gym.spaces.Box(0, 1, (1,)), gym.spaces.Discrete(2), "cpu", n_envs=2)
    for t in range(4):
        buf.pending_valid = np.array([True, t < 2])
        buf.add(np.full((2, 1), t, np.float32), np.zeros(2), np.ones(2), np.zeros(2),
                th.zeros(2), th.zeros(2))
    buf.compute_returns_and_advantage(th.zeros(2), np.zeros(2))
    samples = list(buf.get(3))
    assert sum(len(s.actions) for s in samples) == 6  # 8 slots, 2 masked
    assert buf.valid_fraction == 0.75


def test_train_and_play_sync_spotlight(tmp_path):
    run = train.main(["--config", FREE_GAME, "--timesteps", "256", "--n-envs", "2", "--n-steps", "64",
                      "--watch", "--view", "spotlight", "--reset-mode", "sync", "--runs-dir", str(tmp_path)])
    assert (run / "final_model.zip").exists()
    play.main(["--run", str(run), "--n-envs", "3", "--speed", "0", "--max-steps", "40",
               "--view", "solo", "--reset-mode", "sync"])
