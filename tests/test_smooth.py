"""Lag fixes: steady frame pacing, every frame for big watch tiles, live window while PPO learns."""
import time

import numpy as np

from src.env.base_env import RetroMLGEnv
from src.env.vec import make_vec_env
from src.manual.viewer import FramePacer, GridViewer


def test_pacer_keeps_exact_rate():
    p = FramePacer()
    t0 = time.perf_counter()
    for _ in range(30):
        p.wait(120)
    took = time.perf_counter() - t0
    assert 0.24 <= took < 0.30  # 30 frames at 120 fps = 0.25 s, no drift from rounding to ms
    t0 = time.perf_counter()
    for _ in range(5):
        p.wait(0)  # uncapped: no waiting
    assert time.perf_counter() - t0 < 0.01


def test_take_frames(free_cfg):
    env = RetroMLGEnv(free_cfg)
    env.reset()
    env.step(0)
    assert len(env.take_frames()) == 1  # not smooth: just the screen
    env.set_smooth(True)
    env.step(0)
    frames = env.take_frames()
    assert len(frames) == env.frame_skip
    assert np.array_equal(frames[-1], env.render())
    assert len(env.take_frames()) == 1  # consumed: a held instance doesn't replay old frames
    env.close()


def test_take_frames_through_wrappers(free_cfg):
    venv = make_vec_env(free_cfg, 2, record=True)
    venv.reset()
    venv.env_method("set_smooth", True, indices=[1])
    venv.step(np.zeros(2, dtype=int))
    subs = venv.env_method("take_frames")
    assert [len(s) for s in subs] == [1, free_cfg["frame_skip"]]
    venv.close()


def test_smooth_set_and_banner():
    v = GridViewer(9, (224, 320, 3), view="grid")
    assert v.smooth_set() == set()  # 9 small tiles: not worth copying every frame
    v.set_view("spotlight")
    v.focus = 3
    assert v.smooth_set() == {3}
    frames = [np.zeros((224, 320, 3), np.uint8)] * 9
    v.show(frames, [""] * 9, dim=[True] * 9, banner="Learning...", progress=0.5)
    v.close()
    v = GridViewer(4, (224, 320, 3), view="grid")
    assert v.smooth_set() == {0, 1, 2, 3}
    v.close()
