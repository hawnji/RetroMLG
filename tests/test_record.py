"""Best-run recording: encoder, recorder wrapper, and train/play end to end (headless, bundled Airstriker ROM)."""
import json

import gymnasium as gym
import imageio_ffmpeg
import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents import play, train
from src.config import CONFIG_DIR
from src.env.recorder import BestRecorder, EpisodeRecorder
from src.tools import video
from tests.conftest import FREE_GAME


def test_video_self_test(tmp_path):
    mp4, gif = video.main([str(tmp_path)])
    meta = imageio_ffmpeg.read_frames(str(mp4))
    info = next(meta)
    assert info["size"] == (480, 448) and info["fps"] == 15  # 2x upscale, real-time fps
    assert sum(1 for _ in meta) == 60
    assert gif.read_bytes()[:6] == b"GIF89a"
    assert not list(tmp_path.glob("*.part"))


class Stub(gym.Env):
    """Episode i lasts `length` steps and pays reward `pay[i]` per step; the screen shows the step count."""
    observation_space = gym.spaces.Box(0, 255, (1,), np.float32)
    action_space = gym.spaces.Discrete(2)

    def __init__(self, length, pay):
        self.length, self.pay, self.ep, self.t = length, pay, -1, 0

    def reset(self, **kw):
        self.ep, self.t = self.ep + 1, 0
        return np.zeros(1, np.float32), {}

    def step(self, a):
        self.t += 1
        return np.zeros(1, np.float32), self.pay[self.ep % len(self.pay)], self.t >= self.length, False, {}

    def render(self):
        return np.full((16, 24, 3), self.t * 10 % 256, np.uint8)


def test_best_recorder_saves_only_new_bests(tmp_path):
    venv = DummyVecEnv([lambda: Monitor(EpisodeRecorder(Stub(5, [1, 3, 2, 4, 0, 5, 6])))])
    rec = BestRecorder(venv, tmp_path, ("mp4",), fps=15, keep=2)
    venv.reset()
    for step in range(35):
        _, _, dones, infos = venv.step([0])
        rec.update(dones, infos, step)
    rec.finish()
    venv.close()
    # returns 5,15,10,20,0,25,30 -> new bests 5,15,20,25,30; only the newest 2 kept
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["best_000000029_R25.0.mp4", "best_000000034_R30.0.mp4"], names
    frames = list(imageio_ffmpeg.read_frames(str(tmp_path / names[-1])))[1:]
    assert len(frames) == 6  # reset frame + 5 steps


def test_recording_off_adds_nothing(tmp_path):
    venv = DummyVecEnv([lambda: Monitor(Stub(3, [1]))])
    rec = BestRecorder(venv, tmp_path / "videos", (), fps=15)
    venv.reset()
    for step in range(10):
        _, _, dones, infos = venv.step([0])
        assert rec.update(dones, infos, step) is None
    rec.finish()
    assert not (tmp_path / "videos").exists()


def _short_cfg(tmp_path):
    cfg = json.loads((CONFIG_DIR / f"{FREE_GAME}.json").read_text())
    cfg["max_episode_steps"] = 40  # episodes end quickly so bests happen in a short test
    p = tmp_path / "short.json"
    p.write_text(json.dumps(cfg))
    return str(p)


def test_train_and_watch_record_best(tmp_path):
    run = train.main(["--config", _short_cfg(tmp_path), "--timesteps", "256", "--n-envs", "2", "--n-steps", "64",
                      "--record", "both", "--runs-dir", str(tmp_path / "runs")])
    vids = list((run / "videos").iterdir())
    assert any(p.suffix == ".mp4" for p in vids) and any(p.suffix == ".gif" for p in vids), vids
    assert not [p for p in vids if p.suffix == ".part"]
    first = next(imageio_ffmpeg.read_frames(str(next(p for p in vids if p.suffix == ".mp4"))))
    assert first["fps"] == 15 and first["size"] == (640, 448)  # Genesis 320x224, 2x

    play.main(["--run", str(run), "--n-envs", "2", "--speed", "0", "--max-steps", "100", "--reset-mode", "sync"])
    assert list((run / "videos").glob("watch_*.mp4"))

    run2 = train.main(["--config", _short_cfg(tmp_path), "--timesteps", "128", "--n-envs", "1", "--n-steps", "64",
                       "--record", "off", "--runs-dir", str(tmp_path / "runs")])
    assert not (run2 / "videos").exists()
