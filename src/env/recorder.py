"""Best-run recording: save the best episode so far as MP4 and/or GIF.

Two halves, so frames never cross process boundaries:
  EpisodeRecorder  gym wrapper inside each env (worker process). Keeps the current episode's screens,
                   zlib-compressed (~10-20x smaller, <1 ms per frame), and on episode end keeps them as
                   "last episode". `save_last()` encodes that episode in a background thread, so the
                   emulator keeps running while ffmpeg works.
  BestRecorder     main process. Watches episode returns; when one beats the best so far it asks that
                   env to save its last episode, then keeps only the newest `keep` videos.

Videos: <run>/videos/<prefix>_<step>_R<return>.mp4|gif, played back at real-time speed.
"""
from __future__ import annotations

import queue
import threading
import zlib
from pathlib import Path

import gymnasium as gym
import numpy as np

from src.tools.video import write_video

MAX_FRAMES = 30_000  # per episode (~33 min at 15 fps); longer episodes keep their last MAX_FRAMES frames


class EpisodeRecorder(gym.Wrapper):
    def __init__(self, env: gym.Env, max_frames: int = MAX_FRAMES):
        super().__init__(env)
        self.max_frames = max_frames
        self._frames: list[bytes] = []
        self._shape = None
        self._ret = 0.0
        self._last = None        # (frames, shape, return) of the last finished episode
        self._thread = None
        self._jobs: queue.Queue | None = None  # one writer thread per env, started on first save

    def _grab(self) -> None:
        f = np.ascontiguousarray(self.env.render(), dtype=np.uint8)
        self._shape = f.shape
        self._frames.append(zlib.compress(f.tobytes(), 1))
        if len(self._frames) > self.max_frames:
            del self._frames[0]

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._frames, self._ret = [], 0.0
        self._grab()
        return obs, info

    def step(self, action):
        obs, rew, term, trunc, info = self.env.step(action)
        self._ret += float(rew)
        self._grab()
        if term or trunc:
            self._last = (self._frames, self._shape, self._ret)
            self._frames = []
        return obs, rew, term, trunc, info

    def save_last(self, base: str, formats: tuple[str, ...], fps: float) -> bool:
        """Queue the last finished episode to be encoded to `base`.<fmt> by this env's writer thread
        (the emulator keeps running meanwhile). False if there is no finished episode."""
        if self._last is None or not formats:
            return False
        if self._jobs is None:
            self._jobs = queue.Queue()
            self._thread = threading.Thread(target=self._writer, daemon=True)
            self._thread.start()
        frames, shape, _ = self._last
        self._jobs.put((base, tuple(formats), fps, frames, shape))
        return True

    def _writer(self):
        while True:
            job = self._jobs.get()
            try:
                if job is None:
                    return
                self._write(*job)
            finally:
                self._jobs.task_done()

    @staticmethod
    def _write(base, formats, fps, frames, shape):
        h, w = shape[:2]

        def gen():
            for b in frames:
                yield np.frombuffer(zlib.decompress(b), np.uint8).reshape(shape)

        for fmt in formats:
            try:
                p = write_video(f"{base}.{fmt}", gen, (w, h), fps)
                print(f"saved best run video {p}", flush=True)
            except Exception as e:  # a failed video must never stop training
                print(f"could not save video {base}.{fmt}: {e}", flush=True)

    def wait_saves(self) -> None:
        if self._jobs is not None:
            self._jobs.join()

    def close(self):
        if self._thread is not None:
            self._jobs.put(None)
            self._thread.join()
            self._jobs = self._thread = None
        return self.env.close()


class BestRecorder:
    """Main-process side. Call `update(dones, infos, step)` after every VecEnv step."""

    def __init__(self, venv, out_dir: str | Path, formats: tuple[str, ...], fps: float,
                 prefix: str = "best", keep: int = 5):
        self.venv, self.out, self.formats, self.fps = venv, Path(out_dir), tuple(formats), fps
        self.prefix, self.keep = prefix, keep
        self.best = -np.inf
        self.saved: list[str] = []
        self._dropped: list[str] = []

    def update(self, dones, infos, step: int) -> float | None:
        """Returns the new best return if this step set one (and a video is being saved)."""
        if not self.formats:
            return None
        done = [(infos[i]["episode"]["r"], i) for i in np.flatnonzero(dones) if "episode" in infos[i]]
        if not done:
            return None
        r, i = max(done)
        if r <= self.best:
            return None
        self.best = float(r)
        self.out.mkdir(parents=True, exist_ok=True)
        base = str(self.out / f"{self.prefix}_{step:09d}_R{r:.1f}")
        if self.venv.env_method("save_last", base, self.formats, self.fps, indices=[int(i)])[0]:
            print(f"new best return {r:.1f} (env {i}), saving video", flush=True)
            self.saved.append(base)
            self._prune()
        return self.best

    def _prune(self, final: bool = False) -> None:
        """Delete this session's videos except the newest `keep`. A dropped video may still be queued or
        being written, so it stays on the list until finish() has waited for every write."""
        if self.keep:
            self._dropped += self.saved[:-self.keep]
            self.saved = self.saved[-self.keep:]
        for base in self._dropped:
            for fmt in self.formats:
                try:
                    Path(f"{base}.{fmt}").unlink(missing_ok=True)
                except OSError:
                    pass  # being written right now (Windows locks it): finish() deletes it
        if final:
            self._dropped = []

    def finish(self) -> None:
        """Wait for videos still being written, then delete the dropped ones. Call before closing the env."""
        if self.formats:
            wait_for_videos(self.venv)
            self._prune(final=True)


def wait_for_videos(venv) -> None:
    """Block until every env has finished writing its videos (call before closing the VecEnv)."""
    try:
        venv.env_method("wait_saves")
    except Exception:  # env not wrapped with EpisodeRecorder, or already closed
        pass
