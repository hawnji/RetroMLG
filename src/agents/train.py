"""Train PPO on a game config.

    python -m src.agents.train --config nes/SuperMarioBros-Nes --n-envs 8 --watch
    python -m src.agents.train --config genesis/Airstriker-Genesis --timesteps 2000   # no ROM needed

Outputs: runs/<game>/<timestamp>/{config.json, args.json, monitor/, logs/, checkpoints/, videos/, final_model.zip}
    python -m src.agents.train --config ... --watch --view spotlight --reset-mode sync

Watch window keys: SPACE pause training, H hide screens (full speed), V cycle grid/spotlight/solo,
ESC close window (training continues).
--reset-mode sync: finished instances wait (greyed out) until all have finished, then all restart.
Their idle steps are left out of PPO updates, so training data stays clean.

Games without a reward config train on curiosity (RND novelty bonus), see src/rewards/curiosity.py:
    python -m src.agents.train --config retro:Airstriker-Genesis-v0          # any installed game, no config
    python -m src.agents.train --config nes/SuperMarioBros-Nes --curiosity mix  # config reward + novelty
--record mp4|gif|both|off: every new best episode is saved to videos/ (newest --record-keep kept).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import configure

from src.config import RUNS_DIR, game_slug, load_config
from src.manual.viewer import VIEWS
from src.agents.masked_buffer import FrozenMaskCallback, MaskedRolloutBuffer
from src.env.recorder import BestRecorder
from src.env.sync import RESET_MODES
from src.tools.video import RECORD_CHOICES, record_formats
from src.env.vec import MAX_ENVS, make_vec_env
from src.rewards.curiosity import CURIOSITY_MODES, VecRND, resolve_mode

PPO_DEFAULTS = dict(n_steps=512, batch_size=256, learning_rate=2.5e-4, n_epochs=4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=0.01, vf_coef=0.5)


class WatchCallback(BaseCallback):
    """Tiled live view of every training env, redrawn at most `fps` times a second."""

    def __init__(self, n_envs: int, fps: float, title: str, view: str = "grid"):
        super().__init__()
        self.n_envs, self.fps, self.title, self.view = n_envs, fps, title, view
        self.viewer = None
        self.ep_ret = np.zeros(n_envs)
        self.last_ret = [None] * n_envs
        self.held = np.zeros(n_envs, dtype=bool)
        self.focus = 0
        self.t0 = time.perf_counter()

    def _on_training_start(self) -> None:
        from src.manual.viewer import GridViewer, RateLimiter
        frames = self.training_env.env_method("render")
        self.viewer = GridViewer(self.n_envs, frames[0].shape, self.title, view=self.view)
        self.limiter = RateLimiter(self.fps)

    def _on_step(self) -> bool:
        from src.manual.viewer import pick_best
        self.ep_ret += self.locals["rewards"]
        for i, d in enumerate(self.locals["dones"]):
            if d:
                self.last_ret[i], self.ep_ret[i] = self.ep_ret[i], 0.0
        self.held = np.array([info.get("held", False) for info in self.locals["infos"]])
        self.focus = pick_best(self.ep_ret, ~self.held, self.focus)
        if self.viewer is None or self.viewer.closed:
            return True
        self.viewer.poll()
        while self.viewer.paused and not self.viewer.closed:
            self.viewer.show([], status="[PAUSED]")
            self.viewer.tick(15)
            self.viewer.poll()
        if self.limiter.ready():
            frames = [] if self.viewer.hidden else self.training_env.env_method("render")
            labels = [f"#{i} DONE R {self.last_ret[i]:.1f}" if self.held[i] else
                      f"#{i} R {self.ep_ret[i]:.1f}" + (f" (last {self.last_ret[i]:.1f})"
                      if self.last_ret[i] is not None else "") for i in range(self.n_envs)]
            sps = self.num_timesteps / max(1e-6, time.perf_counter() - self.t0)
            waiting = f"  waiting {self.held.sum()}/{self.n_envs}" if self.held.any() else ""
            self.viewer.show(frames, labels, status=f"steps {self.num_timesteps:,}  {sps:,.0f} steps/s{waiting}",
                             focus=self.focus, dim=list(self.held))
            if self.viewer.closed:
                self.viewer.close()
        return True

    def _on_training_end(self) -> None:
        if self.viewer and not self.viewer.closed:
            self.viewer.close()


class CuriosityCallback(BaseCallback):
    """Logs rnd/* to progress.csv every rollout and saves the RND state next to each checkpoint."""

    def __init__(self, rnd: VecRND, save_path: Path):
        super().__init__()
        self.rnd, self.save_path = rnd, save_path

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        for k, v in self.rnd.pop_stats().items():
            self.logger.record(f"rnd/{k}", v)
        self.rnd.save(self.save_path)


def rnd_state_for(model_path: str | Path) -> Path | None:
    """rnd.pt saved by a run, found from one of its model files (final_model.zip or checkpoints/*.zip)."""
    p = Path(model_path).resolve()
    for d in (p.parent, p.parent.parent):
        if (d / "rnd.pt").exists():
            return d / "rnd.pt"
    return None

class RecordBestCallback(BaseCallback):
    """Saves a video of each new best episode (see src/env/recorder.py)."""

    def __init__(self, recorder: BestRecorder):
        super().__init__()
        self.recorder = recorder

    def _on_step(self) -> bool:
        best = self.recorder.update(self.locals["dones"], self.locals["infos"], self.num_timesteps)
        if best is not None:
            self.logger.record("rollout/best_ep_rew", best)
        return True


class StopFileCallback(BaseCallback):
    """Stop cleanly (model still saved) once `path` exists. The launcher uses it as a Stop button."""

    def __init__(self, path: str):
        super().__init__()
        self.path = Path(path)

    def _on_step(self) -> bool:
        if self.n_calls % 64 or not self.path.exists():
            return True
        print("stop requested, saving model")
        return False


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, help="path or name, e.g. nes/SuperMarioBros-Nes")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8, help=f"parallel emulators, 1..{MAX_ENVS}")
    p.add_argument("--frame-skip", type=int, default=None,
                   help="frames per agent action (higher = faster emulation, coarser control)")
    p.add_argument("--watch", action="store_true", help="show all envs live in a tiled window")
    p.add_argument("--view", choices=VIEWS, default="grid",
                   help="watch layout: grid, spotlight (best instance large) or solo (best only); V cycles")
    p.add_argument("--reset-mode", choices=RESET_MODES, default="continuous",
                   help="continuous: each instance restarts when it fails; sync: all play until they fail, "
                        "then restart together")
    p.add_argument("--curiosity", choices=CURIOSITY_MODES, default=None,
                   help="RND novelty bonus: auto (default: on only if the config has no reward rules), "
                        "off, mix (config reward + novelty) or only (novelty only)")
    p.add_argument("--curiosity-coef", type=float, default=1.0, help="weight of the novelty bonus")
    p.add_argument("--record", choices=RECORD_CHOICES, default="mp4",
                   help="save each new best episode as video in <run>/videos (off to disable)")
    p.add_argument("--record-keep", type=int, default=5, help="newest best-run videos to keep (0 = all)")
    p.add_argument("--watch-fps", type=float, default=30, help="window redraws per second while watching")
    p.add_argument("--n-steps", type=int, default=None, help="PPO rollout length per env (overrides config)")
    p.add_argument("--checkpoint-every", type=int, default=100_000, help="timesteps between checkpoints")
    p.add_argument("--resume", default=None, help="model .zip to continue training from")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--stop-file", default=None, help="training stops and saves when this file appears")
    return p.parse_args(argv)


def main(argv=None) -> Path:
    a = parse_args(argv)
    cfg = load_config(a.config)
    if a.frame_skip:
        cfg["frame_skip"] = a.frame_skip
    slug = game_slug(cfg)
    run_dir = Path(a.runs_dir) / slug / datetime.now().strftime("%Y%m%d-%H%M%S")
    for sub in ("monitor", "logs", "checkpoints"):
        (run_dir / sub).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "_path"}, indent=2))
    (run_dir / "args.json").write_text(json.dumps(vars(a), indent=2))
    print(f"run dir: {run_dir}")

    formats = record_formats(a.record)
    env = make_vec_env(cfg, a.n_envs, seed=a.seed, monitor_dir=str(run_dir / "monitor"), reset_mode=a.reset_mode,
                       record=bool(formats))
    recorder = BestRecorder(env, run_dir / "videos", formats, fps=60 / cfg["frame_skip"], keep=a.record_keep)
    curiosity = resolve_mode(cfg, a.curiosity)
    rnd = None
    if curiosity != "off":
        rnd = env = VecRND(env, curiosity, a.curiosity_coef, frame_channels=1 if cfg["obs"]["grayscale"] else 3,
                           device=a.device, seed=a.seed)
        if a.resume and rnd_state_for(a.resume):
            rnd.load(rnd_state_for(a.resume))
    print(f"curiosity: {curiosity}" + ("" if curiosity == "off" else f" (coef {a.curiosity_coef})"))
    hp = {**PPO_DEFAULTS, **cfg.get("train", {})}
    if a.n_steps:
        hp["n_steps"] = a.n_steps
    hp["batch_size"] = min(hp["batch_size"], hp["n_steps"] * a.n_envs)
    if a.resume:
        model = PPO.load(a.resume, env=env, device=a.device, rollout_buffer_class=MaskedRolloutBuffer)
    else:
        model = PPO("CnnPolicy", env, seed=a.seed, device=a.device, verbose=0,
                    rollout_buffer_class=MaskedRolloutBuffer, **hp)

    fmts = ["stdout", "csv"]
    try:
        import tensorboard  # noqa: F401
        fmts.append("tensorboard")
    except ImportError:
        pass
    model.set_logger(configure(str(run_dir / "logs"), fmts))

    callbacks = [CheckpointCallback(max(1, a.checkpoint_every // a.n_envs), str(run_dir / "checkpoints"), "ppo")]
    if a.reset_mode == "sync":
        callbacks.append(FrozenMaskCallback())
    if rnd is not None:
        callbacks.append(CuriosityCallback(rnd, run_dir / "rnd.pt"))
    if formats:
        callbacks.append(RecordBestCallback(recorder))
    if a.stop_file:
        callbacks.append(StopFileCallback(a.stop_file))
    if a.watch:
        callbacks.append(WatchCallback(a.n_envs, a.watch_fps, f"RetroMLG train: {slug}", a.view))
    try:
        model.learn(a.timesteps, callback=CallbackList(callbacks), reset_num_timesteps=not a.resume)
    except KeyboardInterrupt:
        print("interrupted, saving model")
    finally:
        model.save(run_dir / "final_model")
        if rnd is not None:
            rnd.save(run_dir / "rnd.pt")
        recorder.finish()
        env.close()
    print(f"saved {run_dir / 'final_model.zip'}")
    return run_dir


if __name__ == "__main__":
    main()
