"""Watch a trained agent play, in 1..16 tiled instances.

    python -m src.agents.play --run runs/SuperMarioBros-Nes/20261204-120000 --n-envs 4
    python -m src.agents.play --model path/to/model.zip --config nes/SuperMarioBros-Nes --speed 4

    python -m src.agents.play --run ... --n-envs 9 --view spotlight --reset-mode sync

    python -m src.agents.play --run ... --state Level2-1    # watch it try a different start

Each new best episode is saved as video to <run>/videos/watch_* (--record off to disable).

Keys: SPACE pause, +/- change speed, 0 uncapped, V cycle grid/spotlight/solo, ESC quit.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame
from stable_baselines3 import PPO

from src.config import load_config
from src.env.recorder import BestRecorder
from src.env.sync import RESET_MODES
from src.tools.video import RECORD_CHOICES, record_formats
from src.env.vec import MAX_ENVS, make_vec_env
from src.manual.viewer import VIEWS, GridViewer, pick_best

SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16]


def find_model(run: Path) -> Path:
    if (run / "final_model.zip").exists():
        return run / "final_model.zip"
    ckpts = sorted((run / "checkpoints").glob("*.zip"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise FileNotFoundError(f"no model in {run}")
    return ckpts[-1]


def main(argv=None) -> list[float]:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run dir (uses its config.json and final/latest model)")
    p.add_argument("--model", help="model .zip (overrides --run's model)")
    p.add_argument("--config", help="config (defaults to the run's config.json)")
    p.add_argument("--n-envs", type=int, default=1, help=f"1..{MAX_ENVS}")
    p.add_argument("--episodes", type=int, default=0, help="stop after N finished episodes (0 = forever)")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = uncapped")
    p.add_argument("--view", choices=VIEWS, default="grid",
                   help="grid, spotlight (best running instance large) or solo (best only); V cycles")
    p.add_argument("--reset-mode", choices=RESET_MODES, default="continuous",
                   help="continuous: each instance restarts when it fails; sync: all play until they fail, "
                        "then restart together")
    p.add_argument("--state", default=None,
                   help="start every episode from this save state (overrides the config's 'state'); "
                        "comma-separate several to pick one at random per episode")
    p.add_argument("--record", choices=RECORD_CHOICES, default="mp4",
                   help="save each new best episode as video in the run's videos folder (off to disable)")
    p.add_argument("--record-keep", type=int, default=5, help="newest best-run videos to keep (0 = all)")
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (for tests)")
    a = p.parse_args(argv)

    run = Path(a.run) if a.run else None
    cfg = load_config(a.config or (run / "config.json"))
    if a.state:
        cfg["state"] = a.state
    model_path = Path(a.model) if a.model else find_model(run)
    model = PPO.load(model_path, device="cpu")
    formats = record_formats(a.record)
    env = make_vec_env(cfg, a.n_envs, reset_mode=a.reset_mode, record=bool(formats))
    # Videos go in the run folder (the model's own folder when only --model is given).
    vid_dir = (run or (model_path.parent.parent if model_path.parent.name == "checkpoints"
                       else model_path.parent)) / "videos"
    prefix = "watch_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    recorder = BestRecorder(env, vid_dir, formats, fps=60 / cfg["frame_skip"], prefix=prefix, keep=a.record_keep)
    obs = env.reset()
    viewer = GridViewer(a.n_envs, env.env_method("render")[0].shape, "RetroMLG play", view=a.view)
    speed, finished, ret, steps = a.speed, [], np.zeros(a.n_envs), 0
    last = [0.0] * a.n_envs
    held, focus, rounds = np.zeros(a.n_envs, dtype=bool), 0, 0
    try:
        while not viewer.closed:
            for ev in viewer.poll():
                if ev.type == pygame.KEYDOWN:
                    if ev.unicode in ("+", "="):
                        speed = next((s for s in SPEEDS if s > speed), speed) if speed else speed
                    elif ev.unicode == "-":
                        speed = next((s for s in reversed(SPEEDS) if s < speed), SPEEDS[0]) if speed else SPEEDS[-1]
                    elif ev.unicode == "0":
                        speed = 0
            if viewer.paused:
                viewer.tick(15)
                continue
            act, _ = model.predict(obs, deterministic=not a.stochastic)
            obs, rew, dones, infos = env.step(act)
            ret += rew
            steps += 1
            for i in np.flatnonzero(dones):
                finished.append(float(ret[i]))
                print(f"env {i} episode return {ret[i]:.1f}")
                last[i], ret[i] = float(ret[i]), 0
            recorder.update(dones, infos, steps)
            held = np.array([info.get("held", False) for info in infos])
            if a.reset_mode == "sync" and dones.any() and not held.any():
                rounds += 1
                print(f"round {rounds} done, best {max(last):.1f}; restarting all")
            focus = pick_best(ret, ~held, focus)
            labels = [f"#{i} DONE R {last[i]:.1f}" if held[i] else f"#{i} R {r:.1f}" for i, r in enumerate(ret)]
            status = f"speed {'max' if not speed else f'{speed}x'}  episodes {len(finished)}"
            if a.reset_mode == "sync":
                status += f"  round {rounds + 1}  waiting {held.sum()}/{a.n_envs}"
            viewer.show(env.env_method("render"), labels, status=status, focus=focus, dim=list(held))
            viewer.tick(speed * 60 / cfg["frame_skip"])
            if (a.episodes and len(finished) >= a.episodes) or (a.max_steps and steps >= a.max_steps):
                break
    finally:
        viewer.close()
        recorder.finish()
        env.close()
    return finished


if __name__ == "__main__":
    main()
