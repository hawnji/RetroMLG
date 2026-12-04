"""Watch a trained agent play, in 1..16 tiled instances.

    python -m src.agents.play --run runs/SuperMarioBros-Nes/20261204-120000 --n-envs 4
    python -m src.agents.play --model path/to/model.zip --config nes/SuperMarioBros-Nes --speed 4

Keys: SPACE pause, +/- change speed, 0 uncapped, ESC quit.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pygame
from stable_baselines3 import PPO

from src.config import load_config
from src.env.vec import MAX_ENVS, make_vec_env
from src.manual.viewer import GridViewer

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
    p.add_argument("--stochastic", action="store_true", help="sample actions instead of argmax")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (for tests)")
    a = p.parse_args(argv)

    run = Path(a.run) if a.run else None
    cfg = load_config(a.config or (run / "config.json"))
    model = PPO.load(a.model or find_model(run), device="cpu")
    env = make_vec_env(cfg, a.n_envs)
    obs = env.reset()
    viewer = GridViewer(a.n_envs, env.env_method("render")[0].shape, "RetroMLG play")
    speed, finished, ret, steps = a.speed, [], np.zeros(a.n_envs), 0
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
            obs, rew, dones, _ = env.step(act)
            ret += rew
            steps += 1
            for i in np.flatnonzero(dones):
                finished.append(float(ret[i]))
                print(f"env {i} episode return {ret[i]:.1f}")
                ret[i] = 0
            viewer.show(env.env_method("render"), [f"#{i} R {r:.1f}" for i, r in enumerate(ret)],
                        status=f"speed {'max' if not speed else f'{speed}x'}  episodes {len(finished)}")
            viewer.tick(speed * 60 / cfg["frame_skip"])
            if (a.episodes and len(finished) >= a.episodes) or (a.max_steps and steps >= a.max_steps):
                break
    finally:
        viewer.close()
        env.close()
    return finished


if __name__ == "__main__":
    main()
