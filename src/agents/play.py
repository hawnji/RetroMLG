"""Watch a trained agent play, in 1..16 tiled instances.

    python -m src.agents.play --run runs/SuperMarioBros-Nes/20261204-120000 --n-envs 4
    python -m src.agents.play --model path/to/model.zip --config nes/SuperMarioBros-Nes --speed 4

    python -m src.agents.play --run ... --n-envs 9 --view spotlight --reset-mode sync
    python -m src.agents.play --run ... --checkpoint 300000      # watch an earlier checkpoint
    python -m src.agents.play --run ... --list                   # list the run's saved models

    python -m src.agents.play --run ... --state Level2-1    # watch it try a different start

At speeds below the frame skip the big screens show every frame (60 a second), not just one per
agent action (--smooth off turns that off).

Each new best episode is saved as video to <run>/videos/watch_* (--record off to disable).

Moves are picked the way training picks them (--moves sample, by the AI's odds); --moves best always
takes its favourite move instead. A barely trained AI has no clear favourite, so "best" tends to repeat
one move forever (Mario holding right into the first enemy). The status line shows how sure the AI is.

Keys: SPACE pause, +/- change speed, 0 uncapped, V cycle grid/spotlight/solo,
      I show/hide the controller (buttons the AI holds, big screen only),
      F11 or Alt+Enter fullscreen, ESC leave fullscreen / quit.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pygame
import torch
from stable_baselines3 import PPO

from src.config import load_config
from src.env.recorder import BestRecorder
from src.env.sync import RESET_MODES
from src.runs import list_models, model_config, model_steps, pick_model, run_of
from src.tools.video import RECORD_CHOICES, record_formats
from src.env.vec import MAX_ENVS, make_vec_env

DRAW_FPS = 60  # the screen never needs more than this; faster speeds skip drawing, not stepping
from src.manual.controller import action_pads  # noqa: E402
from src.manual.viewer import VIEWS, GridViewer, RateLimiter, pick_best

SPEEDS = [0.25, 0.5, 1, 2, 4, 8, 16]
MOVES = ("sample", "best")
UNSURE = 0.5  # average chance of its chosen move below this = the AI is still mostly guessing


def choose(model, obs, best: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """The AI's moves, plus the odds it gives its favourite move per instance (how sure it is).
    Confidence is None for action spaces without simple odds."""
    with torch.no_grad():
        dist = model.policy.get_distribution(model.policy.obs_to_tensor(obs)[0])
        act = dist.get_actions(deterministic=best)
        probs = getattr(dist.distribution, "probs", None)  # Categorical (button combos) only
        conf = None if probs is None or probs.dim() != 2 else probs.max(-1).values.cpu().numpy()
    return act.cpu().numpy(), conf


def unsure_notice(conf: float, best: bool) -> str:
    """Short warning drawn on the main screen while the AI is mostly guessing ("" when it isn't)."""
    if conf >= UNSURE:
        return ""
    tip = "try Pick moves: Like training" if best else "train it longer"
    return f"AI still learning (sure {conf:.0%}): {tip}"


def confidence_note(conf: float, best: bool) -> str:
    """Status line text: how sure the AI is, with a hint when it is still guessing."""
    note = f"sure {conf:.0%}"
    if conf < UNSURE:
        note += "  still learning: train longer"
        if best:
            note += ", or set Pick moves to 'like training'"
    return note


def find_model(run: Path, which: str | None = None) -> Path:
    return pick_model(run, which)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run dir (uses its config.json and final/latest model)")
    p.add_argument("--model", help="model .zip (overrides --run's model)")
    p.add_argument("--checkpoint", default=None,
                   help="with --run: 'latest' (default, most trained), 'final' or a step count")
    p.add_argument("--list", action="store_true", help="list the run's saved models and exit")
    p.add_argument("--config", help="config (defaults to the run's config.json)")
    p.add_argument("--n-envs", type=int, default=1, help=f"1..{MAX_ENVS}")
    p.add_argument("--episodes", type=int, default=0, help="stop after N finished episodes (0 = forever)")
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time, 0 = uncapped")
    p.add_argument("--view", choices=VIEWS, default="grid",
                   help="grid, spotlight (best running instance large) or solo (best only); V cycles")
    p.add_argument("--fullscreen", action="store_true", help="start the live view fullscreen (F11 or Alt+Enter toggles, ESC leaves)")
    p.add_argument("--controller", action="store_true",
                   help="show the controller under the main screen with the buttons being pressed (I toggles)")
    p.add_argument("--reset-mode", choices=RESET_MODES, default="continuous",
                   help="continuous: each instance restarts when it fails; sync: all play until they fail, "
                        "then restart together")
    p.add_argument("--state", default=None,
                   help="start every episode from this save state (overrides the config's 'state'); "
                        "comma-separate several to pick one at random per episode")
    p.add_argument("--record", choices=RECORD_CHOICES, default="mp4",
                   help="save each new best episode as video in the run's videos folder (off to disable)")
    p.add_argument("--record-keep", type=int, default=5, help="newest best-run videos to keep (0 = all)")
    p.add_argument("--smooth", choices=("on", "off"), default="on",
                   help="show every frame of the instances drawn large (on), or only one frame per "
                        "agent action (off: lighter, choppier)")
    p.add_argument("--moves", choices=MOVES, default="sample",
                   help="sample: pick moves by the AI's odds, like training does (default); "
                        "best: always its favourite move (only good once it is well trained)")
    p.add_argument("--max-steps", type=int, default=0, help="stop after N steps (for tests)")
    return p


def main(argv=None) -> list[float]:
    a = build_parser().parse_args(argv)

    run = Path(a.run) if a.run else None
    if a.list:
        for m in list_models(run):
            print(f"{m.label:32} {m.path}")
        return []
    model_path = Path(a.model) if a.model else find_model(run, a.checkpoint)
    cfg_run = run or run_of(model_path)
    if not a.config and not cfg_run:
        raise SystemExit("--config is required when --model is not inside a run dir")
    cfg = load_config(a.config) if a.config else model_config(model_path, cfg_run)
    print(f"model: {model_path} ({model_steps(model_path) or 0:,} steps)")
    if a.state:
        cfg["state"] = a.state
    model = PPO.load(model_path, device="cpu")
    print(f"picking moves: {'always its favourite' if a.moves == 'best' else 'by its odds, like training'}")
    formats = record_formats(a.record)
    env = make_vec_env(cfg, a.n_envs, reset_mode=a.reset_mode, record=bool(formats))
    # Videos go in the run folder (the model's own folder when only --model is given).
    vid_dir = (cfg_run or model_path.parent) / "videos"
    prefix = "watch_" + datetime.now().strftime("%Y%m%d-%H%M%S")
    recorder = BestRecorder(env, vid_dir, formats, fps=60 / cfg["frame_skip"], prefix=prefix, keep=a.record_keep)
    obs = env.reset()
    title = f"RetroMLG play ({model_steps(model_path) or 0:,} steps)"
    viewer = GridViewer(a.n_envs, env.env_method("render")[0].shape, title, view=a.view, fullscreen=a.fullscreen,
                        controller=a.controller)
    buttons, table = env.env_method("button_table", indices=[0])[0]
    combos = None if table is None else np.array(table, dtype=np.int8)
    viewer.set_controller(cfg["console"], buttons)
    pads = [None] * a.n_envs
    speed, finished, ret, steps = a.speed, [], np.zeros(a.n_envs), 0
    last = [0.0] * a.n_envs
    held, focus, rounds = np.zeros(a.n_envs, dtype=bool), 0, 0
    best, conf_avg = a.moves == "best", None
    fs = cfg["frame_skip"]
    smooth: set[int] = set()
    limiter = RateLimiter(DRAW_FPS)
    labels = [""] * a.n_envs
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
                # Keep redrawing so the window stays responsive and repaints when moved.
                viewer.show(env.env_method("render"), labels, status="[PAUSED]", focus=focus, dim=list(held))
                viewer.tick(15)
                continue
            # Only the big tiles keep every frame of a step: at normal speed that's 60 pictures a second
            # instead of 60 / frame_skip, without copying all frames of 16 small tiles between processes.
            want = viewer.smooth_set() if a.smooth == "on" and 0 < speed * 60 / fs < DRAW_FPS else set()
            if want != smooth:
                for i in range(a.n_envs):
                    if (i in want) != (i in smooth):
                        env.env_method("set_smooth", i in want, indices=[i])
                smooth = want
            act, conf = choose(model, obs, best)
            if conf is not None:
                c = float(conf.mean())
                conf_avg = c if conf_avg is None else 0.98 * conf_avg + 0.02 * c
            obs, rew, dones, infos = env.step(act)
            pads = action_pads(act, combos, a.n_envs)  # held for every frame of the step, as the emulator does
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
            if conf_avg is not None:
                status += "  " + confidence_note(conf_avg, best)
                viewer.notice = unsure_notice(conf_avg, best)
            if a.reset_mode == "sync":
                status += f"  round {rounds + 1}  waiting {held.sum()}/{a.n_envs}"
            step_fps = speed * 60 / fs
            if smooth:
                # Spread this step's frames over its time slot, as many as the speed allows at 60 fps.
                subs = env.env_method("take_frames")
                k = max(len(f) for f in subs)
                draws = max(1, min(k, round(k * DRAW_FPS / (speed * 60))))
                for j in range(draws):
                    frames = [f[min(len(f) - 1, (j + 1) * len(f) // draws - 1)] for f in subs]
                    # Wait first, then show, so the time spent stepping doesn't make frames uneven.
                    viewer.tick(step_fps * draws)
                    viewer.show(frames, labels, status=status, focus=focus, dim=list(held), pads=pads)
            else:
                # One picture per step, and never more than 60 a second (fast speeds skip drawing).
                viewer.tick(step_fps)
                if limiter.ready():
                    viewer.show(env.env_method("render"), labels, status=status, focus=focus, dim=list(held),
                                pads=pads)
            if (a.episodes and len(finished) >= a.episodes) or (a.max_steps and steps >= a.max_steps):
                break
    finally:
        viewer.close()
        recorder.finish()
        env.close()
    return finished


if __name__ == "__main__":
    main()
