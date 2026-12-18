"""Train PPO on a game config.

    python -m src.agents.train --config nes/SuperMarioBros-Nes --n-envs 8 --watch
    python -m src.agents.train --config genesis/Airstriker-Genesis --timesteps 2000   # no ROM needed

Outputs: runs/<game>/<timestamp>/{config.json, args.json, monitor/, logs/, checkpoints/, videos/, final_model.zip}
    python -m src.agents.train --config ... --watch --view spotlight --reset-mode sync
    python -m src.agents.train --config ... --state save-03          # start at your F5 save state
    python -m src.agents.train --config ... --state save-01,save-02  # random one per episode

Watch window keys: SPACE pause training, H hide screens (full speed), V cycle grid/spotlight/solo,
I show/hide the controller (buttons the AI holds on the big screen),
F11 or Alt+Enter fullscreen, ESC leave fullscreen / close window (training continues).

Resume (--timesteps = how many MORE steps to train):
    python -m src.agents.train --resume runs/SuperMarioBros-Nes/20261204-120000 --timesteps 500000
    python -m src.agents.train --resume runs/.../checkpoints/ppo_300000_steps.zip
Resuming a run's latest model keeps writing into that run (graphs and checkpoints continue).
Resuming an older checkpoint starts a new run branched from it, so the original stays intact.
--reset-mode sync: finished instances wait (greyed out) until all have finished, then all restart.
Their idle steps are left out of PPO updates, so training data stays clean.

Games without a reward config train on curiosity (RND novelty bonus), see src/rewards/curiosity.py:
    python -m src.agents.train --config retro:Airstriker-Genesis-v0          # any installed game, no config
    python -m src.agents.train --config nes/SuperMarioBros-Nes --curiosity mix  # config reward + novelty
--record mp4|gif|both|off: every new best episode is saved to videos/ (newest --record-keep kept).
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import shutil
import tempfile
import zipfile
from io import BytesIO
from itertools import count
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.logger import CSVOutputFormat, Logger, make_output_format

from src.hardware import Monitor
from src.config import RUNS_DIR, game_slug, load_config
from src.runs import latest_model, model_config, model_steps, pick_model, run_of
from src.manual.viewer import VIEWS
from src.agents.pipeline import learn
from src.agents.masked_buffer import FrozenMaskCallback, MaskedRolloutBuffer
from src.env.states import as_list
from src.env.recorder import BestRecorder
from src.env.sync import RESET_MODES
from src.tools.video import RECORD_CHOICES, record_formats
from src.env.vec import MAX_ENVS, make_vec_env
from src.rewards.curiosity import CURIOSITY_MODES, VecRND, resolve_mode

PPO_DEFAULTS = dict(n_steps=512, batch_size=256, learning_rate=2.5e-4, n_epochs=4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=0.01, vf_coef=0.5)


class GhostCallback(BaseCallback):
    def __init__(self, history):
        super().__init__()
        self.history = history

    def _on_step(self):
        self.history.step(*(self.locals[k] for k in ("actions", "infos", "rewards", "dones")))
        return True

    def _on_rollout_end(self):
        self.history.flush()


class WatchCallback(BaseCallback):
    """Tiled live view of every training env, redrawn at most `fps` times a second."""
    history = None
    ghosts = False

    def __init__(self, n_envs: int, fps: float, title: str, view: str = "grid", fullscreen: bool = False,
                 controller: bool = False, console: str = ""):
        super().__init__()
        self.controller, self.console = controller, console
        self.combos, self.pads = None, None
        self.n_envs, self.fps, self.title, self.view = n_envs, fps, title, view
        self.fullscreen = fullscreen
        self.viewer = None
        self.monitor = None
        self.mode = "standard"
        self.learning = None
        self.queue = deque()
        self.last_frame = None
        self.max_gap = self.gap_time = 0.0
        self.draws = 0
        self.control = None
        self.ep_ret = np.zeros(n_envs)
        self.last_ret = [None] * n_envs
        self.held = np.zeros(n_envs, dtype=bool)
        self.focus = 0
        self.t0 = time.perf_counter()
        self.frames, self.labels = [], None
        self.updates, self.update_total, self.update_t = 0, 1, 0.0

    def _on_training_start(self) -> None:
        from src.manual.viewer import GridViewer, RateLimiter
        frames = self.training_env.env_method("render")
        self.viewer = GridViewer(self.n_envs, frames[0].shape, self.title, view=self.view,
                                 fullscreen=self.fullscreen, controller=self.controller)
        buttons, table = self.training_env.env_method("button_table", indices=[0])[0]
        self.combos = None if table is None else np.array(table, dtype=np.int8)
        self.viewer.set_controller(self.console, buttons)
        self.limiter = RateLimiter(self.fps)
        self.t0, self.start_steps = time.perf_counter(), self.model.num_timesteps
        self.monitor = Monitor()
        self.display_clock = RateLimiter(self.fps)
        if self.mode == "standard":
            self._hook_optimizer()
        else:
            # Sample faster than playback. Cap memory especially for large multi-player grids.
            capacity = max(2, min(int(self.fps * 2), (64 << 20) // max(1, sum(f.nbytes for f in frames))))
            self.queue = deque(maxlen=capacity)
            self.limiter = RateLimiter(self.fps * 1.65)

    def _hook_optimizer(self) -> None:
        """PPO stops the games every rollout to learn from them, which takes seconds. Without this the
        window froze for that long (and Windows greyed it out as 'Not Responding'). Every optimizer
        step now keeps the window alive and shows how far the learning step is."""
        opt = getattr(getattr(self.model, "policy", None), "optimizer", None)
        if opt is None or getattr(opt, "_retromlg_hooked", False):
            return
        orig = opt.step

        def step(*args, **kwargs):
            out = orig(*args, **kwargs)
            self.updates += 1
            self._learning_tick()
            return out

        opt.step = step
        opt._retromlg_hooked = True

    def _on_rollout_end(self) -> None:
        if self.mode != "standard":
            return
        m = self.model
        n = getattr(m, "n_steps", 0) * self.n_envs
        batch = getattr(m, "batch_size", 0) or n
        self.update_total = max(1, getattr(m, "n_epochs", 1) * -(-n // max(1, batch)))
        self.updates, self.update_t = 0, 0.0
        self._learning_tick(force=True)

    def _learning_tick(self, force: bool = False) -> None:
        v = self.viewer
        if v is None or v.closed:
            return
        now = time.perf_counter()
        if not force and now - self.update_t < 1 / 20:
            return
        self.update_t = now
        v.poll()
        if v.closed:
            v.close()
            return
        frac = min(1.0, self.updates / self.update_total)
        v.show([] if v.hidden else self.frames, self.labels, focus=self.focus,
               dim=[True] * self.n_envs, status=f"steps {self.num_timesteps:,}  learning {frac:.0%}",
               banner="Learning from what it just played...", progress=frac)

    def _display(self, frames, labels, focus, held, pads, status):
        self.viewer.show(frames, labels, status=status, focus=focus, dim=held, pads=pads)
        if frames:
            now = time.perf_counter()
            if self.last_frame is not None:
                gap = now - self.last_frame
                self.max_gap = max(self.max_gap, gap)
                self.gap_time += max(0, gap - 0.1)
            self.last_frame = now
            self.draws += 1

    def play_back(self):
        v = self.viewer
        if v.closed:
            return
        v.poll()
        if v.closed:
            v.close()
            return
        if v.hidden:
            self.queue.clear()
        if not v.paused and self.queue and self.display_clock.ready():
            *frame, status = self.queue.popleft()
            phase = ("   Update ready" if self.learning.done() else "   Learning") if self.learning else ""
            self._display(*frame, phase.strip() + "  " + status)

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
        for event in self.viewer.poll() or ():
            import pygame
            if event.type == pygame.KEYDOWN and event.key == pygame.K_g:
                self.ghosts = not self.ghosts
                if self.ghosts and self.n_envs > 1:
                    self.viewer.set_view("solo")
        while self.viewer.paused and not self.viewer.closed:
            if self.control and self.control.finished():
                return False
            self.viewer.show([], status="[PAUSED]")
            self.viewer.tick(15)
            self.viewer.poll()
        if self.limiter.ready():
            frames = [] if self.viewer.hidden else self.training_env.env_method("render")
            labels = [f"#{i} DONE R {self.last_ret[i]:.1f}" if self.held[i] else
                      f"#{i} R {self.ep_ret[i]:.1f}" + (f" (last {self.last_ret[i]:.1f})"
                      if self.last_ret[i] is not None else "") for i in range(self.n_envs)]
            sps = (self.num_timesteps - self.start_steps) / max(1e-6, time.perf_counter() - self.t0)
            waiting = f"  waiting {self.held.sum()}/{self.n_envs}" if self.held.any() else ""
            self.frames, self.labels = frames, labels
            if self.viewer.show_pad and "actions" in self.locals:
                from src.manual.controller import action_pads
                self.pads = action_pads(self.locals["actions"], self.combos, self.n_envs)
            sample = self.monitor.sample
            hardware = "  " + sample.compact() if sample else ""
            version = self.model._n_updates // max(1, self.model.n_epochs)
            fill = self.model.rollout_buffer.pos / self.model.n_steps
            status = f"v{version}  batch {fill:.0%}  {self.num_timesteps:,} steps  {sps:,.0f}/s{waiting}{hardware}"
            if self.ghosts and frames and self.history:
                from src.tools.ghost_view import overlay
                trail = self.history.paths[self.focus]
                board = self.history.current[self.focus]
                if trail and board and board.top:
                    frames[self.focus] = overlay(frames[self.focus], board.top, len(trail)-1,
                                                 trail[-1][2:], live=True)
                    status = f"Ghosts {len(board.top)}   " + status
                else:
                    status = ("Use Smart Scan to track coordinates" if not self.history.tracked
                              else "Waiting for a completed attempt") + "   " + status
            if self.mode == "standard" or self.viewer.hidden:
                self.queue.clear()
                self._display(frames, labels, self.focus, list(self.held), self.pads, status)
            else:
                self.queue.append(([f.copy() for f in frames], labels, self.focus, list(self.held), self.pads, status))
            if self.viewer.closed:
                self.viewer.close()
        if self.mode != "standard":
            self.play_back()
        return True

    def _on_training_end(self) -> None:
        self.close()

    def close(self):
        if self.monitor:
            self.monitor.stop.set()
        if self.viewer and not self.viewer.closed:
            self.viewer.close()
        self.viewer = None


def save_model(model, path: Path, cfg: dict, rnd: VecRND | None) -> None:
    """Publish a complete, self-contained snapshot with a single same-volume rename."""
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        model.save(staged)
        with zipfile.ZipFile(staged, "a") as archive:
            archive.writestr("config.json", json.dumps(cfg, indent=2))
            if rnd is not None:
                rnd_file = Path(tmp) / "rnd.pt"
                rnd.save(rnd_file)
                archive.write(rnd_file, "rnd.pt")
        if model_steps(staged) != model.num_timesteps:
            raise ValueError(f"Invalid saved model: {path}")
        staged.replace(path)
        if path.name == "final_model.zip":
            # Compatibility copies. New readers always use the settings inside the ZIP.
            settings = Path(tmp) / "config.json"
            settings.write_text(json.dumps(cfg, indent=2))
            settings.replace(path.parent / settings.name)
            if rnd is not None:
                rnd_file.replace(path.parent / "rnd.pt")


def restore_curiosity(rnd: VecRND, model: Path) -> None:
    with zipfile.ZipFile(model) as archive:
        if "rnd.pt" in archive.namelist():
            rnd.load(BytesIO(archive.read("rnd.pt")))
            print(f"curiosity state loaded from {model}")
            return
        legacy = "config.json" not in archive.namelist()
    # Old releases wrote only a run-wide state. It cannot be dated to an earlier checkpoint.
    sidecar = model.with_name("rnd.pt")
    if legacy and model.name == "final_model.zip" and sidecar.is_file():
        rnd.load(sidecar)
        print(f"legacy curiosity state loaded from {sidecar}")
    else:
        print("No matching curiosity snapshot. Starting curiosity fresh.")


class SnapshotCallback(BaseCallback):
    def __init__(self, every: int, folder: Path, cfg: dict, rnd: VecRND | None):
        super().__init__()
        self.every, self.folder, self.cfg, self.rnd = every, folder, cfg, rnd

    def _on_step(self) -> bool:
        if self.n_calls % self.every == 0:
            path = self.folder / f"ppo_{self.num_timesteps}_steps.zip"
            save_model(self.model, path, self.cfg, self.rnd)
        return True

    def _on_rollout_end(self) -> None:
        if self.rnd is not None:
            for k, v in self.rnd.pop_stats().items():
                self.logger.record(f"rnd/{k}", v)


def reserve_dir(parent: Path, name: str) -> Path:
    """Atomically reserve a unique run or resume directory, even for simultaneous starts."""
    for i in count():
        path = parent / (name if i == 0 else f"{name}-{i:04d}")
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            continue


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


class GoalLog(BaseCallback):
    def __init__(self, output, goal):
        from src.rewards.goals import describe
        super().__init__()
        self.output, self.name = output, describe(goal)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "goal" in info:
                print(json.dumps({"step": self.num_timesteps, "name": self.name, **info["goal"]}),
                      file=self.output, flush=True)
        return True


class SessionControl(BaseCallback):
    """Wall-clock limit, cooperative save/stop, and low-frequency launcher updates."""

    def __init__(self, stop_file, minutes):
        super().__init__()
        self.path = Path(stop_file) if stop_file else None
        self.limit = minutes * 60
        self.attempts, self.best = 0, None
        self.next_report = 0

    def _on_training_start(self):
        self.started, self.initial = time.monotonic(), self.model.num_timesteps

    def finished(self):
        return bool((self.limit and time.monotonic() - self.started >= self.limit)
                    or (self.path and self.path.exists()))

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.attempts += 1
                score = float(info["episode"]["r"])
                self.best = score if self.best is None else max(self.best, score)
        elapsed = time.monotonic() - self.started
        if self.path and elapsed >= self.next_report:
            speed = (self.num_timesteps - self.initial) / max(0.01, elapsed)
            version = self.model._n_updates // max(1, self.model.n_epochs)
            fill = (self.model.rollout_buffer.pos + 1) / self.model.n_steps
            print("RETRO_STATUS " + json.dumps([self.num_timesteps, round(elapsed), round(speed),
                                               self.attempts, self.best, version, fill]), flush=True)
            self.next_report = elapsed + 1
        if (self.limit and elapsed >= self.limit) or (self.n_calls % 8 == 0 and self.finished()):
            print("session ended, saving model")
            return False
        return True


def _keep_states(cfg: dict, run_dir: Path) -> None:
    """Copy the run's own start states into the run dir and point the saved config at the copies, so
    the run can be watched later even if states/ changes. Built-in states stay as names."""
    from src.env.states import find_state, game_dir
    names = as_list(cfg.get("state"))
    if not names:
        return
    kept = []
    for n in names:
        src = find_state(cfg["game"], n)  # fails early with the list of available states
        if src.resolve().is_relative_to(run_dir.resolve()):  # resumed run: already the run's own copy
            kept.append(n)
        elif src.parent == game_dir(cfg["game"]) or Path(n).suffix == ".state":
            dst = run_dir / "states" / src.name
            dst.parent.mkdir(exist_ok=True)
            for i in count():
                candidate = dst if not i else dst.with_name(f"{dst.stem}-{i}{dst.suffix}")
                try:
                    with src.open("rb") as source, candidate.open("xb") as target:
                        shutil.copyfileobj(source, target)
                    kept.append(str(candidate.resolve()))
                    break
                except FileExistsError:
                    continue
        else:
            kept.append(n)
    cfg["state"] = kept if len(kept) > 1 else kept[0]
    print(f"start state(s): {', '.join(names)}")


def make_logger(log_dir: Path, resume_stamp: str | None) -> Logger:
    """stdout + CSV, plus TensorBoard when installed (not in the exe). A resumed session writes its own
    progress-resume-<stamp>.csv; TensorBoard just adds an event file and its curves continue."""
    outs = [make_output_format("stdout", str(log_dir))]
    csv_name = f"progress-resume-{resume_stamp}.csv" if resume_stamp else "progress.csv"
    outs.append(CSVOutputFormat(str(log_dir / csv_name)))
    try:
        import tensorboard  # noqa: F401
        outs.append(make_output_format("tensorboard", str(log_dir)))
    except ImportError:
        pass
    return Logger(str(log_dir), outs)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="path or name, e.g. nes/SuperMarioBros-Nes (with --resume RUN: the run's config)")
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=8, help=f"parallel emulators, 1..{MAX_ENVS}")
    p.add_argument("--frame-skip", type=int, default=None,
                   help="frames per agent action (higher = faster emulation, coarser control)")
    p.add_argument("--platformer", action="store_true", help="start a fresh rightward platformer policy")
    p.add_argument("--goal", type=json.loads, help="guided goal as JSON, or {} for original scoring")
    p.add_argument("--training-mode", choices=("standard", "smooth", "continuous"), default="standard")
    p.add_argument("--watch", action="store_true", help="show all envs live in a tiled window")
    p.add_argument("--view", choices=VIEWS, default="grid",
                   help="watch layout: grid, spotlight (best instance large) or solo (best only); V cycles")
    p.add_argument("--fullscreen", action="store_true", help="start the live view fullscreen (F11 or Alt+Enter toggles, ESC leaves)")
    p.add_argument("--controller", action="store_true",
                   help="show the controller under the main screen with the buttons being pressed (I toggles)")
    p.add_argument("--reset-mode", choices=RESET_MODES, default="continuous",
                   help="continuous: each instance restarts when it fails; sync: all play until they fail, "
                        "then restart together")
    p.add_argument("--state", default=None,
                   help="start every episode from this save state (overrides the config's 'state'); "
                        "comma-separate several to pick one at random per episode")
    p.add_argument("--curiosity", choices=CURIOSITY_MODES, default=None,
                   help="RND novelty bonus: auto (default: on only if the config has no reward rules), "
                        "off, mix (config reward + novelty) or only (novelty only)")
    p.add_argument("--auto-rewards", action="store_true",
                   help="game has no reward rules: find score/progress/lives first and save them to its config "
                        "(src/rewards/auto_find.py)")
    p.add_argument("--curiosity-coef", type=float, default=None, help="weight of the novelty bonus")
    p.add_argument("--record", choices=RECORD_CHOICES, default="mp4",
                   help="save each new best episode as video in <run>/videos (off to disable)")
    p.add_argument("--record-keep", type=int, default=5, help="newest best-run videos to keep (0 = all)")
    p.add_argument("--watch-fps", type=float, default=30, help="window redraws per second while watching")
    p.add_argument("--n-steps", type=int, default=None, help="PPO rollout length per env (overrides config)")
    p.add_argument("--checkpoint-every", type=int, default=100_000, help="timesteps between checkpoints")
    p.add_argument("--resume", default=None,
                   help="run dir (continues its latest model) or model .zip (e.g. a checkpoint) to train further")
    p.add_argument("--checkpoint", default=None,
                   help="with --resume RUN: which model, 'latest' (default), 'final' or a step count")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto")
    p.add_argument("--runs-dir", default=str(RUNS_DIR))
    p.add_argument("--minutes", type=int, default=0, help="also stop after this many minutes (0 disables timer)")
    p.add_argument("--stop-file", default=None, help="training stops and saves when this file appears")
    return p


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def resolve_resume(a) -> tuple[Path | None, Path | None, bool]:
    """-> (model to load, run dir it belongs to, continue in that run dir?)."""
    if not a.resume:
        return None, None, False
    src = Path(a.resume)
    if src.is_dir():
        model, run = pick_model(src, a.checkpoint), src
    elif src.exists():
        model, run = src, run_of(src)
    else:
        raise FileNotFoundError(f"--resume: {src} not found")
    # Only the run's newest model continues in place; an older one branches into a new run so
    # later checkpoints and graphs of the original are not overwritten.
    same = run is not None and model.resolve() == latest_model(run).resolve()
    return model, run, same


def find_rewards_first(config: str, state: str | None) -> dict | None:
    """--auto-rewards: let the reward finder pick rewards for a game that has none, and train with them."""
    from src.tools.find_rewards import auto_rewards
    print("no rewards set up: looking for the score, progress and lives (a few seconds) ...")
    name, lines = auto_rewards(config, state=as_list(state) if state else None)
    if not lines:
        print("nothing looked sure enough: training on curiosity alone")
        return None
    print("found and saved to the game's settings (Edit rewards shows them):\n  " + "\n  ".join(lines))
    return load_config(name)


def main(argv=None) -> Path:
    a = parse_args(argv)
    import torch
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use the CUDA edition with an NVIDIA driver or choose CPU.")
    model_path, src_run, in_place = resolve_resume(a)
    if not a.config and not src_run:
        raise SystemExit("--config is required (unless --resume points into a run dir)")
    cfg = load_config(a.config) if a.config else model_config(model_path, src_run)
    if in_place and a.config:
        in_place = False  # a different game or reward config must not replace the source run
    if a.minutes < 0:
        raise ValueError("--minutes cannot be negative")
    if a.n_steps is not None and a.n_steps < 1:
        raise ValueError("--n-steps must be positive")
    if a.auto_rewards and not a.platformer and not model_path and a.config and not cfg["reward"]["rules"]:
        cfg = find_rewards_first(a.config, a.state) or cfg
    if a.platformer:
        if model_path:
            raise ValueError("Start a new AI to change the controller layout. Keep your existing save.")
        from src.rewards.platformer import preset
        cfg = preset(cfg)
    if cfg.get("platformer"):
        if a.goal:
            raise ValueError("Platformer has its own scoring. Start a separate AI for guided goals.")
        a.curiosity = "off"
    if a.goal is not None:
        cfg["goal"] = a.goal
    if a.frame_skip:
        cfg["frame_skip"] = a.frame_skip
    if cfg.get("goal"):
        from src.rewards.goals import validate_goal
        validate_goal(cfg, cfg["goal"])
        a.curiosity = "off"
    if a.state:
        cfg["state"] = as_list(a.state)
    checks = []
    if cfg.get("platformer"):
        from src.rewards.platformer import validate_start
        states = as_list(cfg.get("state"))
        if not states:
            raise ValueError("Choose a playable starting save for Platformer.")
        for state in states:
            print(f"Checking idle, random, running and jumping from {Path(state).stem}...", flush=True)
            check = validate_start(dict(cfg, state=state))
            print(json.dumps(check), flush=True)
            if not check["passed"]:
                raise ValueError("Platformer movement check failed. Choose a playable start with room to move "
                                 "right and check the X and lives values.")
            checks.append(check)
    slug = game_slug(cfg)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if in_place:
        run_dir, log_dir = src_run, src_run / "logs"
        monitor_dir = reserve_dir(run_dir / "monitor", f"resume-{stamp}")
        stamp = monitor_dir.name.removeprefix("resume-")
        legacy = run_dir / "legacy_config.json"
        if not legacy.exists():
            shutil.copyfile(run_dir / "config.json", legacy)
        (run_dir / f"args-resume-{stamp}.json").write_text(json.dumps(vars(a), indent=2))
    else:
        run_dir = reserve_dir(Path(a.runs_dir) / slug, stamp)
        monitor_dir, log_dir = run_dir / "monitor", run_dir / "logs"
        meta = {**vars(a), "resumed_from": str(model_path)} if model_path else vars(a)
        (run_dir / "args.json").write_text(json.dumps(meta, indent=2))
    for d in (monitor_dir, log_dir, run_dir / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)
    if checks:
        (run_dir / f"validation-{stamp}.json").write_text(json.dumps(checks, indent=2))
    _keep_states(cfg, run_dir)
    cfg.pop("_path", None)
    curiosity = resolve_mode(cfg, a.curiosity)
    coef = cfg["reward"].get("curiosity_coef", 1.0) if a.curiosity_coef is None else a.curiosity_coef
    cfg["reward"] = {**cfg["reward"], "curiosity": curiosity, "curiosity_coef": coef}
    if not in_place:
        (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"run dir: {run_dir}")
    if model_path:
        print(f"resuming from {model_path} ({model_steps(model_path) or 0:,} steps)"
              + ("" if in_place else ", as a new run"))

    with ExitStack() as cleanup:
        _train(a, cfg, model_path, run_dir, monitor_dir, stamp if in_place else None, cleanup)
    print(f"saved {run_dir / 'final_model.zip'}")
    return run_dir


def _train(a, cfg, model_path, run_dir, monitor_dir, resume_stamp, cleanup: ExitStack):
    formats = record_formats(a.record)
    env = make_vec_env(cfg, a.n_envs, seed=a.seed, monitor_dir=str(monitor_dir), reset_mode=a.reset_mode,
                       record=bool(formats))
    cleanup.callback(env.close)
    recorder = BestRecorder(env, run_dir / "videos", formats, fps=60 / cfg["frame_skip"], keep=a.record_keep)
    cleanup.callback(recorder.finish)
    curiosity, coef = cfg["reward"]["curiosity"], cfg["reward"]["curiosity_coef"]
    rnd = None
    if curiosity != "off":
        rnd = env = VecRND(env, curiosity, coef, frame_channels=1 if cfg["obs"]["grayscale"] else 3,
                           device=a.device, seed=a.seed)
        if model_path:
            restore_curiosity(rnd, model_path)
    print(f"curiosity: {curiosity}" + ("" if curiosity == "off" else f" (coef {coef})"))
    hp = {**PPO_DEFAULTS, **cfg.get("train", {})}
    if a.n_steps:
        hp["n_steps"] = a.n_steps
    hp["batch_size"] = min(hp["batch_size"], hp["n_steps"] * a.n_envs)
    if model_path:
        overrides = {"n_steps": a.n_steps} if a.n_steps is not None else {}
        model = PPO.load(model_path, env=env, device=a.device, rollout_buffer_class=MaskedRolloutBuffer,
                         **overrides)
        model.batch_size = min(model.batch_size, model.n_steps * a.n_envs)
    else:
        model = PPO("CnnPolicy", env, seed=a.seed, device=a.device, verbose=0,
                    rollout_buffer_class=MaskedRolloutBuffer, **hp)

    cfg["train"] = {**cfg.get("train", {}), "n_steps": model.n_steps, "batch_size": model.batch_size}
    logger = make_logger(run_dir / "logs", resume_stamp)
    cleanup.callback(logger.close)
    model.set_logger(logger)

    from src.env.ghosts import History
    history = History(run_dir / "ghosts", cfg, a.n_envs)
    cleanup.callback(history.flush)
    callbacks = [GhostCallback(history), SnapshotCallback(max(1, a.checkpoint_every // a.n_envs), run_dir / "checkpoints", cfg, rnd)]
    coach = None
    if cfg.get("platformer"):
        from src.agents.platform_coach import Coach
        coach = Coach(cfg, run_dir, cleanup, model, a.minutes)
        callbacks.append(coach)
    if cfg.get("goal"):
        log = cleanup.enter_context((run_dir / "goals.jsonl").open("a", encoding="utf8"))
        callbacks.append(GoalLog(log, cfg["goal"]))
    if a.reset_mode == "sync":
        callbacks.append(FrozenMaskCallback())
    if formats:
        callbacks.append(RecordBestCallback(recorder))
    control = SessionControl(a.stop_file, a.minutes)
    if a.stop_file or a.minutes:
        callbacks.append(control)
    watch = None
    if a.watch:
        watch = WatchCallback(a.n_envs, a.watch_fps, f"RetroMLG train: {game_slug(cfg)}", a.view, a.fullscreen,
                              a.controller, cfg["console"])
        if coach:
            coach.watch = watch
        watch.history = history
        watch.mode = a.training_mode
        watch.control = control if a.stop_file or a.minutes else None
        callbacks.append(watch)
        cleanup.callback(watch.close)
    print(f"training mode: {a.training_mode}, learner: {model.device}")
    started, initial = time.perf_counter(), model.num_timesteps
    try:
        learn(model, a.timesteps, CallbackList(callbacks), model_path is None, a.training_mode, watch)
    except KeyboardInterrupt:
        print("interrupted, saving model")
    elapsed = time.perf_counter() - started
    metrics = dict(mode=a.training_mode, device=str(model.device), seconds=elapsed,
                   steps=model.num_timesteps-initial, steps_per_second=(model.num_timesteps-initial)/elapsed,
                   draws=watch.draws if watch else 0, max_frame_gap=watch.max_gap if watch else None,
                   stall_seconds=watch.gap_time if watch else None, updates=model._n_updates)
    save_model(model, run_dir / "final_model.zip", cfg, rnd)
    filename = f"metrics-{resume_stamp}.json" if resume_stamp else "metrics.json"
    (run_dir / filename).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
