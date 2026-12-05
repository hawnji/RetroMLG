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
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.logger import CSVOutputFormat, Logger, make_output_format

from src.config import RUNS_DIR, game_slug, load_config
from src.runs import latest_model, model_steps, pick_model, run_of
from src.manual.viewer import VIEWS
from src.agents.masked_buffer import FrozenMaskCallback, MaskedRolloutBuffer
from src.env.states import as_list
from src.env.recorder import BestRecorder
from src.env.sync import RESET_MODES
from src.tools.video import RECORD_CHOICES, record_formats
from src.env.vec import MAX_ENVS, make_vec_env
from src.rewards.curiosity import CURIOSITY_MODES, VecRND, resolve_mode

PPO_DEFAULTS = dict(n_steps=512, batch_size=256, learning_rate=2.5e-4, n_epochs=4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.1, ent_coef=0.01, vf_coef=0.5)


class WatchCallback(BaseCallback):
    """Tiled live view of every training env, redrawn at most `fps` times a second."""

    def __init__(self, n_envs: int, fps: float, title: str, view: str = "grid", fullscreen: bool = False,
                 controller: bool = False, console: str = ""):
        super().__init__()
        self.controller, self.console = controller, console
        self.combos, self.pads = None, None
        self.n_envs, self.fps, self.title, self.view = n_envs, fps, title, view
        self.fullscreen = fullscreen
        self.viewer = None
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
        self._hook_optimizer()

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
            self.frames, self.labels = frames, labels
            if self.viewer.show_pad and "actions" in self.locals:
                from src.manual.controller import action_pads
                self.pads = action_pads(self.locals["actions"], self.combos, self.n_envs)
            self.viewer.show(frames, labels, status=f"steps {self.num_timesteps:,}  {sps:,.0f} steps/s{waiting}",
                             focus=self.focus, dim=list(self.held), pads=self.pads)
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


def _keep_states(cfg: dict, run_dir: Path) -> None:
    """Copy the run's own start states into the run dir and point the saved config at the copies, so
    the run can be watched later even if states/ changes. Built-in states stay as names."""
    import shutil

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
            shutil.copyfile(src, dst)
            kept.append(str(dst))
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
    p.add_argument("--curiosity-coef", type=float, default=1.0, help="weight of the novelty bonus")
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
    model_path, src_run, in_place = resolve_resume(a)
    if not a.config and not src_run:
        raise SystemExit("--config is required (unless --resume points into a run dir)")
    cfg = load_config(a.config or (src_run / "config.json"))
    if a.auto_rewards and not model_path and a.config and not cfg["reward"]["rules"]:
        cfg = find_rewards_first(a.config, a.state) or cfg
    if a.frame_skip:
        cfg["frame_skip"] = a.frame_skip
    if a.state:
        cfg["state"] = as_list(a.state)
    slug = game_slug(cfg)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if in_place:
        run_dir, monitor_dir, log_dir = src_run, src_run / "monitor" / f"resume-{stamp}", src_run / "logs"
        (run_dir / f"args-resume-{stamp}.json").write_text(json.dumps(vars(a), indent=2))
    else:
        run_dir = Path(a.runs_dir) / slug / stamp
        monitor_dir, log_dir = run_dir / "monitor", run_dir / "logs"
        meta = {**vars(a), "resumed_from": str(model_path)} if model_path else vars(a)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "args.json").write_text(json.dumps(meta, indent=2))
    for d in (monitor_dir, log_dir, run_dir / "checkpoints"):
        d.mkdir(parents=True, exist_ok=True)
    _keep_states(cfg, run_dir)
    if not (run_dir / "config.json").exists():
        (run_dir / "config.json").write_text(json.dumps({k: v for k, v in cfg.items() if k != "_path"}, indent=2))
    print(f"run dir: {run_dir}")
    if model_path:
        print(f"resuming from {model_path} ({model_steps(model_path) or 0:,} steps)"
              + ("" if in_place else ", as a new run"))

    formats = record_formats(a.record)
    env = make_vec_env(cfg, a.n_envs, seed=a.seed, monitor_dir=str(monitor_dir), reset_mode=a.reset_mode,
                       record=bool(formats))
    recorder = BestRecorder(env, run_dir / "videos", formats, fps=60 / cfg["frame_skip"], keep=a.record_keep)
    curiosity = resolve_mode(cfg, a.curiosity)
    rnd = None
    if curiosity != "off":
        rnd = env = VecRND(env, curiosity, a.curiosity_coef, frame_channels=1 if cfg["obs"]["grayscale"] else 3,
                           device=a.device, seed=a.seed)
        state = (src_run / "rnd.pt") if src_run and (src_run / "rnd.pt").exists() else \
            (rnd_state_for(model_path) if model_path else None)
        if state:
            rnd.load(state)
            print(f"curiosity state loaded from {state}")
    print(f"curiosity: {curiosity}" + ("" if curiosity == "off" else f" (coef {a.curiosity_coef})"))
    hp = {**PPO_DEFAULTS, **cfg.get("train", {})}
    if a.n_steps:
        hp["n_steps"] = a.n_steps
    hp["batch_size"] = min(hp["batch_size"], hp["n_steps"] * a.n_envs)
    if model_path:
        model = PPO.load(model_path, env=env, device=a.device, rollout_buffer_class=MaskedRolloutBuffer)
    else:
        model = PPO("CnnPolicy", env, seed=a.seed, device=a.device, verbose=0,
                    rollout_buffer_class=MaskedRolloutBuffer, **hp)

    model.set_logger(make_logger(log_dir, stamp if in_place else None))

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
        callbacks.append(WatchCallback(a.n_envs, a.watch_fps, f"RetroMLG train: {slug}", a.view, a.fullscreen,
                                       a.controller, cfg["console"]))
    try:
        model.learn(a.timesteps, callback=CallbackList(callbacks), reset_num_timesteps=model_path is None)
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
