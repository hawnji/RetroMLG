"""Reward finder command (the launcher's "Find rewards for me" window runs this; you never need to type it).

    python -m src.app find-rewards --config nes/SuperMarioBros-Nes                 # explore by itself
    python -m src.app find-rewards --config nes/SuperMarioBros-Nes --trace my.npz  # use your own play
    ... --apply auto      also write the confident ones into the config (fully automatic)
    ... --out found.json  where to write the suggestions (the launcher reads them)

Prints progress lines, then "SUGGESTIONS <path>" when done. See src/rewards/auto_find.py for how it works.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from src.rewards.auto_find import (Trace, analyse, apply_suggestions, auto_pick, idle_policy, prepare_config,
                                   random_policy, record_env, save_suggestions)

EXPLORE_FRAMES = 60 * 60 * 3   # 3 minutes of game time (a few seconds to emulate)
IDLE_FRAMES = 60 * 40


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--state", default=None, help="start from this save state")
    p.add_argument("--trace", default=None, help="a recording of your own play (from Play yourself)")
    p.add_argument("--frames", type=int, default=EXPLORE_FRAMES, help="frames of random exploration")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--apply", choices=["none", "auto"], default="none",
                   help="auto: add the confident suggestions to the game's config")
    p.add_argument("--scan", choices=["classic", "quick", "deep"], default="classic")
    p.add_argument("--direction", choices=["AUTO", "RIGHT", "LEFT", "UP", "DOWN"], default="AUTO")
    p.add_argument("--out", default=None, help="write suggestions here (JSON)")
    return p


def make_env(cfg: dict):
    from src.env.base_env import RetroMLGEnv
    return RetroMLGEnv(cfg, action_mode="buttons", frame_skip=1)


def explore(cfg: dict, frames: int = EXPLORE_FRAMES, seed: int = 0, log=print) -> Trace:
    """Random play (holding each choice for a moment), in a few separate tries."""
    env = make_env(cfg)
    try:
        log(f"exploring: {frames // 60} seconds of random play ...")
        return record_env(env, random_policy(seed, combos=cfg.get("actions")), frames)
    finally:
        env.close()


def idle(cfg: dict, frames: int = IDLE_FRAMES) -> Trace:
    env = make_env(cfg)
    try:
        return record_env(env, idle_policy, frames)
    finally:
        env.close()


def find(cfg: dict, trace: Trace | None = None, frames: int = EXPLORE_FRAMES, seed: int = 0, log=print):
    """Suggestions for `cfg` (from `trace` if given, else from random play). `cfg` must already have gone through
    prepare_config, and a trace must have been recorded with the same RAM view."""
    if trace is None:
        trace = explore(cfg, frames, seed, log)
    log("checking what changes when nobody plays ...")
    base = idle(cfg, min(IDLE_FRAMES, max(600, len(trace) // 2)))
    log(f"analysing {len(trace):,} frames ...")
    return analyse(trace, base, cfg["console"], cfg.get("frame_skip", 4),
                   byteswap16=bool(cfg["ram"].get("byteswap16")))


def auto_rewards(config_name: str, state=None, trace_path=None, frames: int = EXPLORE_FRAMES, seed: int = 0,
                 log=print) -> tuple[str, list[str]]:
    """Fully automatic: find, pick the confident ones, write them into the game's config. Returns (config name,
    what was added). A retro:<Game> gets its own config file first, hence the name."""
    from src.config import load_config
    from src.tools.config_edit import ensure_config, load_raw, save_raw
    name, path = ensure_config(config_name)
    cfg = prepare_config(load_config(name))
    if state:
        cfg["state"] = state
    sug = find(cfg, Trace.load(trace_path) if trace_path else None, frames, seed, log)
    picked = auto_pick(sug)
    if not picked:
        return name, []
    raw = load_raw(path)
    lines = apply_suggestions(raw, picked, auto=True, byteswap16=bool(cfg["ram"].get("byteswap16")))
    if lines:
        save_raw(path, raw)
    return name, lines


def main(argv=None):
    a = build_parser().parse_args(argv)
    from src.config import load_config
    cfg = prepare_config(load_config(a.config))
    if a.state:
        cfg["state"] = a.state
    trace = Trace.load(a.trace) if a.trace else None
    if trace is not None:
        print(f"using your recording: {len(trace) / 60:.0f} seconds of play")
    manual = trace is not None
    if a.scan != "classic":
        from src.rewards.scan import health_candidates
        cfg.pop("goal", None)
        if trace is None:
            trace = explore(cfg, a.frames, a.seed)
    sug = find(cfg, trace, a.frames, a.seed)
    if a.scan != "classic":
        from src.rewards.scan import scan
        print("checking individual directions and movement ...", flush=True)
        sug = scan(cfg, sug, a.direction, a.scan == "deep", a.seed) + health_candidates(trace)
    swap = bool(cfg["ram"].get("byteswap16"))
    out = Path(a.out) if a.out else Path(tempfile.gettempdir()) / "retromlg-found-rewards.json"
    save_suggestions(out, sug, swap, len(trace) if trace is not None else a.frames,
                     "your play" if manual else "random play")
    for s in sug:
        print(f"  {s.kind:8s} {s.level:6s} {s.where:24s} {s.why}")
    if not sug:
        print("nothing looked like a score, progress or lives")
    if a.apply == "auto":
        from src.tools.config_edit import ensure_config, load_raw, save_raw
        name, path = ensure_config(a.config)
        raw = load_raw(path)
        lines = apply_suggestions(raw, auto_pick(sug), auto=True, byteswap16=swap)
        if lines:
            save_raw(path, raw)
            print("added to " + str(path) + ":\n  " + "\n  ".join(lines))
        else:
            print("nothing was sure enough to add automatically")
    print(f"SUGGESTIONS {out}")
    sys.stdout.flush()
    return sug


if __name__ == "__main__":
    main()
