"""Measure saved policies against one common progress metric, retaining their native actions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.env.base_env import RetroMLGEnv
from src.rewards.platformer import preset
from src.runs import model_config, model_steps, run_of


def evaluate(policy, env, seeds, deterministic=False, pump=None):
    import torch
    reports = []
    cuda = policy.device.type == "cuda"
    with torch.random.fork_rng(devices=[policy.device] if cuda else []):
        for seed in seeds:
            torch.random.default_generator.manual_seed(seed)
            if cuda:
                torch.cuda.manual_seed(seed)
            obs, _ = env.reset(seed=seed)
            for index in range(env.max_steps):
                if pump and index % 32 == 0:
                    pump()
                action, _ = policy.predict(obs, deterministic=deterministic)
                obs, _, done, trunc, info = env.step(action)
                if done or trunc:
                    reports.append(dict(info["platform"], seed=seed))
                    break
    return reports


def compare(model, state, seeds):
    from stable_baselines3 import PPO
    run = run_of(model) or model.parent
    source = model_config(model, run)
    cfg = preset(source)
    cfg.update(actions=source["actions"], state=str(state), max_episode_steps=4500)
    env = RetroMLGEnv(cfg)
    try:
        policy = PPO.load(model, device="cpu")
        return dict(steps=model_steps(model), sampled=evaluate(policy, env, seeds),
                    greedy=evaluate(policy, env, [0], True)[0])
    finally:
        env.close()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=32)
    a = p.parse_args(argv)
    data = compare(a.model, a.state.resolve(), range(1000, 1000+a.count))
    a.out.write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
