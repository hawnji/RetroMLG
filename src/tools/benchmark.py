"""Reproduce the training comparison with the free Airstriker integration."""
import argparse
import gc
import itertools
import json
import os
import statistics
import threading
from pathlib import Path


def probe(stop, samples):
    import psutil
    from src.hardware import read_gpu
    proc = psutil.Process()
    psutil.cpu_percent()
    while not stop.wait(.7):
        try:
            gpu = read_gpu()
            rss = sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)])
            samples.append((psutil.cpu_percent(), rss / 1024**2, gpu.load, gpu.used))
        except (OSError, psutil.Error, ValueError):
            pass


def evaluate(path):
    import torch
    from stable_baselines3 import PPO
    from src.env.base_env import RetroMLGEnv
    from src.runs import model_config
    model = PPO.load(path, device="cpu")
    env = RetroMLGEnv(model_config(path, path.parent))
    returns = []
    try:
        for seed in (70, 71, 72):
            torch.manual_seed(seed)
            obs, _ = env.reset(seed=seed)
            score = 0
            for _ in range(1200):
                action, _ = model.predict(obs, deterministic=False)
                obs, reward, done, trunc, _ = env.step(action)
                score += reward
                if done or trunc:
                    break
            returns.append(round(score, 3))
        return returns
    finally:
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--devices", nargs="+", default=["cpu", "cuda"])
    a = p.parse_args()
    os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    import torch
    from src.agents import train
    from src.runs import load_episodes
    if "cuda" in a.devices and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use --devices cpu.")
    a.out.mkdir(parents=True, exist_ok=True)
    modes = ["standard", "smooth", "continuous"]
    common = ["--config", "genesis/Airstriker-Genesis", "--state", "Level1", "--watch", "--n-envs", "2",
              "--n-steps", "128", "--record", "off", "--runs-dir", str(a.out / "runs")]
    original = train.learn
    samples = []

    def measured(*args):
        stop = threading.Event()
        sampler = threading.Thread(target=probe, args=(stop, samples))
        sampler.start()
        try:
            return original(*args)
        finally:
            stop.set()
            sampler.join()

    for device in a.devices:
        train.main([*common, "--device", device, "--timesteps", "256"])
    train.learn = measured
    for i, seed in enumerate(a.seeds):
        order = modes[i % 3:] + modes[:i % 3]
        for mode, device in itertools.product(order, a.devices):
            gc.collect()
            samples.clear()
            run = train.main([*common, "--timesteps", str(a.steps), "--seed", str(seed), "--device", device,
                              "--training-mode", mode])
            metrics = json.loads((run / "metrics.json").read_text())
            assert metrics["steps"] == a.steps and metrics["updates"] == a.steps // 256 * 4
            metrics.update(seed=seed, attempts=len(load_episodes(run)), evaluation=evaluate(run / "final_model.zip"))
            for k, column in enumerate(("cpu_pct", "rss_mib", "gpu_pct", "vram_gib")):
                values = [row[k] for row in samples if row[k] is not None]
                metrics[column] = round(statistics.mean(values), 3) if values else None
            with (a.out / "results.jsonl").open("a") as f:
                print(json.dumps(metrics), file=f)
            print("RESULT", metrics, flush=True)


if __name__ == "__main__":
    main()
