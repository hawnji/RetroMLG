"""Run directories: find saved models/checkpoints and read training progress.

A run dir looks like runs/<game>/<timestamp>/ with config.json, args.json, final_model.zip,
checkpoints/ppo_<steps>_steps.zip, monitor/*.monitor.csv (one per env; resumed sessions add
monitor/resume-<timestamp>/) and logs/ (progress.csv, TensorBoard events when installed).
"""
from __future__ import annotations

import csv
import json
import zipfile
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SavedModel:
    path: Path
    steps: int | None  # timesteps the model was trained for (None if unreadable)
    final: bool

    @property
    def label(self) -> str:
        steps = f"{self.steps:,} steps" if self.steps is not None else "? steps"
        return f"final ({steps})" if self.final else f"checkpoint {steps}"


@lru_cache(maxsize=512)
def _checked_steps(path: Path, size: int, modified: int) -> int | None:
    # Cache by file version so refreshing the launcher doesn't re-read every policy.
    try:
        with zipfile.ZipFile(path) as z:
            if not {"data", "policy.pth", "policy.optimizer.pth"}.issubset(z.namelist()):
                return None
            if any(z.getinfo(name).file_size == 0 for name in ("policy.pth", "policy.optimizer.pth")):
                return None
            if "config.json" in z.namelist():
                from src.config import validate
                validate(json.loads(z.read("config.json")))
            steps = json.loads(z.read("data"))["num_timesteps"]
            if type(steps) is int and steps >= 0 and z.testzip() is None:
                return steps
    except (OSError, KeyError, AttributeError, TypeError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error):
        pass
    return None


def model_steps(path: Path) -> int | None:
    """Use the actual SB3 metadata, never the name of a possibly interrupted save."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return _checked_steps(path, stat.st_size, stat.st_mtime_ns)


def model_config(model: Path, run: Path) -> dict:
    """Read the settings at the time of this save, including for older branches."""
    from src.config import load_config, validate

    with zipfile.ZipFile(model) as archive:
        if "config.json" in archive.namelist():
            cfg = json.loads(archive.read("config.json"))
            validate(cfg)
        else:
            legacy = run / "legacy_config.json"
            cfg = load_config(legacy if legacy.exists() else run / "config.json")

    # A restored backup must use its own copies even when the old run still exists.
    def local(name):
        p = Path(name)
        copy = run / "states" / p.name
        if p.suffix == ".state" and p.parent.name == "states" and copy.is_file():
            return str(copy.resolve())
        return name

    state = cfg.get("state")
    if state:
        cfg["state"] = [local(n) for n in state] if isinstance(state, list) else local(state)
    return cfg


def list_models(run: Path) -> list[SavedModel]:
    """Complete models only, most trained first. Final wins ties."""
    run = Path(run)
    final = run / "final_model.zip"
    paths = [final, *sorted((run / "checkpoints").glob("*.zip"), reverse=True)]
    models = [SavedModel(p, steps, p == final) for p in paths if (steps := model_steps(p)) is not None]
    return sorted(models, key=lambda m: m.steps, reverse=True)


def latest_model(run: Path) -> Path:
    models = list_models(run)
    if not models:
        raise FileNotFoundError(f"no intact model in {run}")
    return models[0].path


def pick_model(run: Path, which: str | int | None = None) -> Path:
    """which: None/'latest' (most trained), 'final', or a step count (nearest checkpoint at or below it)."""
    models = list_models(run)
    if not models:
        raise FileNotFoundError(f"no intact model in {run}")
    if which in (None, "", "latest"):
        return models[0].path
    if which == "final":
        for m in models:
            if m.final:
                return m.path
        raise FileNotFoundError(f"no final_model.zip in {run} (training may still be running)")
    steps = int(str(which).replace(",", "").replace("_", ""))
    at_or_below = [m for m in models if m.steps is not None and m.steps <= steps]
    if not at_or_below:
        raise FileNotFoundError(f"no checkpoint at or below {steps:,} steps in {run}")
    return max(at_or_below, key=lambda m: (m.steps, m.final)).path


def run_of(model: Path) -> Path | None:
    """The run dir a model file belongs to, if it sits in one."""
    model = Path(model).resolve()
    run = model.parent.parent if model.parent.name == "checkpoints" else model.parent
    return run if (run / "config.json").exists() else None


def list_runs(runs_dir: Path) -> list[Path]:
    """Run dirs that hold a model, newest first."""
    runs = [d for d in Path(runs_dir).glob("*/*") if d.is_dir() and
            ((d / "final_model.zip").exists() or any((d / "checkpoints").glob("*.zip")))]
    runs.sort(key=lambda d: d.name, reverse=True)
    return runs


@dataclass
class Episodes:
    """Finished training episodes of a run, in the order they ended."""
    steps: np.ndarray     # cumulative timesteps when each episode ended (x axis)
    rewards: np.ndarray
    lengths: np.ndarray
    sessions: list[int]   # cumulative timesteps where each resumed session started

    def __len__(self) -> int:
        return len(self.rewards)


def _read_monitor(path: Path) -> list[tuple[float, float, int]]:
    """(absolute end time, reward, length) per episode in one Monitor CSV. Tolerates a half-written last line."""
    rows = []
    try:
        with open(path, newline="") as f:
            header = json.loads(f.readline().lstrip("#"))
            t0 = float(header.get("t_start", 0))
            for row in csv.DictReader(f):
                try:
                    rows.append((t0 + float(row["t"]), float(row["r"]), int(float(row["l"]))))
                except (TypeError, ValueError, KeyError):
                    continue
    except (OSError, ValueError):
        pass
    return rows


def load_episodes(run: Path) -> Episodes:
    """Read every monitor file of a run (all sessions) and order episodes by when they ended."""
    mon = Path(run) / "monitor"
    groups: dict[Path, list] = {}
    for p in mon.rglob("*.monitor.csv"):
        groups.setdefault(p.parent, []).extend(_read_monitor(p))
    rows, session_starts = [], []
    for i, folder in enumerate(sorted(groups, key=lambda d: (d != mon, d.name))):
        if i and groups[folder]:
            session_starts.append(min(r[0] for r in groups[folder]))
        rows.extend(groups[folder])
    rows.sort()
    if not rows:
        e = np.zeros(0)
        return Episodes(e, e, e.astype(int), [])
    t, r, l = (np.array(c) for c in zip(*rows))
    steps = np.cumsum(l)
    sessions = [int(steps[np.searchsorted(t, s)] - l[np.searchsorted(t, s)]) for s in session_starts]
    return Episodes(steps, r, l, sessions)


def rolling_mean(x: np.ndarray, window: int) -> np.ndarray:
    """Mean of the last `window` values at each point (shorter at the start)."""
    if len(x) == 0:
        return x
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - window)
    return (c[idx] - c[lo]) / (idx - lo)
