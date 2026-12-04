"""Run directories: find saved models/checkpoints and read training progress.

A run dir looks like runs/<game>/<timestamp>/ with config.json, args.json, final_model.zip,
checkpoints/ppo_<steps>_steps.zip, monitor/*.monitor.csv (one per env; resumed sessions add
monitor/resume-<timestamp>/) and logs/ (progress.csv, TensorBoard events when installed).
"""
from __future__ import annotations

import csv
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_CKPT = re.compile(r"_(\d+)_steps\.zip$")


@dataclass(frozen=True)
class SavedModel:
    path: Path
    steps: int | None  # timesteps the model was trained for (None if unreadable)
    final: bool

    @property
    def label(self) -> str:
        steps = f"{self.steps:,} steps" if self.steps is not None else "? steps"
        return f"final ({steps})" if self.final else f"checkpoint {steps}"


def model_steps(path: Path) -> int | None:
    """Timesteps stored in an SB3 model zip: from the checkpoint name, else from its saved data."""
    m = _CKPT.search(path.name)
    if m:
        return int(m.group(1))
    try:
        with zipfile.ZipFile(path) as z:
            return int(json.loads(z.read("data"))["num_timesteps"])
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None


def list_models(run: Path) -> list[SavedModel]:
    """Every saved model in a run, newest (most trained) first."""
    run = Path(run)
    models = [SavedModel(p, model_steps(p), False) for p in (run / "checkpoints").glob("*.zip")]
    if (run / "final_model.zip").exists():
        models.append(SavedModel(run / "final_model.zip", model_steps(run / "final_model.zip"), True))
    # Most steps first; final wins a tie with a checkpoint of the same step count.
    models.sort(key=lambda m: (m.steps if m.steps is not None else -1, m.final, m.path.stat().st_mtime),
                reverse=True)
    return models


def latest_model(run: Path) -> Path:
    models = list_models(run)
    if not models:
        raise FileNotFoundError(f"no model in {run}")
    return models[0].path


def pick_model(run: Path, which: str | int | None = None) -> Path:
    """which: None/'latest' (most trained), 'final', or a step count (nearest checkpoint at or below it)."""
    models = list_models(run)
    if not models:
        raise FileNotFoundError(f"no model in {run}")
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
