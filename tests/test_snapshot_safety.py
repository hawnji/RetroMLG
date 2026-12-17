"""Regression tests for run and checkpoint preservation."""
import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from src.agents import train
from src.runs import list_models, model_config, model_steps, pick_model
from tests.conftest import FREE_GAME


def test_states_and_runs_never_overwrite(tmp_path):
    run = train.reserve_dir(tmp_path, "same-second")
    assert train.reserve_dir(tmp_path, "same-second") != run
    original = run / "states" / "start.state"
    original.parent.mkdir()
    original.write_bytes(b"original")
    paths = []
    for i in range(2):
        state = tmp_path / str(i) / original.name
        state.parent.mkdir()
        state.write_bytes(bytes([i]))
        paths.append(str(state))
    cfg = {"game": "test", "state": paths}
    train._keep_states(cfg, run)
    assert original.read_bytes() == b"original"
    assert [Path(p).read_bytes() for p in cfg["state"]] == [bytes([0]), bytes([1])]


def test_invalid_snapshots_are_skipped(tmp_path):
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    good = folder / "ppo_20_steps.zip"
    with ZipFile(good, "w") as archive:
        archive.writestr("data", json.dumps({"num_timesteps": 20}))
        archive.writestr("policy.pth", b"policy-contents")
        archive.writestr("policy.optimizer.pth", b"optimizer")
    (folder / "ppo_40_steps.zip").write_bytes(good.read_bytes()[:-20])
    (folder / "ppo_50_steps.zip").write_bytes(good.read_bytes().replace(b"policy-contents", b"corrupt-weights"))
    (tmp_path / "final_model.zip").touch()
    assert [m.path for m in list_models(tmp_path)] == [good]
    assert pick_model(tmp_path) == good
    with pytest.raises(FileNotFoundError):
        pick_model(tmp_path, "final")
    good.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        pick_model(tmp_path)


def test_legacy_checkpoints_do_not_load_later_curiosity(tmp_path):
    final = tmp_path / "final_model.zip"
    old = tmp_path / "checkpoints" / "ppo_8_steps.zip"
    old.parent.mkdir()
    for path in (old, final):
        with ZipFile(path, "w") as archive:
            archive.writestr("data", "{}")
    sidecar = tmp_path / "rnd.pt"
    sidecar.write_bytes(b"later training")
    rnd = Mock()
    train.restore_curiosity(rnd, old)
    rnd.load.assert_not_called()
    train.restore_curiosity(rnd, final)
    rnd.load.assert_called_once_with(sidecar)
    for name, skip in (("legacy_config.json", 4), ("config.json", 2)):
        (tmp_path / name).write_text(json.dumps({"game": "Demo-Nes", "console": "nes", "frame_skip": skip}))
    assert model_config(old, tmp_path)["frame_skip"] == 4


def test_partial_save_never_published(tmp_path):
    class BrokenModel:
        def save(self, path):
            path.write_bytes(b"incomplete")
            raise OSError("disk full")

    final = tmp_path / "final_model.zip"
    final.write_bytes(b"original")
    with pytest.raises(OSError, match="disk full"):
        train.save_model(BrokenModel(), final, {}, None)
    assert final.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [final]


def test_resume_uses_overrides_and_preserves_original_on_error(tmp_path, monkeypatch):
    args = ["--runs-dir", str(tmp_path), "--n-envs", "1", "--record", "off", "--checkpoint-every", "8"]
    run = train.main([*args, "--config", FREE_GAME, "--timesteps", "16", "--n-steps", "16", "--frame-skip", "4"])
    final = run / "final_model.zip"
    old = run / "checkpoints" / "ppo_8_steps.zip"
    resume = [*args, "--resume", str(run), "--timesteps", "8", "--n-steps", "8", "--frame-skip", "2"]
    assert train.main(resume) == run
    assert model_steps(final) == 24
    assert model_config(old, run)["frame_skip"] == 4
    assert model_config(final, run)["frame_skip"] == 2
    config = (run / "config.json").read_bytes()
    assert json.loads(config)["train"]["n_steps"] == 8
    before = final.read_bytes()

    def fail(*args, **kwargs):
        raise RuntimeError("training failed")

    monkeypatch.setattr(train.PPO, "learn", fail)
    with pytest.raises(RuntimeError, match="training failed"):
        train.main([*resume, "--frame-skip", "3"])
    assert final.read_bytes() == before
    assert (run / "config.json").read_bytes() == config
