"""Reward finder: synthetic traces for each kind of value, the "record" rule, writing suggestions into a config,
and the real thing on Airstriker (bundled ROM): it must find the score and lives the hand-made config uses."""
import json

import numpy as np
import pytest

from src.rewards import auto_find as af
from src.rewards.from_ram import RamReward
from src.tools import config_edit as ce


def _trace(T=3000, seed=0, deaths=(900, 1900), game_over=None):
    """A made-up NES game: score (6 decimal digits at 0x10), Mario-style position (page 0x20 + pos 0x21),
    lives at 0x30, a frame timer at 0x40 and a random byte at 0x50. RIGHT held 70% of the time."""
    rng = np.random.default_rng(seed)
    buttons = ["B", "A", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT"]
    rec = af.TraceRecorder(buttons)
    ram = np.zeros(256, np.uint8)
    score, x, lives = 0, 40, 2
    pad = np.zeros(len(buttons), np.uint8)
    for t in range(T):
        if t % 15 == 0:
            pad = np.zeros(len(buttons), np.uint8)
            pad[7 if rng.random() < 0.7 else 6] = 1
        x += 2 if pad[7] else -1
        x = max(x, 0)
        if t in deaths:
            lives -= 1
            x = 40
        if rng.random() < 0.004:
            score += int(rng.choice([100, 200, 50]))
        ram[0x10:0x16] = [int(c) for c in f"{score:06d}"]
        ram[0x20], ram[0x21] = x // 256, x % 256
        ram[0x30] = lives
        ram[0x40] = t % 256
        ram[0x50] = rng.integers(256)
        rec.add(ram, pad, {})
    return rec.trace()


def _idle(T=1200):
    rec = af.TraceRecorder(["B", "A", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT"])
    ram = np.zeros(256, np.uint8)
    for t in range(T):
        ram[0x20], ram[0x21], ram[0x30] = 0, 40, 2
        ram[0x40] = t % 256
        rec.add(ram, np.zeros(8, np.uint8), {})
    return rec.trace()


def test_trace_round_trip(tmp_path):
    tr = _trace(T=500)
    path = tr.save(tmp_path / "t.npz")
    back = af.Trace.load(path)
    assert len(back) == 500 and back.buttons == tr.buttons
    np.testing.assert_array_equal(back.series(0x10, "d6"), tr.series(0x10, "d6"))
    assert back.series(0x99, "u1")[0] == 0  # never-changing byte read from the first frame


def test_finds_score_progress_and_lives():
    sug = af.analyse(_trace(), _idle(), "nes", frame_skip=4)
    best = {}
    for s in sug:
        best.setdefault(s.kind, s)
    assert best["score"].vars["score"] == {"address": "0x0010", "type": "d6"}
    assert best["progress"].derived["progress"] == {"progress_page": 256, "progress_pos": 1}
    assert best["progress"].vars["progress_page"]["address"] == "0x0020"
    assert best["progress"].vars["progress_pos"]["address"] == "0x0021"
    assert best["lives"].vars["lives"]["address"] == "0x0030"
    # the frame timer and the random byte are never suggested
    assert not any("0x0040" in s.where or "0x0050" in s.where for s in sug)
    picked = {s.kind for s in af.auto_pick(sug)}
    assert picked == {"score", "progress", "lives"}


def test_timer_is_left_out_by_the_idle_run():
    sug = af.analyse(_trace(), _idle(), "nes")
    assert all(s.where != "0x0040 (u1)" for s in sug)


def test_record_rule_cannot_be_farmed():
    cfg = {"ram": {"vars": {"x": {"address": 0, "type": "u1"}}}, "reward": {"rules": [
        {"var": "x", "op": "record", "scale": 1.0, "clip": [0, 5]}]}, "done": {"any": []}}
    r = RamReward(cfg)
    r.reset(np.array([10], np.uint8))
    total = 0.0
    for v in [12, 11, 12, 11, 12, 20, 13, 21]:  # back and forth earns nothing, new bests do (clipped to 5)
        total += r.step(np.array([v], np.uint8))[0]
    assert total == pytest.approx(2 + 5 + 1)
    r.reset(np.array([0], np.uint8))  # a new try starts from scratch
    assert r.step(np.array([3], np.uint8))[0] == pytest.approx(3)


def test_apply_suggestions_writes_a_valid_config(tmp_path):
    sug = af.analyse(_trace(), _idle(), "nes")
    raw = ce.new_config("Fake-Nes-v0")
    lines = af.apply_suggestions(raw, af.auto_pick(sug), end_on_life_lost=True, auto=True)
    ce.check(raw)
    assert any("beats its best" in ln for ln in lines)
    assert all(r.get("auto") for r in raw["reward"]["rules"])
    assert "found automatically" in ce.describe_rule(raw["reward"]["rules"][0])
    assert raw["reward"]["curiosity"] == "mix"
    assert {"var": "lives", "op": "decrease"} in raw["done"]["any"]
    # applying again adds nothing twice
    assert af.apply_suggestions(raw, af.auto_pick(sug), auto=True) == []
    # suggestions survive the trip through the file the launcher reads
    path = af.save_suggestions(tmp_path / "s.json", sug, byteswap16=False, frames=3000, source="random play")
    back, meta = af.load_suggestions(path)
    assert back == sug and meta["source"] == "random play"
    json.loads(path.read_text())


def test_genesis_gets_byteswap_when_it_has_no_values():
    cfg = {"console": "genesis", "ram": {"vars": {}, "byteswap16": False}}
    assert af.prepare_config(cfg)["ram"]["byteswap16"] is True
    kept = {"console": "genesis", "ram": {"vars": {"a": {"address": 1}}, "byteswap16": False}}
    assert af.prepare_config(kept)["ram"]["byteswap16"] is False


def test_airstriker_finds_the_known_score_and_lives():
    """Random play on the bundled ROM, without Stable-Retro's own data as a hint."""
    from src.config import load_config
    from src.tools import find_rewards as fr
    cfg = af.prepare_config(load_config("genesis/Airstriker-Genesis"))
    tr = fr.explore(cfg, 60 * 60 * 2, seed=0, log=lambda *_: None)
    tr.info = {}
    sug = af.analyse(tr, fr.idle(cfg, 1500), "genesis", 4, byteswap16=True)
    picked = {s.kind: s for s in af.auto_pick(sug)}
    known = {"score": tr.series(0x024E, ">u4"), "lives": tr.series(0x025B, "u1")}
    for kind, series in known.items():
        s = picked[kind]
        (name, spec), = s.vars.items()
        found = tr.series(int(spec["address"], 16), spec["type"])
        assert np.array_equal(found, series), f"{kind}: picked {s.where}"
