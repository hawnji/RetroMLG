import numpy as np
import pytest

from src.rewards.from_ram import RamReward, read_var


def cfg(vars, rules=(), done=(), derived=None, swap=False, penalty=0.0):
    return {"ram": {"byteswap16": swap, "vars": vars, "derived": derived or {}},
            "reward": {"rules": list(rules), "step_penalty": penalty}, "done": {"any": list(done)}}


def test_read_types():
    ram = np.zeros(64, np.uint8)
    ram[0] = 0xFF
    ram[1:3] = [0x12, 0x34]
    ram[3:6] = [4, 0, 1]
    assert read_var(ram, {"address": 0, "type": "u1"}) == 255
    assert read_var(ram, {"address": 0, "type": "i1"}) == -1
    assert read_var(ram, {"address": "0x1", "type": ">u2"}) == 0x1234
    assert read_var(ram, {"address": 1, "type": "<u2"}) == 0x3412
    assert read_var(ram, {"address": 3, "type": "d3"}) == 401
    assert read_var(ram, {"info": "score"}, {"score": 7}) == 7
    with pytest.raises(IndexError):
        read_var(ram, {"address": 63, "type": ">u4"})


def test_byteswap16():
    ram = np.array([0x34, 0x12, 0, 0], np.uint8)  # word-swapped 0x1234
    rr = RamReward(cfg({"v": {"address": 0, "type": ">u2"}}, swap=True))
    assert rr.reset(ram)["v"] == 0x1234


def test_delta_clip_derived_and_penalty():
    c = cfg({"hi": {"address": 0}, "lo": {"address": 1}},
            rules=[{"var": "x", "op": "delta", "scale": 0.5, "clip": [-1, 2]}],
            derived={"x": {"hi": 256, "lo": 1}}, penalty=0.1)
    rr = RamReward(c)
    ram = np.zeros(4, np.uint8)
    rr.reset(ram)
    ram[1] = 2
    r, done, v = rr.step(ram)
    assert v["x"] == 2 and r == pytest.approx(1.0 - 0.1) and not done
    ram[0] = 1  # big jump -> clipped
    r, _, _ = rr.step(ram)
    assert r == pytest.approx(2.0 - 0.1)


def test_event_rules_and_done():
    c = cfg({"lives": {"address": 0}, "state": {"address": 1}},
            rules=[{"var": "lives", "op": "decrease", "reward": -10},
                   {"var": "state", "op": "in", "values": [6, 11], "reward": -1},
                   {"var": "state", "op": "eq", "value": 3, "reward": 5}],
            done=[{"var": "lives", "op": "lt", "value": 1}])
    rr = RamReward(c)
    ram = np.array([2, 0], np.uint8)
    rr.reset(ram)
    ram[1] = 3
    assert rr.step(ram)[:2] == (5.0, False)
    ram[:] = [1, 11]
    assert rr.step(ram)[:2] == (-11.0, False)
    ram[0] = 0
    r, done, _ = rr.step(ram)
    assert done and r == -11.0


def test_stuck_ends_episode_when_no_new_best():
    ram = np.zeros(8, np.uint8)
    rr = RamReward(cfg({"x": {"address": 0}}, done=[{"var": "x", "op": "stuck", "value": 1}]))
    rr.reset(ram)
    for x in range(1, 100):  # moving right: never stuck
        ram[0] = x
        assert not rr.step(ram)[1]
    ram[0] = 50  # walked back: still behind its best of 99, so the clock runs
    dones = [rr.step(ram)[1] for _ in range(60)]
    assert dones.index(True) == 59  # 1 second = 60 frames
    rr.reset(ram)  # a new episode starts the clock over
    assert not rr.step(ram)[1]


def test_stuck_described_in_plain_words():
    from src.tools.config_edit import describe_condition
    assert describe_condition({"var": "x_pos", "op": "stuck", "value": 10}) == \
        "x_pos stops beating its best for 10 seconds"
