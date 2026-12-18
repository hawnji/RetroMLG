"""Controlled directional probes and small, independent reward experiments."""
from __future__ import annotations

import numpy as np

from src.rewards.auto_find import Suggestion, apply_suggestions
from src.rewards.from_ram import RamReward


def health_candidates(trace):
    """Flag sparse damage-like decreases for human review. Reject regular countdowns."""
    from src.rewards.auto_find import _valid, _preview
    valid = _valid(trace.breaks)
    found = []
    for i, addr in enumerate(trace.addrs):
        x = trace.vals[:, i].astype(int)
        if x.max() < 12:
            continue
        d = np.diff(x, prepend=x[0])
        drops = np.flatnonzero((d < 0) & valid)
        if not 3 <= len(drops) <= 40 or ((d > 0) & valid).sum() > len(drops)//3:
            continue
        gaps = np.diff(drops)
        if gaps.min() < 8 or np.ptp(gaps) < 6 or np.max(-d[drops]) > .7*x.max():
            continue
        if np.max(-d[drops]) <= 1:
            continue
        spec = {"address": hex(int(addr)), "type": "u1"}
        found.append(Suggestion("health", "health", {"health": spec}, {},
                                dict(var="health", op="decrease", reward=-1), None, .38,
                                f"Dropped {len(drops)} times at uneven intervals. Check for damage or ammo use.",
                                spec["address"], _preview(x), float(x[0]), float(x.min()), float(x.max())))
        if len(found) >= 3:
            break
    return found


def axis_candidates(base, negative, positive, axis, direction):
    """Read both byte orders. Reject input mirrors, clocks, wrap jumps and transient flags."""
    if min(map(len, (base, negative, positive))) < 24:
        return []
    n = min(map(len, (base, negative, positive)))
    stack = np.stack([a[:n] for a in (base, negative, positive)])
    # Only decode bytes affected by input, plus adjacent high bytes.
    changed = np.flatnonzero(np.any(stack[1:] != stack[:1], axis=(0, 1)))
    changed = np.unique(np.r_[changed, changed - 1])
    changed = changed[(changed >= 0) & (changed < stack.shape[2])]
    picks = {}
    for typ in ("u1", ">u2", "<u2"):
        addr = changed[changed <= stack.shape[2] - np.dtype(typ).itemsize]
        v = stack[:, :, addr].astype(np.int32)
        if typ != "u1":
            other = stack[:, :, addr+1].astype(np.int32)
            v = v*256 + other if typ == ">u2" else v + other*256
        delta = v[1:] - v[0]
        for j in np.flatnonzero(np.max(abs(delta[:, :20]), axis=(0, 1)) >= 4)[:4096]:
            a, b = delta[:, :, j]
            # Sample 0 precedes the action. Hold for 18 frames, then release.
            sign = np.sign(b[18]-a[18])
            if not sign or max(abs(a[0]), abs(b[0])) > 1:
                continue
            diff = np.diff(np.stack([-a, b]) * sign, axis=1)[:, :18]
            moving = (diff > 0).sum(axis=1)
            if moving.max() < 6 or (diff < 0).sum() > 2 or abs(diff).max() > 64:
                continue
            if abs(b[-1]-a[-1]) < .45 * abs(b[18]-a[18]):
                continue
            values = v[:, :, j]
            if np.ptp(values[0]) > 3:
                continue
            key = tuple((b-a).tolist())
            conf = .46 + .2 * (moving.min() >= 4) + .12 * (moving.max() >= 12)
            name = "player_" + axis
            spec = {"address": hex(int(addr[j])), "type": typ}
            # Tracking never adds points. Explicit directions use a signed record.
            which = ("LEFT", "RIGHT") if axis == "x" else ("UP", "DOWN")
            reward = direction in which
            factor = int(sign) * (1 if direction == which[1] else -1)
            target = name if factor > 0 or not reward else "toward_" + direction.lower()
            derived = {} if target == name else {target: {name: -1}}
            label = f"{which[0]} / {which[1]} changed {axis.upper()} from {values[0,0]} to {values[1,18]} / {values[2,18]}."
            label += f" Reward new ground {direction.lower()}." if reward else " Track for ghosts only."
            s = Suggestion("axis_"+axis, name, {name: spec}, derived,
                           dict(var=target, op="record", scale=.02, clip=[0, 1]) if reward else {},
                           None, float(conf), label, f"{spec['address']} {typ}", values[2].tolist(),
                           float(values[0,0]), float(values.min()), float(values.max()))
            picks.setdefault(key, s)
    return sorted(picks.values(), key=lambda s: -s.confidence)[:3]


def probe(env, direction, delay=12):
    def trial(button):
        env.reset(seed=0)
        neutral = np.zeros(len(env.buttons), np.int8)
        pad = np.array([int(b == button) for b in env.buttons], np.int8)
        rows = []
        for i in range(delay + 26):
            _, _, done, trunc, _ = env.step(pad if delay < i <= delay+18 else neutral)
            if i >= delay:
                rows.append(env.ram().copy())
            if done or trunc:
                break
        return np.array(rows)
    idle = trial(None)
    found = []
    for axis, neg, pos in (("x", "LEFT", "RIGHT"), ("y", "UP", "DOWN")):
        if {neg, pos}.issubset(env.buttons):
            found += axis_candidates(idle, trial(neg), trial(pos), axis, direction)
    return found


def experiments(env, cfg, suggestions, seed, log=print):
    """Train a tiny action selector for each hypothesis, then compare against fresh control trials."""
    from copy import deepcopy
    picks = [s for s in suggestions if s.rule and s.kind not in ("level", "health")][:12]
    if not picks:
        return
    pads = [[b] for b in env.buttons if not b.startswith("_") and b not in ("START", "SELECT", "MODE")]
    combos = [p for p in (cfg.get("actions") or []) if p] + pads
    combos += [[d, b] for d in ("RIGHT", "UP", "LEFT", "DOWN") for b in ("A", "B", "X", "Y")
               if d in env.buttons and b in env.buttons]
    arms = list(dict.fromkeys(tuple(p) for p in combos))[:32]
    if not arms:
        return
    # Score every candidate on identical trajectories. Never write the temporary rules to disk.
    readers = []
    for s in picks:
        temp = deepcopy(cfg)
        temp.pop("goal", None)
        temp["reward"] = {"rules": []}
        temp["done"] = {"any": []}
        apply_suggestions(temp, [s])
        readers.append(RamReward(temp))
    rng = np.random.default_rng(seed)
    def episode(sequence, offset):
        env.reset(seed=0)
        result = np.zeros(len(readers))
        for reader in readers:
            reader.reset(env.backend.ram(), env.backend.info())
        for keys, length in [((), offset)] + [(a, 42) for a in sequence]:
            pad = np.array([b in keys for b in env.buttons], np.int8)
            for _ in range(length):
                _, _, done, trunc, _ = env.step(pad)
                ram, info = env.backend.ram(), env.backend.info()
                for i, reader in enumerate(readers):
                    result[i] += reader.step(ram, info)[0]
                if done or trunc:
                    return result
        return result

    log("checking buttons and combinations against idle play ...")
    scores = np.array([episode([a]*5, 12) for a in arms])
    # Two successive rounds of mutation and selection. Bound the total number of trials.
    parents = [[arms[i]]*5 for i in scores.argmax(axis=0)]
    for round_id in range(2):
        log(f"checking reward combinations, round {round_id+1} of 2 ...")
        pool = list(dict.fromkeys(tuple(seq) for seq in parents))
        for parent in parents:
            child = parent.copy()
            for j in rng.choice(5, 2, replace=False):
                child[j] = arms[rng.integers(len(arms))]
            pool.append(tuple(child))
        scores = np.array([episode(seq, 18+round_id*9) for seq in pool])
        scale = np.maximum(1, abs(scores).max(axis=0))
        normalized = scores / scale
        # Include a balanced mixture of score, movement and life protection.
        mix = normalized.mean(axis=1)
        parents = [list(pool[j]) for j in (normalized + .25*mix[:, None]).argmax(axis=0)]
    log("checking fresh starts for idle points and repeated actions ...")
    for i, s in enumerate(picks):
        wins = 0
        leak = False
        for delay in (6, 37):
            baseline = episode([()]*5, delay)[i]
            value = episode(parents[i], delay)[i]
            random = episode([arms[j] for j in rng.integers(len(arms), size=5)], delay)[i]
            wins += int(value > baseline and value >= random)
            leak |= baseline > 0
        if s.kind == "lives":
            continue
        if leak:
            s.confidence = min(s.confidence, .25)
        elif wins == 0:
            s.confidence = min(.55, s.confidence * .7)
        else:
            s.confidence = min(.95, s.confidence + .04*wins)
        hint = "Idle points detected." if leak else f"Beat idle and matched or beat random in {wins}/2 checks."
        s.why += " " + hint + " Tried " + ", ".join("+".join(a) for a in dict.fromkeys(parents[i])) + "."


def scan(cfg, suggestions, direction, deep, seed):
    from src.tools.find_rewards import make_env
    cfg = dict(cfg, goal={})
    env = make_env(cfg)
    try:
        found = probe(env, direction)
        # A screen coordinate also looks like forward progress. Never silently pay for it twice.
        axes = {(int(spec["address"], 0), spec["type"]) for s in found for spec in s.vars.values()}
        suggestions = [s for s in suggestions if s.kind != "progress" or
                       not any((int(spec["address"], 0), spec["type"]) in axes for spec in s.vars.values())]
        if deep:
            again = probe(env, direction, 32)
            for s in found:
                if not any(t.vars == s.vars and t.derived == s.derived for t in again):
                    s.confidence = min(.35, s.confidence)
                    s.why += " Inconsistent on retest."
            experiments(env, cfg, found + suggestions, seed)
        return found + suggestions
    finally:
        env.close()
