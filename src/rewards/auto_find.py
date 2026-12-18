"""Reward finder: watch the game's memory while someone plays (or while random buttons are pressed) and
guess which numbers are the score, the progress through the level, the lives and the level number.

Two ways to use it, both from the launcher (Edit rewards > "Find rewards for me...", or the wizard):

  Suggest and confirm   analyse() ranks candidates; the launcher shows them in plain words with a graph of
                        each value and you tick the ones to use (apply_suggestions writes the config).
  Fully automatic       auto_pick() takes only the confident ones. Nothing is hidden: the result is a normal
                        config file you can open in the reward editor.

What it looks for (all within one try; frames where a try restarts are ignored):
  score     only ever goes up, in jumps, and doesn't go up when nobody presses anything
  progress  keeps reaching new highs as the player moves on (a "page + position" pair like Mario's
            x_page * 256 + x_screen is found by matching the page's +1 with the position wrapping 255 -> 0)
  lives     a small number that drops by exactly 1 a few times (and is at its lowest when the game ends)
  level     a small number that goes up by exactly 1 a few times and stays there

Things that change on their own (timers, animation counters, auto-scrolling) are filtered out by comparing
with a short run where no buttons are pressed (the "idle" trace).

Safeguards for automatic rewards: score and progress use the "record" rule (points only for beating the
best of this try, so going back and forth earns nothing) with a cap per step, wrong guesses can't be farmed
for unlimited points, and curiosity stays on as a mix so the AI keeps exploring.
"""
from __future__ import annotations

import json
import math
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

SETTLE = 60          # frames after each restart that are ignored (games scribble over RAM while starting up)
BIG_ENDIAN = ("genesis", "megadrive", "sms", "gamegear", "32x")
WORD_SWAPPED = ("genesis", "megadrive", "32x")  # the emulator core hands these over with each 16-bit word swapped

# break reasons stored per frame
CONTINUES, RESTART, GAME_OVER = 0, 1, 2


# ---------------------------------------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Trace:
    """Memory of every frame of some play: ram0 (first frame, whole RAM) + the bytes that ever changed."""
    ram0: np.ndarray                 # uint8 (N,)
    addrs: np.ndarray                # int64 (k,) addresses that changed at some point
    vals: np.ndarray                 # uint8 (T, k)
    pads: np.ndarray                 # uint8 (T, B) buttons held
    buttons: list[str]
    breaks: np.ndarray               # uint8 (T,) CONTINUES / RESTART (new try or loaded state) / GAME_OVER
    info: dict[str, np.ndarray] = field(default_factory=dict)  # numeric game data per frame (Stable-Retro)

    def __len__(self) -> int:
        return len(self.breaks)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        info = {f"info_{k}": v for k, v in self.info.items()}
        with open(path, "wb") as f:  # file handle: np.savez would add .npz to any other suffix
            np.savez_compressed(f, ram0=self.ram0, addrs=self.addrs, vals=self.vals, pads=self.pads,
                                breaks=self.breaks, buttons=np.array(json.dumps(self.buttons)), **info)
        return path

    @classmethod
    def load(cls, path) -> "Trace":
        with np.load(path) as z:
            return cls(z["ram0"], z["addrs"], z["vals"], z["pads"], json.loads(str(z["buttons"])), z["breaks"],
                       {k[5:]: z[k] for k in z.files if k.startswith("info_")})

    # ---- reading values ------------------------------------------------------------------------------
    def byte(self, a: int) -> np.ndarray:
        i = np.searchsorted(self.addrs, a)
        if i < len(self.addrs) and self.addrs[i] == a:
            return self.vals[:, i].astype(np.int64)
        return np.full(len(self), int(self.ram0[a]) if 0 <= a < len(self.ram0) else 0, np.int64)

    def series(self, addr: int, typ: str) -> np.ndarray:
        """Value of a config var {"address": addr, "type": typ} on every frame (same maths as from_ram)."""
        if typ.startswith("d"):
            out = np.zeros(len(self), np.int64)
            for a in range(addr, addr + int(typ[1:])):
                out = out * 10 + self.byte(a) % 10
            return out.astype(np.float64)
        dt = np.dtype(typ)
        n = dt.itemsize
        b = [self.byte(addr + j) for j in range(n)]
        if dt.byteorder == ">":
            b = b[::-1]
        out = np.zeros(len(self), np.int64)
        for j, col in enumerate(b):
            out |= col << (8 * j)
        if dt.kind == "i":
            out = np.where(out >= 1 << (8 * n - 1), out - (1 << (8 * n)), out)
        return out.astype(np.float64)


class TraceRecorder:
    """Builds a Trace frame by frame without keeping 64 KB per frame: each frame is stored as the zlib'd XOR
    with the previous one (mostly zeros), and only the bytes that ever changed are unpacked at the end."""

    def __init__(self, buttons, max_frames: int = 60 * 60 * 20):
        self.buttons = list(buttons)
        self.max_frames = max_frames
        self.chunks: list[bytes] = []
        self.pads: list[np.ndarray] = []
        self.breaks: list[int] = []
        self.info: list[dict] = []
        self.ram0: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.changed: np.ndarray | None = None
        self._break = RESTART

    def __len__(self) -> int:
        return len(self.pads)

    @property
    def full(self) -> bool:
        return len(self.pads) >= self.max_frames

    def mark(self, reason: int = RESTART) -> None:
        """The next frame doesn't follow on from the last one (new try, loaded state ...)."""
        self._break = max(self._break, reason)

    def add(self, ram, pad, info=None) -> bool:
        if self.full:
            return False
        ram = np.array(ram, dtype=np.uint8, copy=True)
        if self.prev is None:
            self.ram0, self.prev = ram.copy(), ram
            self.changed = np.zeros(len(ram), bool)
        x = ram ^ self.prev
        self.changed |= x.astype(bool)
        self.chunks.append(zlib.compress(x.tobytes(), 1))
        self.prev = ram
        self.pads.append(np.asarray(pad, np.uint8).copy())
        self.breaks.append(self._break)
        self._break = CONTINUES
        self.info.append({k: float(v) for k, v in (info or {}).items()
                          if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)})
        return True

    def trace(self) -> Trace:
        if self.ram0 is None:
            raise ValueError("nothing was recorded")
        addrs = np.flatnonzero(self.changed).astype(np.int64)
        vals = np.empty((len(self.chunks), len(addrs)), np.uint8)
        cur = self.ram0.copy()
        for i, c in enumerate(self.chunks):
            cur ^= np.frombuffer(zlib.decompress(c), np.uint8)
            vals[i] = cur[addrs]
        keys = sorted({k for d in self.info for k in d})
        info = {k: np.array([d.get(k, np.nan) for d in self.info]) for k in keys}
        return Trace(self.ram0, addrs, vals, np.array(self.pads, np.uint8).reshape(len(self.pads), -1),
                     self.buttons, np.array(self.breaks, np.uint8), info)


def record_env(env, policy, frames: int, rec: TraceRecorder | None = None, stop=None) -> Trace:
    """Run `env` (RetroMLGEnv, action_mode="buttons", frame_skip=1) with policy(i, buttons) -> pad."""
    rec = rec or TraceRecorder(env.buttons, max_frames=frames)
    env.max_steps = 1 << 62  # the finder decides how long to play
    env.reset()
    rec.mark(RESTART)
    for i in range(frames):
        pad = policy(i, env.buttons)
        _, _r, term, trunc, _info = env.step(pad)
        rec.add(env.ram(), pad, env.backend.info())
        if term or trunc:
            env.reset()
            rec.mark(GAME_OVER)
        if stop and stop(i):
            break
    return rec.trace()


def idle_policy(_i, buttons):
    return np.zeros(len(buttons), np.int8)


def random_policy(seed: int = 0, hold: int = 12, combos: list[list[str]] | None = None):
    """Button mashing that holds each choice for a while (a pad changing every frame barely moves anything).
    Uses the game's own action list when it has one, so "random" means useful moves."""
    rng = np.random.default_rng(seed)
    state = {"pad": None}

    def policy(i, buttons):
        if i % hold == 0 or state["pad"] is None:
            if combos:
                c = combos[rng.integers(len(combos))]
                pad = np.array([b in c for b in buttons], np.int8)
            else:
                pad = (rng.random(len(buttons)) < 0.25).astype(np.int8)
                for b in ("START", "SELECT", "MODE"):  # pausing / menus only waste the exploration
                    if b in buttons:
                        pad[buttons.index(b)] = 0
            state["pad"] = pad
        return state["pad"]
    return policy


# ---------------------------------------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------------------------------------
@dataclass
class Suggestion:
    kind: str                         # score | progress | lives | level
    name: str                         # var name to use in the config
    vars: dict                        # ram vars to add {name: spec}
    derived: dict                     # combined values to add {name: {var: weight}}
    rule: dict                        # reward rule
    done: dict | None                 # optional "a try ends when" condition
    confidence: float                 # 0..1
    why: str                          # plain-language reason
    where: str                        # address(es) for the curious
    preview: list = field(default_factory=list)  # ~120 values over the recording, for a little graph
    start: float = 0.0
    low: float = 0.0
    high: float = 0.0

    @property
    def level(self) -> str:
        return "high" if self.confidence >= 0.7 else "medium" if self.confidence >= 0.4 else "low"

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, d: dict) -> "Suggestion":
        return cls(**d)


@dataclass
class _Cand:
    addr: int
    typ: str
    x: np.ndarray
    span: tuple[int, int]             # bytes covered [lo, hi)
    pair: tuple[int, int] | None = None  # (page addr, position addr) for a combined value


def _diffs(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    d = np.zeros_like(x)
    d[1:] = x[1:] - x[:-1]
    d[~valid] = 0
    return d


def _valid(breaks: np.ndarray) -> np.ndarray:
    """Frames whose change from the previous frame counts: not a restart and not just after one."""
    T = len(breaks)
    ok = np.ones(T, bool)
    for s in np.flatnonzero(breaks):
        ok[s:s + SETTLE] = False
    ok[0] = False
    return ok


def _segments(breaks: np.ndarray) -> list[tuple[int, int]]:
    starts = [int(i) for i in np.flatnonzero(breaks)] or [0]
    if starts[0] != 0:
        starts = [0, *starts]
    ends = [*starts[1:], len(breaks)]
    return [(s, e) for s, e in zip(starts, ends) if e - s > SETTLE]


def _new_bests(x: np.ndarray, segs) -> tuple[int, float]:
    """(frames that beat the best of their try, largest climb above a try's settled start)."""
    n, climb = 0, 0.0
    for s, e in segs:
        y = x[s + SETTLE:e]
        if len(y) < 2:
            continue
        best = np.maximum.accumulate(y)
        n += int((best[1:] > best[:-1]).sum())
        climb = max(climb, float(best[-1] - y[0]))
    return n, climb


def _sig(x: float) -> float:
    """Round to 1 significant digit (rule scales look hand-written)."""
    if x <= 0 or not math.isfinite(x):
        return 0.0
    p = 10 ** math.floor(math.log10(x))
    return float(round(x / p) * p)


def _preview(x: np.ndarray, n: int = 120) -> list[float]:
    if len(x) <= n:
        return [float(v) for v in x]
    idx = np.linspace(0, len(x) - 1, n).astype(int)
    return [float(v) for v in x[idx]]


class _Analysis:
    def __init__(self, trace: Trace, idle: Trace | None, console: str, frame_skip: int, byteswap16: bool):
        self.t, self.idle, self.frame_skip = trace, idle, max(1, frame_skip)
        # byte order of numbers in the RAM view the trace was recorded in
        self.big = console.lower() in BIG_ENDIAN and (byteswap16 or console.lower() not in WORD_SWAPPED)
        self.T = len(trace)
        self.valid = _valid(trace.breaks)
        self.segs = _segments(trace.breaks)
        self.idle_valid = _valid(idle.breaks) if idle is not None else None
        # byte-level stats for every changing address
        V = trace.vals.astype(np.int16)
        D = np.zeros_like(V)
        D[1:] = V[1:] - V[:-1]
        D[~self.valid] = 0
        self.D = D
        self.up = (D > 0).sum(0)
        self.down = (D < 0).sum(0)
        self.up1 = (D == 1).sum(0)
        self.down1 = (D == -1).sum(0)
        self.wrap_dn = (D < -128).sum(0)
        self.wrap_up = (D > 128).sum(0)
        self.vmax = trace.vals.max(0) if len(trace.vals) else np.zeros(0, np.uint8)
        self.vmin = trace.vals.min(0) if len(trace.vals) else np.zeros(0, np.uint8)
        self.held = trace.pads.astype(bool) if trace.pads.size else np.zeros((self.T, 0), bool)
        self.info_names = self._info_names()
        self._digits: dict[int, bool] = {}
        self.respawns: list[int] = []

    # ---- helpers -----------------------------------------------------------------------------------
    def idle_rises(self, c: _Cand) -> float:
        """How often the value goes up when nobody presses anything, relative to while playing (0 = never)."""
        if self.idle is None:
            return 0.0
        if c.pair:
            xi = self.idle.series(c.pair[0], "u1") * 256 + self.idle.series(c.pair[1], "u1")
        else:
            xi = self.idle.series(c.addr, c.typ)
        di = _diffs(xi, self.idle_valid)
        dp = _diffs(c.x, self.valid)
        rate_i = (di > 0).sum() / max(1, self.idle_valid.sum())
        rate_p = (dp > 0).sum() / max(1, self.valid.sum())
        return float(rate_i / rate_p) if rate_p > 0 else (1.0 if rate_i > 0 else 0.0)

    def _info_names(self) -> dict[int, str]:
        """Bytes that match a value in Stable-Retro's own game data (named there, e.g. 'lives', 'score')."""
        names: dict[int, str] = {}
        for key, s in self.t.info.items():
            if np.isnan(s).any() or np.ptp(s) == 0:
                continue
            for i, a in enumerate(self.t.addrs):
                v = self.t.vals[:, i].astype(np.float64)
                if np.array_equal(v, s) or np.array_equal(np.where(v >= 128, v - 256, v), s):
                    names.setdefault(int(a), key)
        return names

    def info_hint(self, c: _Cand, *words: str) -> str | None:
        """Name Stable-Retro's game data gives this value, if it holds exactly the same numbers."""
        for key, s in self.t.info.items():
            if any(w in key.lower() for w in words) and len(s) == len(c.x) and not np.isnan(s).any() \
                    and np.ptp(s) > 0 and np.array_equal(s, c.x):
                return key
        for a in range(*c.span):
            n = self.info_names.get(a)
            if n and any(w in n.lower() for w in words):
                return n
        return None

    def button_share(self, d: np.ndarray, name: str) -> float:
        if name not in self.t.buttons:
            return 0.0
        held = self.held[:, self.t.buttons.index(name)]
        ups = d > 0
        return float((held & ups).sum() / max(1, ups.sum()))

    # ---- candidates for rising values --------------------------------------------------------------
    def rising_candidates(self) -> list[_Cand]:
        t = self.t
        out: list[_Cand] = []
        rising = [int(a) for i, a in enumerate(t.addrs) if self.up[i] >= 2 and self.up[i] >= self.down[i]]
        rising += [int(a) for i, a in enumerate(t.addrs) if self.wrap_dn[i] and self.up[i] >= 2]
        rising = sorted(set(rising))
        seen = set()

        def add(addr, typ, n):
            key = (addr, typ)
            if key in seen or addr < 0 or addr + n > len(t.ram0):
                return
            seen.add(key)
            out.append(_Cand(addr, typ, t.series(addr, typ), (addr, addr + n)))

        for a in rising:
            add(a, "u1", 1)
            for n, code in ((2, "u2"), (4, "u4")):
                # `a` is the lowest (fastest changing) byte of the wider value
                start = a - n + 1 if self.big else a
                if self.big and start % 2:
                    continue
                add(start, (">" if self.big else "<") + code, n)
        out += self.digit_candidates()
        out += self.pair_candidates()
        return out

    def digit_candidates(self) -> list[_Cand]:
        """Scores kept as one decimal digit per byte (very common on the NES), read with type dN: every window of
        2 to 8 digit bytes (never above 9) that ends at a changing digit, or one constant 0 after it (scores
        often end in a fixed 0). The analysis picks the window whose steps look most like points."""
        t = self.t
        out = []
        for i, a in enumerate(t.addrs):
            a = int(a)
            if self.vmax[i] > 9 or self.up[i] < 1:
                continue
            for end in (a, a + 1):
                if end != a and not (end < len(t.ram0) and self._const0(end)):
                    continue
                for n in range(2, 9):
                    lo = end - n + 1
                    if lo < 0 or not all(self._digit(x) for x in range(lo, end + 1)):
                        break
                    out.append(_Cand(lo, f"d{n}", t.series(lo, f"d{n}"), (lo, end + 1)))
        return out

    def _digit(self, a: int) -> bool:
        if a not in self._digits:
            self._digits[a] = bool(self.t.byte(a).max() <= 9)
        return self._digits[a]

    def _const0(self, a: int) -> bool:
        return self._digit(a) and bool(self.t.byte(a).max() == 0)

    def pair_candidates(self) -> list[_Cand]:
        """Page + position pairs: a small 'page' byte goes +1 on the exact frames a position byte wraps
        from high to low (and -1 when it wraps back), so page * 256 + position is one smooth value."""
        t = self.t
        his = [i for i in range(len(t.addrs)) if self.up1[i] >= 1 and int(self.vmax[i]) - int(self.vmin[i]) < 64]
        los = [i for i in range(len(t.addrs)) if self.wrap_dn[i] >= 1]
        if not his or not los:
            return []
        events_lo = {j: (set(np.flatnonzero(self.D[:, j] < -128)), set(np.flatnonzero(self.D[:, j] > 128)))
                     for j in los}
        out = []
        for i in his:
            hu = set(np.flatnonzero(self.D[:, i] == 1))
            hd = set(np.flatnonzero(self.D[:, i] == -1))
            other = int((self.D[:, i] != 0).sum()) - len(hu) - len(hd)
            if other > len(hu) + len(hd):
                continue  # jumps around (a respawn sending you back is fine, now and then)
            for j in los:
                if i == j:
                    continue
                wd, wu = events_lo[j]
                near = lambda a, b: sum(1 for f in a if f in b or f - 1 in b or f + 1 in b)  # noqa: E731
                hits = near(hu, wd) + near(hd, wu)
                total_h, total_w = len(hu) + len(hd), len(wd) + len(wu)
                # every page step lines up with a wrap; a wrap may also be a respawn jumping back
                if hits >= 1 and hits >= 0.8 * total_h and hits >= 0.5 * total_w:
                    hi_a, lo_a = int(t.addrs[i]), int(t.addrs[j])
                    x = t.series(hi_a, "u1") * 256 + t.series(lo_a, "u1")
                    out.append(_Cand(hi_a, "pair", x, (min(hi_a, lo_a), max(hi_a, lo_a) + 1), pair=(hi_a, lo_a)))
        return out

    # ---- scoring -------------------------------------------------------------------------------------
    def score_like(self, c: _Cand) -> tuple[float, str] | None:
        d = _diffs(c.x, self.valid)
        ups, downs = d[d > 0], d[d < 0]
        if len(ups) < 2 or len(downs) > 0.02 * len(ups) or c.pair:
            return None
        if len(ups) > 0.05 * self.valid.sum():
            return None  # changes very often: a timer, a position or a counter, not a score
        idle = self.idle_rises(c)
        if idle > 0.3:
            return None
        steps = np.unique(ups)
        conf = 0.2 + min(0.2, 0.05 * len(ups))
        tens = np.all(ups % 10 == 0) or (c.typ.startswith("d") and np.all(ups % 5 == 0))
        if tens and len(steps) <= 8:
            conf += 0.35                      # points come in round numbers: 10, 50, 200 ...
        if c.typ.startswith("d"):
            conf += 0.1                       # stored as decimal digits, like most scores on screen
        if len(steps) == 1 and steps[0] == 1:
            conf -= 0.25                      # +1 at a time: more like a counter of something
        if len(steps) > 8 or ups.max() > 1000 * ups.min():
            conf -= 0.25                      # jumps of wildly different sizes: not points
        if ups.min() >= 100_000:
            conf -= 0.3                       # huge jumps: bytes of something else read as one number
        hint = self.info_hint(c, "score", "point")
        if hint:
            conf += 0.4
        conf -= 0.5 * idle
        per = f"{steps[0]:g}" if len(steps) == 1 else f"{ups.min():g} to {ups.max():g}"
        why = (f"Only ever went up ({len(ups)} times, by {per} each time) and never on its own: "
               f"looks like the score.")
        if hint:
            why += f" Stable-Retro's data for this game calls it '{hint}'."
        return float(np.clip(conf, 0, 1)), why

    def _direction(self, d: np.ndarray) -> tuple[str | None, float]:
        """The D-pad direction most of the value's rises happen with, and that share."""
        best = (None, 0.0)
        for b in ("RIGHT", "LEFT", "UP", "DOWN"):
            share = self.button_share(d, b)
            if share > best[1]:
                best = (b, share)
        return best

    def _pages(self, c: _Cand) -> int:
        """Most 'pages' (whole 256s) a value climbed through in one try: a level position goes on for many
        screens, a position on the screen never gets past one or two."""
        most = 0
        for s, e in self.segs:
            y = c.x[s + SETTLE:e]
            if len(y) > 1:
                best = np.maximum.accumulate(y)
                most = max(most, int(best[-1] // 256 - y[0] // 256))
        return most

    def progress_like(self, c: _Cand) -> tuple[float, str] | None:
        d = _diffs(c.x, self.valid)
        n_best, climb = _new_bests(c.x, self.segs)
        ups = d[d > 0]
        if n_best < 20 or len(ups) < 20 or c.typ.startswith("d") or c.typ.endswith("4"):
            return None
        idle = self.idle_rises(c)
        if idle > 0.3:
            return None
        step = float(np.median(ups))
        if climb < 15 * step or climb >= 65536:
            return None
        # values that wrap around (255 -> 0) are halves of something bigger: the pair candidate covers them
        wraps = int((d < -0.5 * max(1.0, float(np.ptp(c.x)))).sum())
        if wraps and not c.pair:
            return None
        direction, share = self._direction(d)
        if share < 0.4:
            return None  # rises no matter which way you push: not a position
        pages = self._pages(c)
        conf = 0.15 + min(0.15, n_best / 600) + 0.1 * min(share, 1.0)
        if pages >= 2:
            conf += 0.45                      # went on for screens: a position in the level, not on the screen
        elif pages == 1:
            conf += 0.05
        if c.pair and c.span[1] - c.span[0] > 2:
            conf += 0.1                       # page and position kept apart, like Mario's
        if (d < 0).sum() > len(ups):
            conf -= 0.2                       # goes back as often as forward
        hint = self.info_hint(c, "x", "pos", "scroll", "distance", "progress")
        if hint:
            conf += 0.2
        conf -= 0.5 * idle
        if pages < 1:
            conf = min(conf, 0.35)            # never left the first screen: could just be where you are on it
        why = f"Kept reaching new highs while {direction} was held (up to {climb:g} past the start of a try)"
        why += " and stays put when nobody plays: looks like how far you got in the level."
        if pages < 1:
            why += " It never got past one screen, so it might only be the position on the screen."
        if c.pair:
            why += " It's a page counter plus a position on the page, added up."
        return float(np.clip(conf, 0, 1)), why

    def counter_like(self, i: int, kind: str) -> tuple[float, str, np.ndarray, str] | None:
        """lives: drops by exactly 1 a few times; level: goes up by exactly 1 a few times.
        Read as signed when it dips below 0 (Mario's lives go 0 -> -1 on the last one)."""
        t = self.t
        a = int(t.addrs[i])
        x = t.vals[:, i].astype(np.float64)
        typ = "u1"
        if self.vmax[i] >= 250 and self.vmin[i] <= 10:
            x = np.where(x >= 128, x - 256, x)
            typ = "i1"
        if x.max() > 10 or x.min() < -1:
            return None
        d = _diffs(x, self.valid)
        nz = d[d != 0]
        if len(nz) == 0 or len(nz) > 30 or np.any(np.abs(nz) != 1):
            return None
        n_dn, n_up = int((nz == -1).sum()), int((nz == 1).sum())
        changes = np.flatnonzero(d)
        gaps = np.diff(changes) if len(changes) > 1 else np.array([self.T])
        if gaps.min(initial=self.T) < 30:
            return None  # flickers: a state flag, not a counter
        c = _Cand(a, typ, x, (a, a + 1))
        if kind == "lives":
            if n_dn < 1 or n_up > n_dn // 3:
                return None  # goes up about as often as down: a switch, not a lives counter (1-ups are rare)
            drops = np.flatnonzero(d < 0)
            if len(drops) >= 3 and np.ptp(np.diff(drops)) <= 2:
                return None  # ticks down like a clock: a countdown, not deaths
            conf = 0.3 + min(0.2, 0.1 * n_dn)
            starts = [x[s + SETTLE] if s + SETTLE < e else x[s] for s, e in self.segs]
            if all(1 <= v <= 9 for v in starts):
                conf += 0.1
            # game over right after it hit its lowest value
            go = [s for s in np.flatnonzero(t.breaks == GAME_OVER)]
            if go and all(x[s - 1] <= x.min() for s in go if s > 0):
                conf += 0.3
            if self.idle_rises(c) > 0:
                conf -= 0.1
            if self.respawns:
                drops = np.flatnonzero(d < 0)
                near = sum(1 for f in drops if any(abs(f - r) <= 240 for r in self.respawns))
                if near >= max(1, 0.5 * len(drops)):
                    conf += 0.15              # lost it when the player was sent back: a death
            hint = self.info_hint(c, "live", "life", "rest")
            if hint:
                conf += 0.4
            why = f"A small number (starts at {starts[0]:g}) that went down by exactly 1, {n_dn} time" \
                  f"{'s' * (n_dn != 1)}: looks like lives."
            if hint:
                why += f" Stable-Retro's data for this game calls it '{hint}'."
            return float(np.clip(conf, 0, 1)), why, x, typ
        if n_up < 1 or n_dn > 0 or n_up > 8:
            return None
        if self.idle_rises(c) > 0:
            return None
        conf = 0.2 + min(0.2, 0.1 * n_up)
        hint = self.info_hint(c, "level", "stage", "world", "act", "zone")
        if hint:
            conf += 0.4
        why = f"Went up by exactly 1, {n_up} time{'s' * (n_up != 1)}, and stayed: maybe the level or stage."
        if hint:
            why += f" Stable-Retro's data for this game calls it '{hint}'."
        return float(np.clip(conf, 0, 1)), why, x, typ

    # ---- putting it together -------------------------------------------------------------------------
    def run(self, limit: int = 3) -> list[Suggestion]:
        cands = self.rising_candidates()
        scores = [(c, *r) for c in cands if (r := self.score_like(c))]
        progress = [(c, *r) for c in cands if (r := self.progress_like(c))]
        # frames where the best progress value jumped back a long way (sent back after dying)
        self.respawns = []
        if progress:
            c = max(progress, key=lambda r: r[1])[0]
            d = _diffs(c.x, self.valid)
            self.respawns = [int(f) for f in np.flatnonzero(d < -max(64.0, 0.2 * float(np.ptp(c.x))))]
        out: list[Suggestion] = []
        used: list[tuple[int, int]] = []
        out += self._pick("progress", progress, used, limit)
        out += self._pick("score", scores, used, limit)
        for kind in ("lives", "level"):
            found = []
            for i in range(len(self.t.addrs)):
                r = self.counter_like(i, kind)
                if r:
                    a = int(self.t.addrs[i])
                    found.append((_Cand(a, r[3], r[2], (a, a + 1)), r[0], r[1]))
            out += self._pick(kind, found, used, limit)
        return out

    def _pick(self, kind, found, used, limit) -> list[Suggestion]:
        # best first; for equal confidence prefer values that cover more bytes (carries handled) then lower
        # addresses (stable order)
        def width_pref(c):
            n = c.span[1] - c.span[0]
            if c.typ.startswith("d"):  # 6 digits ending in the score's fixed last 0, like most NES scores
                return abs(n - 6), 0 if self._const0(c.span[1] - 1) else 1
            return -n, 0
        found.sort(key=lambda r: (-r[1], width_pref(r[0]), r[0].addr))
        out = []
        for c, conf, why in found:
            if any(c.span[0] < hi and lo < c.span[1] for lo, hi in used):
                continue
            used.append(c.span)
            out.append(self._suggest(kind, c, conf, why, rank=len(out)))
            if len(out) >= limit:
                break
        return out

    def _suggest(self, kind, c: _Cand, conf, why, rank: int) -> Suggestion:
        base = {"score": "score", "progress": "progress", "lives": "lives", "level": "level"}[kind]
        name = base if rank == 0 else f"{base}_{rank + 1}"
        d = _diffs(c.x, self.valid)
        ups = d[d > 0]
        vars_: dict = {}
        derived: dict = {}
        if c.pair:
            hi, lo = c.pair
            vars_ = {f"{name}_page": {"address": f"0x{hi:04X}", "type": "u1"},
                     f"{name}_pos": {"address": f"0x{lo:04X}", "type": "u1"}}
            derived = {name: {f"{name}_page": 256, f"{name}_pos": 1}}
            where = f"0x{hi:04X} * 256 + 0x{lo:04X}"
        else:
            vars_ = {name: {"address": f"0x{c.addr:04X}", "type": c.typ}}
            where = f"0x{c.addr:04X} ({c.typ})"
        done = None
        if kind == "score":
            typical = float(np.median(ups)) if len(ups) else 1.0
            scale = _sig(1.0 / typical)                      # a typical score jump = about +1 point
            rule = {"var": name, "op": "record", "scale": scale, "clip": [0, 5]}
        elif kind == "progress":
            per_step = float(np.median(ups)) * self.frame_skip if len(ups) else 1.0
            scale = _sig(0.5 / per_step)                     # moving on at a normal pace = about +0.5 per step
            rule = {"var": name, "op": "record", "scale": scale, "clip": [0, 1]}
        elif kind == "lives":
            rule = {"var": name, "op": "decrease", "reward": -10}
            done = {"var": name, "op": "decrease"}
        else:
            rule = {"var": name, "op": "increase", "reward": 10}
        return Suggestion(kind, name, vars_, derived, rule, done, round(conf, 2), why, where, _preview(c.x),
                          float(c.x[min(SETTLE, len(c.x) - 1)]), float(c.x.min()), float(c.x.max()))


def prepare_config(cfg: dict) -> dict:
    """Settings to record with. A Genesis game without any RAM values yet gets byteswap16 on, so 2- and 4-byte
    numbers read the natural way (the reward finder then writes it into the config with its values)."""
    if cfg["console"].lower() in WORD_SWAPPED and not cfg["ram"].get("vars") and not cfg["ram"].get("byteswap16"):
        cfg["ram"] = {**cfg["ram"], "byteswap16": True}
    return cfg


def analyse(trace: Trace, idle: Trace | None = None, console: str = "nes", frame_skip: int = 4,
            limit: int = 3, byteswap16: bool = False) -> list[Suggestion]:
    """Ranked suggestions (best of each kind first). `idle`: a no-buttons run from the same start, used to
    throw out values that change on their own. `byteswap16`: the RAM view the trace was recorded in."""
    if len(trace) < SETTLE * 2:
        return []
    return _Analysis(trace, idle, console, frame_skip, byteswap16).run(limit)


# ---------------------------------------------------------------------------------------------------------
# Using suggestions
# ---------------------------------------------------------------------------------------------------------
AUTO_MIN = {"health": 2., "axis_x": 2., "axis_y": 2., "score": 0.6, "progress": 0.6, "lives": 0.7, "level": 2.0}  # level: never picked automatically


def auto_pick(suggestions: list[Suggestion]) -> list[Suggestion]:
    """Fully automatic choice: the best confident suggestion of each kind (never level, never a second one)."""
    out, kinds = [], set()
    for s in sorted(suggestions, key=lambda s: -s.confidence):
        if s.kind not in kinds and s.confidence >= AUTO_MIN[s.kind]:
            out.append(s)
            kinds.add(s.kind)
    return out


def _free_name(name: str, taken: set[str]) -> str:
    if name not in taken:
        return name
    i = 2
    while f"{name}_{i}" in taken:
        i += 1
    return f"{name}_{i}"


def apply_suggestions(raw: dict, picked: list[Suggestion], end_on_life_lost: bool = False,
                      auto: bool = False, byteswap16: bool | None = None) -> list[str]:
    """Add the picked suggestions to a raw config (as loaded by config_edit.load_raw). Values that are already
    in the config at the same address are reused. `byteswap16`: the RAM view the suggestions were found in
    (set on a config that has no values yet). Returns plain-language lines of what was added."""
    from src.tools.config_edit import describe_condition, describe_rule
    ram = raw.setdefault("ram", {})
    ram.setdefault("vars", {})
    ram.setdefault("derived", {})
    if picked and byteswap16 is not None and not ram["vars"]:
        ram["byteswap16"] = bool(byteswap16)
    rules = raw.setdefault("reward", {}).setdefault("rules", [])
    done = raw.setdefault("done", {}).setdefault("any", [])
    lines = []
    for s in picked:
        taken = set(ram["vars"]) | set(ram["derived"])
        rename: dict[str, str] = {}
        for v, spec in s.vars.items():
            same = next((k for k, sp in ram["vars"].items() if sp == spec), None)
            rename[v] = same or _free_name(v, taken)
            if not same:
                ram["vars"][rename[v]] = dict(spec)
                taken.add(rename[v])
        for dname, terms in s.derived.items():
            new_terms = {rename.get(k, k): w for k, w in terms.items()}
            same = next((k for k, t in ram["derived"].items() if t == new_terms), None)
            rename[dname] = same or _free_name(dname, taken)
            if not same:
                ram["derived"][rename[dname]] = new_terms
                taken.add(rename[dname])
        if s.kind.startswith("axis_"):
            axis = s.kind[-1]
            tracking = raw.setdefault("tracking", {})
            if tracking.get(axis) != rename[s.name]:
                tracking[axis] = rename[s.name]
                lines.append(f"Track {axis.upper()} with {rename[s.name]}")
            if not s.rule:
                continue
        rule = {**s.rule, "var": rename.get(s.rule["var"], s.rule["var"])}
        if auto:
            rule["auto"] = True
        if not any({k: v for k, v in r.items() if k != "auto"} == {k: v for k, v in rule.items() if k != "auto"}
                   for r in rules):
            rules.append(rule)
            lines.append(describe_rule(rule))
        if s.done and end_on_life_lost:
            cond = {**s.done, "var": rename.get(s.done["var"], s.done["var"])}
            if cond not in done:
                done.append(cond)
                lines.append("Try ends when " + describe_condition(cond))
    if auto and lines and raw["reward"].get("curiosity", "auto") in ("auto", "off"):
        raw["reward"]["curiosity"] = "mix"   # keep exploring in case a guess is wrong
        lines.append("Curiosity: mix (keeps exploring in case a guess is wrong)")
    return lines


def save_suggestions(path, suggestions: list[Suggestion], byteswap16: bool = False, frames: int = 0,
                     source: str = "") -> Path:
    path = Path(path)
    path.write_text(json.dumps({"byteswap16": byteswap16, "frames": frames, "source": source,
                                "suggestions": [s.to_json() for s in suggestions]}))
    return path


def load_suggestions(path) -> tuple[list[Suggestion], dict]:
    """(suggestions, {"byteswap16", "frames", "source"})."""
    d = json.loads(Path(path).read_text())
    return [Suggestion.from_json(x) for x in d.pop("suggestions")], d
