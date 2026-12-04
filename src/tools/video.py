"""Encode emulator frames to MP4 / GIF with the ffmpeg binary that ships inside the imageio-ffmpeg wheel
(so the packaged exe needs nothing installed). Frames are streamed to ffmpeg, never held in one big array.

Self-test (also works as `RetroMLG.exe video-test`):
    python -m src.tools.video [out_dir]
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

FORMATS = ("mp4", "gif")
RECORD_CHOICES = ("off", "mp4", "gif", "both")
GIF_MAX_FPS = 15


def record_formats(choice: str) -> tuple[str, ...]:
    """--record value -> formats to write."""
    return {"off": (), "mp4": ("mp4",), "gif": ("gif",), "both": ("mp4", "gif")}[choice]


def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run(args: list[str], frames: Iterable[np.ndarray]) -> None:
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0  # no console flash from the exe
    p = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", *args], stdin=subprocess.PIPE,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, creationflags=flags)
    try:
        for f in frames:
            p.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    except BrokenPipeError:
        pass
    finally:
        p.stdin.close()
    err = p.stderr.read().decode(errors="replace")
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err.strip()}")


def _raw_input(w: int, h: int, fps: float) -> list[str]:
    return ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-"]


def write_video(path: str | Path, frames: Callable[[], Iterable[np.ndarray]], size: tuple[int, int],
                fps: float) -> Path:
    """Write `path` (.mp4 or .gif). `frames()` returns a fresh iterator of HxWx3 uint8 frames (GIF reads
    them twice: once for the palette, once to encode). `size` = (width, height). Written to a .part file
    first, so a half-written video never shows up under its final name."""
    path = Path(path)
    w, h = size
    tmp = path.with_name(path.name + ".part")
    fmt = path.suffix.lower().lstrip(".")
    if fmt == "mp4":
        # 2x nearest-neighbour upscale keeps pixels sharp (players blur tiny videos); yuv420p plays everywhere.
        _run([*_raw_input(w, h, fps), "-vf", "scale=iw*2:ih*2:flags=neighbor", "-c:v", "libx264",
              "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
              "-f", "mp4", str(tmp)], frames())
    elif fmt == "gif":
        rate = f"fps={min(fps, GIF_MAX_FPS):g}"
        with tempfile.TemporaryDirectory() as d:
            pal = os.path.join(d, "palette.png")
            _run([*_raw_input(w, h, fps), "-vf", f"{rate},palettegen=stats_mode=diff", pal], frames())
            _run([*_raw_input(w, h, fps), "-i", pal, "-lavfi", f"{rate}[x];[x][1:v]paletteuse=dither=none",
                  "-loop", "0", "-f", "gif", str(tmp)], frames())
    else:
        raise ValueError(f"unsupported video format '{fmt}', use one of {FORMATS}")
    os.replace(tmp, path)
    return path


def main(argv=None) -> list[Path]:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else tempfile.mkdtemp(prefix="retromlg-video-"))
    out.mkdir(parents=True, exist_ok=True)
    h, w = 224, 240

    def frames():
        for t in range(60):
            f = np.zeros((h, w, 3), np.uint8)
            f[:, :, 2] = 80
            f[100:124, t * 3:t * 3 + 24] = (255, 215, 0)
            yield f

    paths = [write_video(out / f"test.{fmt}", frames, (w, h), 15) for fmt in FORMATS]
    print(f"ffmpeg: {ffmpeg_exe()}")
    for p in paths:
        print(f"wrote {p} ({p.stat().st_size:,} bytes)")
    return paths


if __name__ == "__main__":
    main()
