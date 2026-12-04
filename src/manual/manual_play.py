"""Play a game yourself through the same env layer the agent uses (reward + RAM vars shown live).

    python -m src.manual.manual_play --config nes/SuperMarioBros-Nes

Keys: arrows = D-pad, Z = B, X = A, C = C, A/S/D = Y/X/Z, Q/W = L/R,
      Enter = START, Right Shift = SELECT/MODE.
      SPACE pause, R reset, +/- speed, 0 uncapped, F1 toggle RAM vars, ESC quit.
"""
from __future__ import annotations

import argparse

import numpy as np
import pygame

from src.config import load_config
from src.env.base_env import RetroMLGEnv
from src.manual.viewer import GridViewer

KEYMAP = {
    pygame.K_UP: "UP", pygame.K_DOWN: "DOWN", pygame.K_LEFT: "LEFT", pygame.K_RIGHT: "RIGHT",
    pygame.K_z: "B", pygame.K_x: "A", pygame.K_c: "C",
    pygame.K_a: "Y", pygame.K_s: "X", pygame.K_d: "Z", pygame.K_q: "L", pygame.K_w: "R",
    pygame.K_RETURN: "START", pygame.K_RSHIFT: ("SELECT", "MODE"),
}
SPEEDS = [0.25, 0.5, 1, 2, 4, 8]


def pad_from_keys(pressed, buttons: list[str]) -> np.ndarray:
    pad = np.zeros(len(buttons), dtype=np.int8)
    for key, names in KEYMAP.items():
        if pressed[key]:
            for name in (names if isinstance(names, tuple) else (names,)):
                if name in buttons:
                    pad[buttons.index(name)] = 1
    return pad


def main(argv=None) -> float:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time (60 fps), 0 = uncapped")
    p.add_argument("--scale", type=float, default=None)
    p.add_argument("--frames", type=int, default=0, help="quit after N frames (for tests)")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    env = RetroMLGEnv(cfg, action_mode="buttons", frame_skip=1)
    env.reset()
    viewer = GridViewer(1, env.render().shape, f"RetroMLG manual: {cfg['game']}", scale=a.scale)
    speed, ret, show_vars, frame = a.speed, 0.0, True, 0
    try:
        while not viewer.closed:
            for ev in viewer.poll():
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_r:
                        env.reset()
                        ret = 0.0
                    elif ev.key == pygame.K_F1:
                        show_vars = not show_vars
                    elif ev.unicode in ("+", "="):
                        speed = next((s for s in SPEEDS if s > speed), speed) if speed else speed
                    elif ev.unicode == "-":
                        speed = next((s for s in reversed(SPEEDS) if s < speed), SPEEDS[0]) if speed else SPEEDS[-1]
                    elif ev.unicode == "0":
                        speed = 0
            if viewer.paused:
                viewer.show([env.render()], ["PAUSED"])
                viewer.tick(15)
                continue
            _, r, term, trunc, info = env.step(pad_from_keys(pygame.key.get_pressed(), env.buttons))
            ret += r
            frame += 1
            label = f"R {ret:.1f}"
            if show_vars:
                label += "  " + " ".join(f"{k}={v:g}" for k, v in info["vars"].items())
            if term or trunc:
                print(f"episode over ({'done rule' if term else 'time limit'}), return {ret:.1f}")
                env.reset()
                ret = 0.0
            viewer.show([env.render()], [label], status=f"speed {'max' if not speed else f'{speed}x'}")
            viewer.tick(speed * 60)
            if a.frames and frame >= a.frames:
                break
    finally:
        viewer.close()
        env.close()
    return ret


if __name__ == "__main__":
    main()
