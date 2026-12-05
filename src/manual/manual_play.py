"""Play a game yourself through the same env layer the agent uses (reward + RAM vars shown live).

    python -m src.manual.manual_play --config nes/SuperMarioBros-Nes

    python -m src.manual.manual_play --config nes/SuperMarioBros-Nes --state Level2-1 --inspect

Keys: arrows = D-pad, Z = B, X = A, C = C, A/S/D = Y/X/Z, Q/W = L/R,
      Enter = START, Right Shift = SELECT/MODE.
      SPACE pause, R reset, +/- speed, 0 uncapped, F1 toggle RAM vars, ESC quit.
      F5 save state (states/<game>/save-NN.state, usable with --state for training)
      F9 load the last state saved (or the start state)
      F2 RAM inspector panel (find addresses for the reward config, see src/manual/inspector.py)
      F11 or Alt+Enter fullscreen (ESC leaves it; ESC again quits)
      I show/hide the controller with the buttons you're pressing (--controller starts with it on)

--record-trace FILE records the game's memory while you play, for the reward finder (src/rewards/auto_find.py);
the launcher's "Find rewards for me" window uses it.
"""
from __future__ import annotations

import argparse

import numpy as np
import pygame

from src.config import load_config
from src.env.base_env import RetroMLGEnv
from src.env.states import next_save_path, write_state
from src.manual.inspector import PANEL_W, RamInspector
from src.manual.viewer import GridViewer

KEYMAP = {
    pygame.K_UP: "UP", pygame.K_DOWN: "DOWN", pygame.K_LEFT: "LEFT", pygame.K_RIGHT: "RIGHT",
    pygame.K_z: "B", pygame.K_x: "A", pygame.K_c: "C",
    pygame.K_a: "Y", pygame.K_s: "X", pygame.K_d: "Z", pygame.K_q: "L", pygame.K_w: "R",
    pygame.K_RETURN: "START", pygame.K_RSHIFT: ("SELECT", "MODE"),
}
SPEEDS = [0.25, 0.5, 1, 2, 4, 8]


def pad_from_keys(pressed, buttons: list[str], mods: int = 0) -> np.ndarray:
    pad = np.zeros(len(buttons), dtype=np.int8)
    for key, names in KEYMAP.items():
        if key == pygame.K_RETURN and mods & pygame.KMOD_ALT:
            continue  # Alt+Enter is the fullscreen key, not START
        if pressed[key]:
            for name in (names if isinstance(names, tuple) else (names,)):
                if name in buttons:
                    pad[buttons.index(name)] = 1
    return pad


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--speed", type=float, default=1.0, help="1 = real time (60 fps), 0 = uncapped")
    p.add_argument("--scale", type=float, default=None)
    p.add_argument("--frames", type=int, default=0, help="quit after N frames (for tests)")
    p.add_argument("--state", default=None,
                   help="start from this save state (name in states/<game>/, built-in name, or .state path)")
    p.add_argument("--fullscreen", action="store_true", help="start the live view fullscreen (F11 or Alt+Enter toggles, ESC leaves)")
    p.add_argument("--controller", action="store_true",
                   help="show the controller under the main screen with the buttons being pressed (I toggles)")
    p.add_argument("--inspect", action="store_true", help="open the RAM inspector panel (F2 toggles)")
    p.add_argument("--record-trace", default=None, help="record RAM while you play into this file (reward finder)")
    return p


def main(argv=None) -> float:
    a = build_parser().parse_args(argv)

    cfg = load_config(a.config)
    if a.state:
        cfg["state"] = a.state
    rec = None
    if a.record_trace:
        from src.rewards.auto_find import TraceRecorder, prepare_config
        cfg = prepare_config(cfg)  # same RAM view the reward finder will use
    env = RetroMLGEnv(cfg, action_mode="buttons", frame_skip=1)
    env.reset()
    if a.record_trace:
        rec = TraceRecorder(env.buttons)
        print("recording for the reward finder: score some points, move on, lose a life, then close the window")
    viewer = GridViewer(1, env.render().shape, f"RetroMLG manual: {cfg['game']}", scale=a.scale,
                        fullscreen=a.fullscreen, controller=a.controller)
    viewer.set_controller(cfg["console"], env.buttons)
    inspector = RamInspector(cfg, visible=a.inspect)
    speed, ret, show_vars, frame = a.speed, 0.0, True, 0
    last_save: bytes | None = None
    toast, toast_until = "", 0
    try:
        while not viewer.closed:
            viewer.set_panel(PANEL_W if inspector.visible else 0)
            viewer.keys_enabled = not inspector.typing
            for ev in viewer.poll():
                if inspector.handle(ev, env.ram()):
                    continue
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_F5:
                        last_save = env.save_state()
                        path = write_state(next_save_path(cfg["game"]), last_save)
                        toast, toast_until = f"saved state '{path.stem}'", frame + 120
                        print(f"saved state {path.stem} -> {path}")
                    elif ev.key == pygame.K_F9:
                        if last_save is None:
                            env.reset()
                        else:
                            env.load_state(last_save)
                        if rec is not None:
                            rec.mark()
                        ret = 0.0
                        toast, toast_until = "loaded last save" if last_save else "back to start", frame + 120
                    elif ev.key == pygame.K_r:
                        env.reset()
                        if rec is not None:
                            rec.mark()
                        ret = 0.0
                    elif ev.key == pygame.K_F1:
                        show_vars = not show_vars
                    elif ev.unicode in ("+", "="):
                        speed = next((s for s in SPEEDS if s > speed), speed) if speed else speed
                    elif ev.unicode == "-":
                        speed = next((s for s in reversed(SPEEDS) if s < speed), SPEEDS[0]) if speed else SPEEDS[-1]
                    elif ev.unicode == "0":
                        speed = 0
            panel = inspector.lines(env.ram()) if inspector.visible else None
            if viewer.paused or inspector.typing:
                viewer.show([env.render()], ["PAUSED"], panel=panel)
                viewer.tick(15)
                continue
            pad = pad_from_keys(pygame.key.get_pressed(), env.buttons, pygame.key.get_mods())
            _, r, term, trunc, info = env.step(pad)
            if rec is not None and not rec.full:
                rec.add(env.ram(), pad, env.backend.info())
                if rec.full:
                    toast, toast_until = "recording full: close the window to find rewards", frame + 600
            ret += r
            frame += 1
            label = f"R {ret:.1f}"
            if show_vars:
                label += "  " + " ".join(f"{k}={v:g}" for k, v in info["vars"].items())
            if frame < toast_until:
                label = f"{toast}   {label}"
            if term or trunc:
                print(f"episode over ({'done rule' if term else 'time limit'}), return {ret:.1f}")
                env.reset()
                if rec is not None:
                    from src.rewards.auto_find import GAME_OVER, RESTART
                    rec.mark(GAME_OVER if term else RESTART)
                ret = 0.0
            status = f"speed {'max' if not speed else f'{speed}x'}"
            if rec is not None:
                status = f"REC {len(rec) // 60}s  " + status
            viewer.show([env.render()], [label], status=status, panel=panel, pads=[pad])
            viewer.tick(speed * 60)
            if a.frames and frame >= a.frames:
                break
    finally:
        viewer.close()
        env.close()
        if rec is not None:
            if len(rec) >= 300:
                path = rec.trace().save(a.record_trace)
                print(f"recorded {len(rec) / 60:.0f} seconds of play for the reward finder -> {path}")
            else:
                print("played too briefly to record anything for the reward finder (under 5 seconds)")
    return ret


if __name__ == "__main__":
    main()
