"""Replay the best attempt against time-aligned ghosts in the leader's camera."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COLORS = [(255, 220, 88), (64, 245, 255), (255, 93, 162), (139, 255, 114), (175, 135, 255),
          (255, 161, 75), (93, 158, 255), (238, 248, 255), (53, 255, 173), (247, 118, 255)]


def overlay(frame, top, index, camera, hidden=(), trails=True, ends=None, live=False, focus=0, sprites=None):
    import pygame as pg
    h, w = frame.shape[:2]
    cx, cy = camera
    screen = pg.surfarray.make_surface(np.ascontiguousarray(frame.swapaxes(0, 1)))
    layer = pg.Surface((w, h), pg.SRCALPHA)
    if ends:
        peak = max(ends.values())
        for key, count in ends.items():
            x, y = (int(v)*12+6 for v in key.split(","))
            if -24 <= x-cx <= w+24 and -24 <= y-cy <= h+24:
                pg.draw.circle(layer, (255, 45, 68, int(45+140*count/peak)), (x-cx, y-cy), 13)
                pg.draw.circle(layer, (255, 184, 95, 190), (x-cx, y-cy), 3)
    for i, row in reversed(list(enumerate(top[:10]))):
        path = row["path"]
        if i in hidden or not path:
            continue
        color = COLORS[i]
        def point(p):
            return (max(-32768, min(32768, p[0]-cx)), max(-32768, min(32768, p[1]-cy)))
        if index >= len(path):
            if row["ended"] and not row["success"]:
                x, y = point(path[-1])
                for d in (-3, 3):
                    pg.draw.line(layer, (*color, 185), (x-3, y-d), (x+3, y+d), 2)
            continue
        x, y = point(path[index])
        if trails:
            pts = [point(p) for p in path[max(0, index-28):index+1]]
            for j, (a, b) in enumerate(zip(pts, pts[1:])):
                if abs(a[0]-b[0])+abs(a[1]-b[1]) < 60:
                    pg.draw.line(layer, (*color, 24+5*j), a, b, 2)
        if i != focus or live:
            patch = sprites.get((i, index)) if sprites else None
            if patch is not None:
                tile = pg.surfarray.make_surface(patch.swapaxes(0, 1))
                # Key out flat scenery when most border pixels agree. Keep textured areas translucent.
                edges = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
                bg = np.median(edges, axis=0).astype(np.uint8)
                if np.mean((edges == bg).all(axis=1)) > .55:
                    tile.set_colorkey(tuple(int(v) for v in bg))
                else:
                    tile.fill(tuple(c//7 for c in color), special_flags=pg.BLEND_RGB_ADD)
                tile.set_alpha(115)
                screen.blit(tile, (x-16, y-16))
                pg.draw.circle(layer, (*color, 210), (x, y-15), 2)
                continue
            pg.draw.circle(layer, (*color, 98), (x, y), 7)
            pg.draw.circle(layer, (*color, 226), (x, y), 7, 1)
            pg.draw.circle(layer, (*color, 240), (x, y), 2)
        else:
            pg.draw.circle(layer, (*color, 190), (x, y), 11, 1)
    screen.blit(layer, (0, 0))
    if not live and top[focus]["path"] and index < len(top[focus]["path"]):
        # Keep the primary player's center fully opaque in a crowd.
        px, py = top[focus]["path"][index][:2]
        rect = pg.Rect(px-cx-9, py-cy-9, 18, 18).clip(screen.get_rect())
        if rect.w and rect.h:
            pixels = pg.surfarray.pixels3d(screen)
            pixels[rect.left:rect.right, rect.top:rect.bottom] = frame[rect.top:rect.bottom, rect.left:rect.right].swapaxes(0, 1)
            del pixels
    return pg.surfarray.array3d(screen).swapaxes(0, 1)


def load_sprites(env, top, mapping, window, font):
    """Decode the player region once per saved action. Cap memory at roughly 72 MiB."""
    import pygame as pg
    from src.env.ghosts import position
    cache = {}
    total = sum(len(r["path"]) for r in top)
    if total > 24000:
        return {}
    for i, row in enumerate(top):
        env.reset(seed=0)
        for j, (a, xy) in enumerate(zip(row["actions"], row["path"])):
            if j % 60 == 0:
                for event in pg.event.get():
                    if event.type == pg.QUIT or event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE:
                        return None
                window.fill((17, 15, 37))
                window.blit(font.render(f"Preparing ghost images    /    {i+1} of {len(top)}    /    Esc closes",
                                        True, COLORS[0]), (24, 32))
                pg.display.flip()
            _, _, done, trunc, info = env.step(a)
            if tuple(xy) != position(mapping, info["vars"]):
                break
            x, y, cx, cy = xy
            x, y = x-cx, y-cy
            frame = env.render()
            if 16 <= x <= frame.shape[1]-16 and 16 <= y <= frame.shape[0]-16:
                cache[i, j] = frame[y-16:y+16, x-16:x+16].copy()
            if done or trunc:
                break
    return cache


def replay(file, limit=0):
    import pygame as pg
    from src.env.base_env import RetroMLGEnv
    from src.env.ghosts import position
    data = json.loads(file.read_text(encoding="utf8"))
    cfg, top = data["cfg"], data["top"]
    state = cfg.get("state")
    if state and state.endswith(".state"):
        local = file.parent.parent / "states" / Path(state).name
        if local.is_file():
            cfg["state"] = str(local)
    env = RetroMLGEnv(cfg)
    pg.init()
    try:
        pg.display.set_caption("RetroMLG   /   Ghost View")
        window = pg.display.set_mode((1000, 660), pg.RESIZABLE)
        font = pg.font.Font(None, 22)
        head = pg.font.Font(None, 30)
        clock = pg.time.Clock()
        leader, cursor, target, drawn = 0, -1, 0, 0
        hidden = set()
        sprites = None
        images = bool(top[0]["path"])
        trails, heat, paused, drift = True, False, False, False
        speed = 1.
        timeline = pg.Rect(0, 0, 1, 1)
        while True:
            if images and sprites is None:
                sprites = load_sprites(env, top, cfg["tracking"], window, font)
                if sprites is None:
                    return
                cursor = -1
            for ev in pg.event.get():
                if ev.type == pg.QUIT or (ev.type == pg.KEYDOWN and ev.key == pg.K_ESCAPE):
                    return
                if ev.type == pg.KEYDOWN:
                    if ev.key == pg.K_SPACE:
                        paused = not paused
                    if ev.key in (pg.K_LEFT, pg.K_RIGHT):
                        paused = True
                        target += 1 if ev.key == pg.K_RIGHT else -1
                    if ev.key == pg.K_r:
                        target, paused = 0, False
                    if ev.key == pg.K_s:
                        images = not images and bool(top[leader]["path"])
                    if ev.key == pg.K_t:
                        trails = not trails
                    if ev.key == pg.K_m:
                        heat = not heat
                    if ev.key == pg.K_TAB:
                        leader = (leader+1) % len(top)
                        cursor, target = -1, 0
                        hidden.discard(leader)
                    if ev.key in (pg.K_UP, pg.K_DOWN):
                        speed = min(4., max(.25, speed * (2 if ev.key == pg.K_UP else .5)))
                    if pg.K_0 <= ev.key <= pg.K_9:
                        i = (ev.key - pg.K_1) % 10
                        if i != leader:
                            hidden.symmetric_difference_update({i})
                if (ev.type == pg.MOUSEBUTTONDOWN and ev.button == 1 or
                    ev.type == pg.MOUSEMOTION and ev.buttons[0]) and timeline.inflate(0, 22).collidepoint(ev.pos):
                    target = int((ev.pos[0]-timeline.x)/timeline.w * len(top[leader]["actions"]))
                    paused = True

            row = top[leader]
            n = len(row["actions"])
            target = min(n-1, max(0, target))
            if cursor < 0 or target < cursor:
                env.reset(seed=0)
                cursor, drift = -1, False
            for _ in range(min(100, target-cursor)):
                cursor += 1
                _, _, done, trunc, info = env.step(row["actions"][cursor])
                if row["path"] and tuple(row["path"][cursor]) != position(cfg["tracking"], info["vars"]):
                    drift = True
                if (done or trunc) and cursor < n-1:
                    drift, paused, target = True, True, cursor
                    break
            frame = env.render()
            if row["path"] and not drift:
                camera = row["path"][cursor][2:]
                # Keep rank colors stable when changing focus.
                frame = overlay(frame, top, cursor, camera, hidden, trails,
                                data["ends"] if heat else None, focus=leader, sprites=sprites if images else None)
            width, height = window.get_size()
            window.fill((17, 15, 37))
            def label(x, y, text, color=(216, 218, 247), title=False):
                window.blit((head if title else font).render(text, True, color), (x, y))
            label(20, 14, f"Ghost View    /    #{leader+1}    /    {data['count']} attempts", COLORS[0], True)
            w, h = max(1, width-265), max(1, height-165)
            scale = min(w/frame.shape[1], h/frame.shape[0])
            size = (max(1, round(frame.shape[1]*scale)), max(1, round(frame.shape[0]*scale)))
            surf = pg.surfarray.make_surface(np.ascontiguousarray(frame.swapaxes(0, 1)))
            window.blit(pg.transform.scale(surf, size), (18+(w-size[0])//2, 51+(h-size[1])//2))
            label(width-220, 55, "RANK     POINTS     TIME")
            for i, item in enumerate(top):
                secs = len(item["actions"])*cfg["frame_skip"]/60
                color = COLORS[i] if i not in hidden else (100, 94, 113)
                label(width-220, 85+i*30, f"{'>' if i==leader else '  '} {i+1:2}", color)
                label(width-151, 85+i*30, f"{item['score']:.2f}", color)
                label(width-78, 85+i*30, f"{secs:.1f}s", color)
            msg = ("Replay diverged. Overlay hidden." if drift else
                   "No coordinates. Use Smart Scan before training." if not row["path"] else
                   f"Trails {'on' if trails else 'off'}   /   Failure heatmap {'on' if heat else 'off'}")
            label(20, height-104, msg)
            label(width-280, height-104, f"{'Paused' if paused else 'Playing'}   {speed:g}x     {cursor+1} / {n}")
            timeline = pg.Rect(20, height-74, max(1, width-40), 6)
            pg.draw.rect(window, (61, 55, 98), timeline)
            pg.draw.rect(window, (77, 225, 219), (*timeline.topleft, round(timeline.w*(cursor+1)/n), 6))
            label(20, height-55, "Space  pause     Left / Right  step     Up / Down  speed     R  restart     Tab  next player     1-9 / 0  toggle ranks")
            label(20, height-31, "S  images / markers     T  trails     M  failure heatmap     Drag timeline to seek     Esc  close")
            pg.display.flip()
            drawn += 1
            if limit and drawn >= limit:
                return
            if cursor == n-1:
                paused = True
            elif not paused and cursor == target:
                target += 1
            clock.tick(60 if paused or target > cursor+1 else max(1, round(60*speed/cfg["frame_skip"])))
    finally:
        env.close()
        pg.display.quit()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--frames", type=int, default=0)
    args = p.parse_args(argv)
    replay(args.file, args.frames)
