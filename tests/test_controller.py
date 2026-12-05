"""Controller overlay (I key, --controller): console layouts, action decoding, layout under the big screen."""
import numpy as np
import pygame
import pytest

from src.env.base_env import RetroMLGEnv
from src.manual.controller import LAYOUTS, ControllerPad, action_pads, layout_for, palette
from src.manual.viewer import VIEWS, GridViewer

NES = ["B", "_1", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A"]
GENESIS = ["B", "A", "MODE", "START", "UP", "DOWN", "LEFT", "RIGHT", "C", "Y", "X", "Z"]


def key(k):
    return pygame.event.Event(pygame.KEYDOWN, key=k, mod=0, unicode="")


def test_layouts():
    assert layout_for("nes", NES) is LAYOUTS["nes"]
    assert layout_for("genesis", GENESIS) is LAYOUTS["genesis"]
    # unknown console: generic pad from its own buttons
    lay = layout_for("atari2600", ["BUTTON", "SELECT", "RESET", "UP", "DOWN", "LEFT", "RIGHT"])
    names = {c[1] for c in lay["controls"] if c[0] != "dpad"}
    assert names == {"BUTTON", "SELECT", "RESET"} and lay["controls"][0][0] == "dpad"
    # console says NES but the buttons are something else entirely: still generic
    assert layout_for("nes", ["FIRE"]) is not LAYOUTS["nes"]


def test_action_pads():
    combos = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 1]], np.int8)
    pads = action_pads(np.array([2, 0]), combos, 2)
    assert [p.tolist() for p in pads] == [[1, 0, 1], [0, 0, 0]]
    pads = action_pads(np.array([[2], [1]]), combos, 2)  # SB3 sometimes keeps a trailing axis
    assert [p.tolist() for p in pads] == [[1, 0, 1], [1, 0, 0]]
    raw = action_pads(np.array([[1, 0, 1]]), None, 1)  # raw buttons (MultiBinary)
    assert raw[0].tolist() == [1, 0, 1]


def test_pressed_button_lights_up():
    pygame.init()
    pad = ControllerPad("nes", NES, theme="arcade")
    size = (520, 220)
    idle = pygame.surfarray.array3d(pad.render(size, frozenset()))
    lit = pygame.surfarray.array3d(pad.render(size, pad.pressed_names(np.array([b == "A" for b in NES]))))
    accent = np.array(palette("arcade")["pressed"])
    near = lambda a: (np.abs(a.astype(int) - accent).sum(-1) < 30)  # noqa: E731
    assert near(lit).sum() > near(idle).sum() + 200
    # A is on the right: the newly lit pixels are there, not on the D-pad
    xs = np.nonzero(near(lit) & ~near(idle))[0]
    assert xs.min() > size[0] * 0.7


def test_env_button_table(free_cfg):
    env = RetroMLGEnv(free_cfg)
    buttons, table = env.button_table()
    assert buttons == env.buttons and len(table) == env.action_space.n
    assert env.to_buttons(1).tolist() == table[1]
    env.close()
    env = RetroMLGEnv(free_cfg, action_mode="buttons")
    assert env.button_table()[1] is None
    env.close()


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("fullscreen", [False, True])
def test_viewer_strip_under_big_screen(view, fullscreen):
    n = 4
    v = GridViewer(n, (224, 320, 3), view=view, fullscreen=fullscreen, controller=True)
    v.set_controller("genesis", GENESIS)
    frames = [np.full((224, 320, 3), 40, np.uint8) for _ in range(n)]
    pads = [np.zeros(len(GENESIS), np.int8) for _ in range(n)]
    pads[2][GENESIS.index("C")] = 1
    v.show(frames, focus=2, pads=pads)
    x, y, w, h = v.pad_rect
    cw, ch = v.screen.get_size()
    assert y + h <= ch and x + w <= cw and h >= 80
    # never over the games
    assert all(cy + cell_h <= y for _, cy, _, cell_h in v.cells)
    if view != "grid":
        assert (x, w) == (v.cells[0][0], v.cells[0][2])  # right under the big screen
    tile_h = v.cells[0][3]
    pygame.event.post(key(pygame.K_i))
    v.poll()
    assert not v.show_pad and v.pad_rect is None
    assert v.cells[0][3] >= tile_h  # the games get the room back
    v.show([], status="paused")
    pygame.event.post(key(pygame.K_i))
    v.poll()
    assert v.show_pad and v.pad_rect
    v.close()


def test_no_controller_without_buttons():
    v = GridViewer(1, (224, 320, 3), controller=True)  # caller never said which console
    v.show([np.zeros((224, 320, 3), np.uint8)])
    assert v.pad_rect is None
    pygame.event.post(key(pygame.K_i))
    v.poll()
    v.close()
