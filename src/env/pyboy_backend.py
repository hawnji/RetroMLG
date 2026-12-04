"""PyBoy Game Boy backend (planned). Will implement the same Backend interface as RetroBackend."""
from __future__ import annotations

from .base_env import Backend


class PyBoyBackend(Backend):
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("PyBoy backend is planned; use backend='retro' for now")
