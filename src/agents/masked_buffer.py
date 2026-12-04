"""PPO rollout buffer that can leave transitions out of training.

In sync reset mode, finished instances sit frozen until the rest finish. Their no-op steps still fill
rollout slots (SB3 steps every env every time), so `FrozenMaskCallback` marks them and
`MaskedRolloutBuffer` drops them from every minibatch. GAE is unaffected: each frozen stretch starts
right after a done, where the return computation already cuts.
With no frozen steps (continuous mode) this behaves exactly like SB3's RolloutBuffer.
"""
from __future__ import annotations

import numpy as np
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback


class MaskedRolloutBuffer(RolloutBuffer):
    def reset(self) -> None:
        super().reset()
        self.valid = np.ones((self.buffer_size, self.n_envs), dtype=bool)
        self.pending_valid = None

    def add(self, *args, **kwargs) -> None:
        if self.pending_valid is not None:
            self.valid[self.pos] = self.pending_valid
            self.pending_valid = None
        super().add(*args, **kwargs)

    def get(self, batch_size=None):
        assert self.full, ""
        if not self.generator_ready:
            # Prepare tensors once, exactly as the parent does.
            for name in ("observations", "actions", "values", "log_probs", "advantages", "returns"):
                self.__dict__[name] = self.swap_and_flatten(self.__dict__[name])
            self.generator_ready = True
        flat_valid = self.valid.swapaxes(0, 1).reshape(-1)  # same order as swap_and_flatten
        idx = np.random.permutation(np.flatnonzero(flat_valid))
        if batch_size is None:
            batch_size = len(idx)
        for start in range(0, len(idx), max(1, batch_size)):
            yield self._get_samples(idx[start: start + batch_size])

    @property
    def valid_fraction(self) -> float:
        return float(self.valid.mean())


class FrozenMaskCallback(BaseCallback):
    """Tells the buffer which envs' steps were no-ops. Runs before SB3 adds the step to the buffer."""

    def _on_step(self) -> bool:
        buf = self.model.rollout_buffer
        if isinstance(buf, MaskedRolloutBuffer):
            buf.pending_valid = np.array([not info.get("frozen", False) for info in self.locals["infos"]])
        return True

    def _on_rollout_end(self) -> None:
        buf = self.model.rollout_buffer
        if isinstance(buf, MaskedRolloutBuffer):
            self.logger.record("rollout/trained_fraction", buf.valid_fraction)
