"""Curiosity / novelty fallback reward (RND) for games without a reward config.

Planned (post milestone 1): Random Network Distillation as a gymnasium/VecEnv
wrapper that adds `beta * ||f(obs) - f_hat(obs)||^2` to the extrinsic reward.
Use it by setting `"reward": {"curiosity": true}` in a config once implemented.
"""
from __future__ import annotations


class RNDReward:
    def __init__(self, *args, **kwargs):
        raise NotImplementedError("RND curiosity reward is not implemented yet (planned after milestone 1)")
