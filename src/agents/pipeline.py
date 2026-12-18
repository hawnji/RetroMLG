"""Bounded PPO overlap with a frozen CPU actor. The main thread owns SDL and the emulators."""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, wait

import torch
from stable_baselines3.common.logger import Logger

from src.agents.masked_buffer import MaskedRolloutBuffer


def learn(model, steps, callbacks, reset, mode, watch=None):
    """Standard delegates to SB3. Smooth waits with display playback. Continuous overlaps one rollout."""
    if mode == "standard":
        return model.learn(steps, callback=callbacks, reset_num_timesteps=reset)

    overlap = mode == "continuous"
    actor = copy.copy(model) if overlap else model
    if overlap:
        # No shared parameters, dropout/batchnorm state, logger or writable batch between threads.
        actor.policy = copy.deepcopy(model.policy).cpu()
        actor.device = torch.device("cpu")
        model.set_logger(Logger(None, []))
        spare = MaskedRolloutBuffer(model.n_steps, model.observation_space, model.action_space,
                                    device=model.device, gamma=model.gamma, gae_lambda=model.gae_lambda,
                                    n_envs=model.n_envs, **model.rollout_buffer_kwargs)
    target, callback = actor._setup_learn(steps, callbacks, reset, "PPO", False)
    callback.on_training_start(locals(), globals())
    task = None
    batches = 0

    def update():
        model.train()
        if model.device.type == "cuda":
            torch.cuda.synchronize(model.device)

    def finish():
        nonlocal task
        if task is None:
            return
        if watch:
            while not task.done() and not watch.viewer.closed:
                watch.play_back()
                wait([task], timeout=.005)
        completed, task = task, None
        completed.result()
        if overlap:
            # Publish only between rollouts. Checkpoints include the matching optimizer and policy.
            actor.policy.load_state_dict(model.policy.state_dict())
            actor.policy.optimizer.load_state_dict(copy.deepcopy(model.policy.optimizer.state_dict()))
            actor._n_updates = model._n_updates
            for key, value in model.logger.name_to_value.items():
                actor.logger.record(key, value)
            model.logger.dump()
        if watch:
            watch.learning = None

    for cb in getattr(callback, "callbacks", ()):
        if hasattr(cb, "wait_for_update"):
            cb.wait_for_update = finish

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="PPO") as pool:
        try:
            while actor.num_timesteps < target:
                complete = actor.collect_rollouts(actor.env, callback, actor.rollout_buffer, actor.n_steps)
                finish()  # at most one update behind, including if the learner is slower
                if not complete:
                    break
                batches += 1
                actor._update_current_progress_remaining(actor.num_timesteps, target)
                actor.dump_logs(batches)
                if overlap:
                    model._current_progress_remaining = actor._current_progress_remaining
                    model.rollout_buffer, actor.rollout_buffer = actor.rollout_buffer, spare
                    spare = model.rollout_buffer
                task = pool.submit(update)
                if watch:
                    watch.learning = task
                if not overlap:
                    finish()
        finally:
            finish()
            if overlap:
                model.num_timesteps = actor.num_timesteps
                model.set_logger(actor.logger)
            callback.on_training_end()
    return model
