"""Batched policy sampling over the ordinary environment interface."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import closing
from random import Random

import numpy as np

from benchmax.arrays import sample_categorical, to_numpy
from benchmax.core import Game, TimeStep
from benchmax.policy import PolicyProfile, PolicyProfileLike, _as_policy_profile
from benchmax.seeding import derive_seed, python_generator, validate_seed
from benchmax.types import Player


def sample_actions(
    game: Game,
    profile: PolicyProfileLike,
    step: TimeStep,
    rngs: Sequence[Random],
    *,
    players: Sequence[Player] | None = None,
    mask: np.ndarray | None = None,
) -> dict[Player, np.ndarray]:
    """Sample one action per row, querying the policy only for players who act in selected rows."""
    profile = _as_policy_profile(profile)
    actions = {player: np.zeros(step.batch_size, dtype=int) for player in game.players}
    for player in game.players if players is None else players:
        active = step.players_to_act[player]
        if mask is not None:
            active = active & mask
        rows = np.flatnonzero(active)
        if not len(rows):
            continue
        space = game.action_spaces[player]
        observations = step.observations[player][rows].astype(float, copy=False)
        legal = step.legal_action_masks[player][rows]
        probabilities = profile(player, observations, space, legal)
        columns = to_numpy(sample_categorical(probabilities, [rngs[i].random() for i in rows]))
        actions[player][rows] = np.asarray(space)[columns]
    return actions


def rollout(
    game: Game, policy_profile: PolicyProfileLike, *, episodes: int = 1, seed: int, batch_size: int = 32,
    max_steps: int | Sequence[int] | np.ndarray | None = None, collect_data: bool = False,
    require_complete: bool = False
) -> tuple[np.ndarray, dict[Player, dict[str, np.ndarray]]]:
    """Shared implementation of Game.rollout, collecting decision arrays only on request."""
    seed = validate_seed(seed)
    for name, value, minimum in (("episodes", episodes, 0), ("batch_size", batch_size, 1)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")

        if value < minimum:
            raise ValueError(f"{name} must be at least {minimum}")

    limits = np.asarray(game.max_episode_steps if max_steps is None else max_steps, dtype=object)
    if limits.ndim > 1 or (limits.ndim == 1 and limits.shape != (episodes,)):
        raise ValueError("max_steps must be a scalar or a one-dimensional array of length episodes")

    for limit in limits.flat:
        if not isinstance(limit, (int, np.integer)) or isinstance(limit, (bool, np.bool_)):
            raise TypeError("max_steps must contain integers")

        if limit < 1:
            raise ValueError("max_steps must be positive")

    limits = np.broadcast_to(limits, (episodes,))

    profile = _as_policy_profile(policy_profile)
    returns = np.zeros((episodes, len(game.players)))
    collected = {
        player: {
            "observations": [np.empty((0, *game.observation_spaces[player]), dtype=float)],
            "legal_action_mask": [np.empty((0, len(game.action_spaces[player])), dtype=bool)],
            "actions": [], "episode_ids": [], "step_ids": [],
        }
        for player in game.players if collect_data
    }
    for start in range(0, episodes, batch_size):
        stop = min(start + batch_size, episodes)
        indices = range(start, stop)
        with closing(game.new_env(batch_size=len(indices))) as env:
            step = env.reset(seed=[derive_seed(seed, "env", i) for i in indices])
            rngs = [python_generator(derive_seed(seed, "actions", i)) for i in indices]
            horizons = limits[start:stop]
            for t in range(max(horizons)):
                active = (t < horizons) & ~(step.terminated | step.truncated)
                if not active.any():
                    break

                actions = sample_actions(game, profile, step, rngs, mask=active)
                for player, data in collected.items():
                    acting = np.flatnonzero(active & step.players_to_act[player])
                    if not len(acting):
                        continue

                    # Indexing with `acting` copies the arrays, so the next step cannot overwrite them.
                    data["observations"].append(step.observations[player][acting])
                    data["actions"].extend(actions[player][acting])
                    data["legal_action_mask"].append(step.legal_action_masks[player][acting])
                    data["episode_ids"].extend(start + acting)
                    data["step_ids"].extend([t] * len(acting))

                step = env.step(actions, mask=active)
                returns[start:stop] += np.stack([step.rewards[p] for p in game.players], axis=-1)

            if require_complete and (not step.terminated.all() or step.truncated.any()):
                raise ValueError(
                    "rollout requires complete episodes to terminate within max_episode_steps; "
                    "environment truncated or max_steps reached"
                )

    datasets = {}
    for player, data in collected.items():
        datasets[player] = {
            "observations": np.concatenate(data["observations"]),
            "actions": np.asarray(data["actions"], dtype=int),
            "legal_action_mask": np.concatenate(data["legal_action_mask"]),
            "episode_ids": np.asarray(data["episode_ids"], dtype=int),
            "step_ids": np.asarray(data["step_ids"], dtype=int),
        }
    return returns, datasets


def episode_returns(game: Game, profile: PolicyProfile, *, episodes: int, seed: int, batch_size: int) -> np.ndarray:
    """Sample complete, undiscounted returns without collecting decision arrays."""
    returns, _ = rollout(game, profile, episodes=episodes, seed=seed, batch_size=batch_size, require_complete=True)
    return returns
