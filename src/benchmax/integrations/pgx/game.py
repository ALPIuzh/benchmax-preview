"""Native PGX games behind the batched interface, with an explicit host boundary.

``init`` and ``advance`` are pure batched JAX functions, suitable for a compiled
rollout. ``GameInstance`` converts their results to NumPy for existing consumers.
Observations, actions, random seat assignments and rules are PGX's own: a PGX
entry is not an encoding-compatible alias for an OpenSpiel entry. No exact tree
is inferred. The registered configurations declare whether each game is zero-sum
and which evaluator it uses. Centralized state concatenates all players'
observations, as in the OpenSpiel adapter, and is not PGX's private engine state.
"""

from dataclasses import replace
from functools import cached_property, partial

import jax
import jax.numpy as jnp
import numpy as np
import pgx

from benchmax.core import Game, GameInstance, TimeStep
from benchmax.seeding import _row_seeds
from benchmax.utils.backends.jax import select_rows


@partial(jax.jit, static_argnames=("players", "include_truncated"))
def time_step(state, players, *, include_truncated=False):
    """Expose native PGX state through the common numerical timestep fields.

    Diagnostics stay outside compiled rollouts; the host adapter supplies info.
    """
    done = state.terminated | (state.truncated & ~jnp.asarray(include_truncated))
    active = {p: (state.current_player == p) & ~done for p in range(players)}
    shape = (state.terminated.shape[0],) + (1,) * (state.observation.ndim - 1)
    return TimeStep({p: jnp.where(active[p].reshape(shape), state.observation, 0) for p in active},
                    {p: state.rewards[:, p] for p in active}, active,
                    {p: state.legal_action_mask & active[p][:, None] for p in active},
                    state.terminated, state.truncated, {})



class PGXGame(Game):
    """Any game from ``pgx.available_envs()``, preserving its native encoding."""

    provenance = "pgx"

    def __init__(self, *, pgx_name: str, is_fully_observable: bool, name=None, evaluator=None,
                 max_episode_steps=1000, description="", is_zero_sum=False):
        if not isinstance(is_fully_observable, bool):
            raise TypeError("PGX is_fully_observable must be configured as true or false")

        if jax.config.x64_enabled:
            raise ValueError("PGX requires JAX_ENABLE_X64=false")
        if pgx_name not in pgx.available_envs():
            raise ValueError(f"PGX has no game named {pgx_name!r}")

        if not isinstance(is_zero_sum, bool):
            raise TypeError("PGX is_zero_sum must be configured as true or false")

        self.is_zero_sum = is_zero_sum
        self.pgx_name = pgx_name
        self.native = pgx.make(pgx_name)
        players = tuple(range(self.native.num_players))
        if is_zero_sum and len(players) != 2:
            raise ValueError("PGX zero-sum evaluation requires exactly two players")

        shape = self.native.observation_shape
        super().__init__(name=name or pgx_name, players=players, observation_spaces={p: shape for p in players},
                         action_spaces={p: tuple(range(self.native.num_actions)) for p in players},
                         is_fully_observable=is_fully_observable, is_simultaneous=False,
                         state_space=(len(players) * int(np.prod(shape)),), max_episode_steps=max_episode_steps,
                         description=description, evaluator=evaluator)

    @cached_property
    def init(self):
        return jax.jit(jax.vmap(self.native.init))

    @cached_property
    def advance(self):
        def step(state, action, key, enabled):
            following = jax.lax.cond(enabled, lambda: self.native.step(state, action, key),
                                     lambda: state.replace(rewards=jnp.zeros_like(state.rewards)))
            # PGX 2.6 counts steps in State; keep the time limit in the native transition.
            timeout = enabled & ~following.terminated & (following._step_count >= self.max_episode_steps)
            return following.replace(truncated=following.truncated | timeout)
        return jax.jit(jax.vmap(step))

    def reset_native(self, keys):
        state = self.init(keys)
        return state, time_step(state, len(self.players), include_truncated=True)

    def step_native(self, state, actions, keys, active):
        columns = jnp.stack([actions[p] for p in self.players])
        chosen = columns[state.current_player, jnp.arange(state.current_player.shape[0])]
        state = self.advance(state, chosen, keys, active)
        return state, time_step(state, len(self.players), include_truncated=True)

    @cached_property
    def observe_all(self):
        return jax.jit(jax.vmap(lambda state: jnp.stack([
            self.native.observe(state, p) for p in self.players]).reshape(-1)))

    def state_native(self, state):
        return self.observe_all(state)

    def __getstate__(self):
        # BenchMARL serializes its task. Compiled functions are process-local;
        # reconstruct them lazily from the native game in the receiving process.
        return {k: v for k, v in self.__dict__.items() if k not in {"init", "advance", "observe_all"}}

    def new_env(self, batch_size=1):
        return _Instance(self, batch_size)


class _Instance(GameInstance):
    def __init__(self, game, batch_size):
        super().__init__(game, batch_size)
        self.native = None
        self._keys = None

    def _draw_keys(self, rows):
        keys = jax.vmap(jax.random.split)(self._keys)
        self._keys = select_rows(jnp.asarray(rows), keys[:, 0], self._keys)
        return keys[:, 1]

    def reset(self, seed=None, *, mask=None):
        rows = self._row_mask(mask)
        if self.native is None and not rows.all():
            raise ValueError("the first reset must initialize every row")

        if seed is not None:
            seeds = np.asarray(_row_seeds(seed, "pgx", self.batch_size), dtype=np.uint32)
            keys = jax.vmap(jax.random.key)(jnp.asarray(seeds))
            self._keys = keys if self._keys is None else select_rows(jnp.asarray(rows), keys, self._keys)

        if self._keys is None:
            raise RuntimeError("the first reset requires an explicit seed")

        fresh = self.game.init(self._draw_keys(rows))
        self.native = fresh if self.native is None else select_rows(jnp.asarray(rows), fresh, self.native)
        return self._snapshot(np.zeros((self.batch_size, len(self.game.players)), dtype=np.float32))

    def step(self, actions, *, mask=None):
        if self.native is None:
            raise RuntimeError("reset must be called before step")
        rows = self._row_mask(mask)
        columns = self._action_batches(actions)
        actor, done, legal = jax.device_get((self.native.current_player,
            self.native.terminated | self.native.truncated, self.native.legal_action_mask))
        chosen = np.stack([columns[p] for p in self.game.players], axis=1)[np.arange(self.batch_size), actor]
        if np.any(rows & done):
            raise RuntimeError("cannot step a completed row; reset it first")

        selected = chosen[rows]
        if np.any((selected < 0) | (selected >= legal.shape[1])) or not legal[rows, selected].all():
            raise ValueError("selected rows require legal actions")

        self.native = self.game.advance(self.native, jnp.asarray(chosen, dtype=jnp.int32), self._draw_keys(rows),
                                        jnp.asarray(rows))
        return self._snapshot(np.asarray(self.native.rewards))

    def state(self):
        if self.native is None:
            raise RuntimeError("reset must be called before state")
        return np.asarray(self.game.observe_all(self.native), dtype=float)

    def _snapshot(self, rewards):
        # The critic bootstraps the value at a time limit from the final observation, so a cutoff must keep it.
        snapshot = jax.device_get(time_step(self.native, len(self.game.players), include_truncated=True))
        return replace(snapshot, observations={p: np.asarray(v, dtype=float) for p, v in snapshot.observations.items()},
                       rewards={p: rewards[:, p] for p in self.game.players},
                       info={})
