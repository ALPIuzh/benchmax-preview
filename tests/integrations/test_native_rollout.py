"""Tests that compiled training needs only native timesteps, not PGX state or player order."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("optax")
import jax.numpy as jnp

from benchmax.core import Game, TimeStep
from benchmax.training.ppo import PPOConfig
from benchmax.training.ppo_jax import PPO, inputs


class MatchingPennies(Game):
    def __init__(self):
        super().__init__(name="native_matching_pennies", players=(2, 7),
                         observation_spaces={p: (1,) for p in (2, 7)},
                         action_spaces={p: (10, 20) for p in (2, 7)},
                         is_fully_observable=True, is_simultaneous=True, state_space=(3,))

    def new_env(self, batch_size=1):
        raise NotImplementedError("This fixture has only the native execution interface")

    def reset_native(self, keys):
        turns = jnp.zeros(keys.shape[0], dtype=jnp.int32)
        state = {"turns": turns, "time_limit": jnp.arange(keys.shape[0]) % 2 == 0}
        return state, self.snapshot(state, jnp.zeros_like(turns, dtype=jnp.float32))

    def step_native(self, state, actions, keys, active):
        state = {**state, "turns": state["turns"] + active.astype(jnp.int32)}
        reward = jnp.where(active, jnp.where(actions[2] == actions[7], 1., -1.), 0.)
        return state, self.snapshot(state, reward)

    def state_native(self, state):
        return jnp.stack((state["turns"], state["time_limit"], state["turns"] + 10), axis=-1)

    def snapshot(self, state, reward):
        done = state["turns"] == 2
        terminal = done & ~state["time_limit"]
        active = {p: ~terminal for p in self.players}
        observations = {p: jnp.where(terminal, 0, state["turns"])[:, None] for p in self.players}
        masks = {p: jnp.broadcast_to(active[p][:, None], (len(terminal), 2)) for p in self.players}
        return TimeStep(observations, {2: reward, 7: -reward}, active, masks,
                        terminal, done & state["time_limit"], {})


@pytest.mark.parametrize("centralized", [False, True])
def test_native_rollout_handles_simultaneous_actions_and_bootstraps_before_reset(centralized, monkeypatch):
    game = MatchingPennies()
    if not centralized:
        monkeypatch.setattr(game, "state_native", lambda state: pytest.fail("IPPO requested centralized state"))
    learner = PPO(PPOConfig(envs=4, steps=4, width=8, minibatch=8, epochs=1), game, centralized_critic=centralized)
    runner = learner.initialize(7)
    assert runner[0]["actor"]["params"]["Dense_0"]["kernel"].shape[1] == 2
    assert runner[0]["critic"]["params"]["Dense_0"]["kernel"].shape[1] == (3 if centralized else 2)
    state, _, batch = learner.collect(runner[0], runner[2], runner[3])
    expected = np.where(np.asarray(batch["action"][:, 0]) == np.asarray(batch["action"][:, 1]), 1., -1.)
    np.testing.assert_array_equal(batch["reward"][:, 0], expected)
    np.testing.assert_array_equal(batch["reward"][:, 1], -expected)
    np.testing.assert_array_equal(batch["done"], np.broadcast_to([[False], [True], [False], [True]], (4, 4)))
    assert np.asarray(batch["truncated"])[1::2, ::2].all()
    assert np.asarray(batch["terminated"])[1::2, 1::2].all()
    np.testing.assert_array_equal(state[0]["turns"], 0)

    # Bootstrap from turn 2, not from turn 0 after the automatic reset.
    final_state = {"turns": jnp.full(4, 2), "time_limit": jnp.ones(4, dtype=bool)}
    if centralized:
        encoded = jnp.broadcast_to(game.state_native(final_state), (2, 4, 3)).astype(jnp.float32)
    else:
        encoded, _ = inputs(game.snapshot(final_state, jnp.zeros(4)), game.players)
    expected_value = jax.vmap(learner.critic.apply)(runner[0]["critic"], encoded)[..., 0]
    np.testing.assert_allclose(batch["truncated_value"][1, :, ::2], expected_value[:, ::2], atol=1e-6)
    learner.update(runner)[1].block_until_ready()
    with jax.transfer_guard("disallow"):
        updated, loss = learner.update(runner)
        jax.block_until_ready((updated, loss))
    assert np.isfinite(float(loss))
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(runner[0]), jax.tree.leaves(updated[0])))
