"""Compiled inference preserves snapshot values and the public policy contract."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
pytest.importorskip("flax")

from benchmax import load_game
from benchmax.arrays import masked_log_probs
from benchmax.execution.artifacts.interface import _PolicyInterface
from benchmax.policy import InvalidPolicyError
from benchmax.policy_jax import MLP, JAXPolicy
from benchmax.training._inputs import _encode_actor_inputs


def make_policy(interface, seed=0, width=8):
    features = int(np.prod(interface.players[0][1])) + 1
    model = MLP(width, len(interface.players[0][2]))
    keys = jax.random.split(jax.random.PRNGKey(seed), len(interface.players))
    params = jax.vmap(model.init)(keys, jnp.zeros((len(keys), features)))
    return JAXPolicy(params, interface, width)


def original_inference(policy, player, observations, mask):
    index = policy.players[player][0]
    observation, mask = jnp.asarray(observations), jnp.asarray(mask)
    encoded, safe_mask = _encode_actor_inputs(observation, jnp.any(mask, axis=-1), mask)
    params = jax.tree.map(lambda x: x[index], policy.params)
    logits = policy.model.apply(params, encoded)
    return jnp.where(mask, jnp.exp(masked_log_probs(logits, safe_mask)), 0)


@pytest.fixture
def policy():
    return make_policy(_PolicyInterface(((3, (2, 2), (2, 5, 9)), (7, (2, 2), (2, 5, 9))), None))


@pytest.mark.parametrize("player", [3, 7])
@pytest.mark.parametrize("native", [False, True])
def test_inference_matches_original_with_legal_masks(policy, player, native):
    observations = np.arange(12, dtype=np.float32).reshape(3, 2, 2) / 10
    mask = np.array([[True, True, True], [False, True, False], [True, False, True]])
    if native:
        observations, mask = jnp.asarray(observations), jnp.asarray(mask)
    actual = policy(player, observations, (2, 5, 9), mask)
    expected = original_inference(policy, player, observations, mask)
    assert isinstance(actual, jax.Array)
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
    np.testing.assert_array_equal(np.asarray(actual)[~np.asarray(mask)], 0)
    np.testing.assert_allclose(np.asarray(actual).sum(axis=-1), 1, atol=1e-6)


def test_snapshots_and_player_rows_do_not_reuse_stale_parameters(policy):
    other = make_policy(policy.interface, seed=17)
    observations = np.ones((2, 2, 2), dtype=np.float32)
    mask = np.ones((2, 3), dtype=bool)
    first = np.asarray(policy(3, observations, (2, 5, 9), mask))
    second = np.asarray(other(3, observations, (2, 5, 9), mask))
    player_seven = np.asarray(policy(7, observations, (2, 5, 9), mask))
    assert not np.allclose(first, second)
    assert not np.allclose(first, player_seven)
    np.testing.assert_allclose(second, original_inference(other, 3, observations, mask), atol=1e-7)
    np.testing.assert_array_equal(policy(3, observations, (2, 5, 9), mask), first)
    policy.params = other.params
    np.testing.assert_array_equal(policy(3, observations, (2, 5, 9), mask), second)


def test_inactive_rows_remain_zero_in_compiled_rollouts(policy):
    observations = jnp.ones((2, 2, 2))
    mask = jnp.array([[False, False, False], [True, False, True]])
    compiled = jax.jit(lambda o, m: policy.probabilities(3, o, (2, 5, 9), m))
    actual = compiled(observations, mask)
    actual.block_until_ready()
    with jax.transfer_guard("disallow"):
        compiled(observations, mask).block_until_ready()
    np.testing.assert_allclose(actual, original_inference(policy, 3, observations, mask), atol=1e-7)
    np.testing.assert_array_equal(actual[0], 0)
    with pytest.raises(InvalidPolicyError, match="sum to one"):
        policy(3, observations, (2, 5, 9), mask)


@pytest.mark.parametrize("observations,actions", [
    (np.ones((2, 4)), (2, 5, 9)),
    (np.ones((2, 2, 2)), (9, 5, 2)),
])
def test_wrong_interface_is_rejected(policy, observations, actions):
    with pytest.raises(ValueError, match="differs from its trained interface"):
        policy(3, observations, actions, np.ones((2, 3), dtype=bool))


def test_unknown_player_is_rejected(policy):
    with pytest.raises(KeyError):
        policy(0, np.ones((2, 2, 2)), (2, 5, 9), np.ones((2, 3), dtype=bool))


def test_public_validation_still_rejects_nonfinite_probabilities(policy):
    policy.params = jax.tree.map(lambda x: jnp.full_like(x, jnp.nan), policy.params)
    with pytest.raises(InvalidPolicyError, match="non-finite"):
        policy(3, np.ones((2, 2, 2)), (2, 5, 9), np.ones((2, 3), dtype=bool))


def test_compiled_policy_roundtrips_through_existing_codec(tmp_path):
    game = load_game("rock_paper_scissors")
    policy = make_policy(_PolicyInterface.from_game(game))
    restored = policy.save(tmp_path / "policy", game=game).result()
    for player in game.players:
        observations = np.ones((2, *game.observation_spaces[player]))
        actions = game.action_spaces[player]
        mask = np.ones((2, len(actions)), dtype=bool)
        np.testing.assert_array_equal(restored(player, observations, actions, mask),
                                      policy(player, observations, actions, mask))
