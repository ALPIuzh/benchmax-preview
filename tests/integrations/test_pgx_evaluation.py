"""Tests that PGX evaluation runs on native policies and transitions, without OpenSpiel."""

import warnings

import numpy as np
import pytest

pytest.importorskip("pgx")
pytest.importorskip("flax")
pytest.importorskip("optax")
import jax
import jax.numpy as jnp

from benchmax import PolicyProfile, load_game
from benchmax.config import FixedParameterError
from benchmax.evaluation import ApproximateExploitabilityEvaluator, IncompatibleEvaluatorError
from benchmax.training import train
from benchmax.training.algorithm import load_algorithm
from benchmax.training.ppo import PPOConfig
from benchmax.training.ppo_jax import PPO

PARAMS = {"envs": 4, "steps": 8, "width": 8, "minibatch": 16, "epochs": 1, "gamma": 1.0}
UNIFORM = PolicyProfile(lambda p, obs, actions, mask: mask / mask.sum(axis=-1, keepdims=True))


@pytest.fixture(scope="module")
def trained():
    game = load_game("pgx.kuhn_poker")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        policy = train(game, "ippo", total_frames=64, seed=7, device="cpu", verbose=False, params=PARAMS)

    assert not any("no evaluator" in str(item.message) for item in caught)
    return game, policy


@pytest.mark.parametrize("player", [0, 1])
def test_response_updates_only_one_player_and_preserves_optimizer_state(player):
    learner = PPO(PPOConfig(**PARAMS), load_game("pgx.kuhn_poker"), response_player=player)
    initial = learner.initialize(7)
    final, loss = learner.update(initial)
    assert np.isfinite(float(loss))
    for before, after in zip(jax.tree.leaves(initial[:2]), jax.tree.leaves(final[:2]), strict=True):
        np.testing.assert_array_equal(before[1 - player], after[1 - player])

    assert any(not np.array_equal(before[player], after[player])
               for before, after in zip(jax.tree.leaves(initial[0]["actor"]), jax.tree.leaves(final[0]["actor"]), strict=True))


def test_deterministic_opponents_keep_the_responding_players_sampled_actions():
    game = load_game("rock_paper_scissors")
    config = PPOConfig(**(PARAMS | {"envs": 16}))
    learner = PPO(config, game, response_player=0)
    params, _, state, key = learner.initialize(7)
    learner._env.close()
    params = params | {"actor": jax.tree.map(jnp.zeros_like, params["actor"])}
    sampled = learner._act(params, state, key)["action"]
    greedy = PPO(config, game, response_player=0, deterministic_opponents=True)
    actions = greedy._act(params, state, key)["action"]
    assert np.any(np.asarray(sampled[0]) != 0) and np.any(np.asarray(sampled[1]) != 0)
    np.testing.assert_array_equal(actions[0], sampled[0])
    np.testing.assert_array_equal(actions[1], 0)


def test_response_warm_start_and_checkpoints_leave_reference_frozen(trained, monkeypatch):
    game, policy = trained
    originals = [np.asarray(x).copy() for x in jax.tree.leaves(policy.params)]
    trainer = load_algorithm("jax_ippo", total_frames=64, device="cpu", verbose=False,
                             params=PARAMS | {"width": 16, "gamma": 0.1})
    initial_actors = []

    original_initialize = PPO.initialize

    def initialize(self, seed):
        assert self.config.gamma == 1.0
        runner = original_initialize(self, seed)
        update = self.update

        def record_initial_actor(state):
            initial_actors.append(jax.tree.leaves(state[0]["actor"]))
            self.update = update
            return update(state)

        self.update = record_initial_actor
        return runner

    monkeypatch.setattr(PPO, "initialize", initialize)
    snapshots = []
    trainer.best_response(game, policy, 0, seed=17, checkpoint_frames=(16, 32, 64), initial_policy=policy,
                          on_checkpoint=lambda profile, frames: snapshots.append((profile, frames)))
    assert [frames for _, frames in snapshots] == [32, 64]
    assert snapshots[0][0].model.width == policy.model.width
    for expected, actual in zip(originals, initial_actors[0], strict=True):
        np.testing.assert_array_equal(expected, actual)

    # Without an initial policy only the response row starts fresh.
    trainer.best_response(game, policy, 0, seed=17)
    for expected, actual in zip(originals, initial_actors[1], strict=True):
        np.testing.assert_array_equal(expected[1], actual[1])
    assert any(not np.array_equal(expected[0], actual[0]) for expected, actual in zip(originals, initial_actors[1]))

    for profile, _ in snapshots:
        for before, after in zip(originals, jax.tree.leaves(profile.params), strict=True):
            np.testing.assert_array_equal(before[1], after[1])

    for before, after in zip(originals, jax.tree.leaves(policy.params), strict=True):
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("deterministic_reference", [False, True])
def test_registered_native_training_and_evaluation(trained, deterministic_reference):
    game, policy = trained
    result = game.evaluate(policy, evaluator=ApproximateExploitabilityEvaluator(
        algorithm="jax_ippo", total_frames=64, checkpoints=2, greedy=False, episodes=8,
        validation_episodes=4, batch_size=4, seed=11, device="cpu", params=PARAMS, warm_start=True,
        deterministic_reference=deterministic_reference))
    assert np.isfinite(result["approximate_exploitability"])
    assert result["response_initialization"] == "reference"
    assert result["actual_training_frames"] == 128
    assert result["evaluated_checkpoints_per_player"] == {0: 2, 1: 2}
    assert result["return_estimation"] == "monte_carlo"
    assert "exploitability" not in result


def test_supplied_pgx_responses_need_no_policy_conversion():
    game = load_game("pgx.kuhn_poker")
    evaluator = ApproximateExploitabilityEvaluator(response_profiles={0: UNIFORM, 1: UNIFORM}, greedy=False,
                                                  episodes=32, validation_episodes=16, batch_size=8)
    result = game.evaluate(UNIFORM, evaluator=evaluator)
    assert result["actual_training_frames"] == 0
    assert "approximate_exploitability" in result


def test_single_player_has_no_evaluator_and_warns_when_training():
    game = load_game("pgx.minatar-breakout")
    assert game.evaluator is None
    with pytest.warns(UserWarning, match="no evaluator"):
        policy = train(game, "ippo", total_frames=32, seed=7, device="cpu", verbose=False, params=PARAMS)

    with pytest.raises(NotImplementedError, match="no evaluator"):
        game.evaluate(policy)

    samples, _ = game.rollout(policy, episodes=2, seed=17)
    assert samples.shape == (2, 1) and np.isfinite(samples).all()


def test_unsupported_utilities_and_reference_types_are_rejected(trained):
    game, _ = trained
    with pytest.raises(FixedParameterError, match="is_zero_sum"):
        load_game("pgx.kuhn_poker", is_zero_sum=False)

    evaluator = ApproximateExploitabilityEvaluator(response_profiles={0: UNIFORM}, episodes=2, validation_episodes=1)
    with pytest.raises(IncompatibleEvaluatorError, match="at least two players"):
        load_game("pgx.2048").evaluate(UNIFORM, evaluator=evaluator)

    assert load_game("pgx.sparrow_mahjong").evaluator is None
    trainer = load_algorithm("jax_ippo", total_frames=32, params=PARAMS)
    with pytest.raises(TypeError, match="JAXPolicy"):
        trainer.best_response(game, UNIFORM, 0, seed=7)
