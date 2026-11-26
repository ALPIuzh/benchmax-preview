from collections.abc import Sequence

import numpy as np
import pytest

from benchmax import PolicyProfile, load_game
from tests.helpers import acting_player, assert_rewards, first_legal_actions, single_row_actions


def test_episode_handles_chance_and_reaches_termination() -> None:
    env = load_game("kuhn_poker").new_env()
    time_step = env.reset(seed=7)

    assert time_step.players_to_act[0][0]
    assert not time_step.players_to_act[1][0]
    np.testing.assert_array_equal(time_step.legal_action_masks[0], [[True, True]])
    assert time_step.observations[0].shape == (1, 11)
    assert_rewards(time_step, {0: 0.0, 1: 0.0})
    assert not time_step.terminated[0]
    assert not time_step.truncated[0]
    assert time_step.info == {}

    steps = 0

    while not time_step.terminated[0]:
        player = acting_player(time_step)
        legal_actions = tuple(np.flatnonzero(time_step.legal_action_masks[player][0]))
        assert legal_actions == (0, 1)
        time_step = env.step(first_legal_actions(env.game, time_step))
        assert time_step.rewards.keys() == {0, 1}
        assert not time_step.truncated[0]
        assert time_step.info == {}
        steps += 1
        assert steps <= 3

    assert not any(active[0] for active in time_step.players_to_act.values())
    assert time_step.rewards[0][0] == -time_step.rewards[1][0]


def test_nonterminal_step_describes_the_next_sequential_player() -> None:
    env = load_game("kuhn_poker").new_env()
    env.reset(seed=7)

    next_time_step = env.step(single_row_actions({0: 0, 1: 0}))

    assert not next_time_step.players_to_act[0][0]
    assert next_time_step.players_to_act[1][0]
    np.testing.assert_array_equal(next_time_step.legal_action_masks[1], [[True, True]])
    assert_rewards(next_time_step, {0: 0.0, 1: 0.0})
    assert not next_time_step.terminated[0]
    assert not next_time_step.truncated[0]
    assert next_time_step.info == {}


def test_kuhn_evaluation_validates_policy_profile_probabilities() -> None:
    def invalid_batched_policy(
        player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
    ) -> np.ndarray:
        del player, observations, action_space
        return np.zeros_like(legal_action_mask, dtype=float)

    with pytest.raises(ValueError, match="must sum to one"):
        load_game("kuhn_poker").evaluate(invalid_batched_policy)


def test_equivalent_scalar_and_batched_profiles_produce_identical_results() -> None:
    batch_sizes: dict[int, int] = {}

    def scalar(player: int, observation: tuple[float, ...], legal_actions: Sequence[int]) -> dict[int, float]:
        del player, observation
        return {action: 1.0 / len(legal_actions) for action in legal_actions}

    def batched(
        player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
    ) -> np.ndarray:
        assert observations.shape[1:] == (11,)
        assert action_space == (0, 1)
        batch_sizes[player] = observations.shape[0]
        probabilities = legal_action_mask.astype(float)
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    game = load_game("kuhn_poker")

    results = game.evaluate(batched)
    assert results == game.evaluate(PolicyProfile.from_scalar_callable(scalar))
    # Against uniform Kuhn play, best-response values are 1/2 and 5/12.
    assert results["nash_conv"] == pytest.approx(11 / 12)
    assert results["exploitability"] == pytest.approx(11 / 24)
    assert batch_sizes.keys() == {0, 1}
    assert all(batch_size > 1 for batch_size in batch_sizes.values())
