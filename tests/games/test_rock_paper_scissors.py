from collections.abc import Sequence

import numpy as np
import pytest

from benchmax import PolicyProfile, load_game
from benchmax.games import TwoPlayerZeroSumMatrixGame


def _rps() -> TwoPlayerZeroSumMatrixGame:
    game = load_game("rock_paper_scissors")
    assert isinstance(game, TwoPlayerZeroSumMatrixGame)
    return game


def test_all_joint_actions() -> None:
    env = _rps().new_env(batch_size=9)
    initial = env.reset()

    for player in (0, 1):
        np.testing.assert_array_equal(initial.observations[player], np.zeros((9, 1)))
        np.testing.assert_array_equal(initial.rewards[player], np.zeros(9))
        assert initial.players_to_act[player].all()
        assert initial.legal_action_masks[player].all()

    assert not initial.terminated.any()
    assert not initial.truncated.any()
    assert initial.info == {}

    result = env.step({0: np.repeat(np.arange(3), 3), 1: np.tile(np.arange(3), 3)})
    payoffs = np.array([0, -1, 1, 1, 0, -1, -1, 1, 0])
    np.testing.assert_array_equal(result.rewards[0], payoffs)
    np.testing.assert_array_equal(result.rewards[1], -payoffs)
    assert all(not active.any() for active in result.players_to_act.values())
    assert result.terminated.all()
    assert not result.truncated.any()
    assert result.info == {}


def test_vectorized_rows_step_and_reset_independently() -> None:
    env = _rps().new_env(batch_size=3)
    time_step = env.reset()
    assert time_step.batch_size == 3

    time_step = env.step({0: np.array([0, 1, 2]), 1: np.array([2, 1, 0])}, mask=np.array([True, False, True]))
    np.testing.assert_array_equal(time_step.terminated, [True, False, True])
    np.testing.assert_array_equal(time_step.rewards[0], [1.0, 0.0, -1.0])

    time_step = env.reset(mask=np.array([True, False, False]))
    np.testing.assert_array_equal(time_step.terminated, [False, False, True])


def test_uniform_policy_profile_has_zero_exploitability() -> None:
    def uniform(player: int, observation: tuple[float, ...], legal_actions: Sequence[int]) -> dict[int, float]:
        del player, observation
        return {action: 1.0 / len(legal_actions) for action in legal_actions}

    results = _rps().evaluate(PolicyProfile.from_scalar_callable(uniform))

    assert results["player_improvements"] == pytest.approx({0: 0.0, 1: 0.0})
    assert results["nash_conv"] == pytest.approx(0.0)
    assert results["exploitability"] == pytest.approx(0.0)


def test_deterministic_policy_profile_is_exploitable() -> None:
    def always_rock(player: int, observation: tuple[float, ...], legal_actions: Sequence[int]) -> dict[int, float]:
        del player, observation
        return {action: float(action == 0) for action in legal_actions}

    results = _rps().evaluate(PolicyProfile.from_scalar_callable(always_rock))

    assert results["player_improvements"] == pytest.approx({0: 1.0, 1: 1.0})
    assert results["nash_conv"] == pytest.approx(2.0)
    assert results["exploitability"] == pytest.approx(1.0)


def test_equivalent_scalar_and_batched_profiles_produce_identical_results() -> None:
    def scalar(player: int, observation: tuple[float, ...], legal_actions: Sequence[int]) -> dict[int, float]:
        del observation
        weights = (1.0, 2.0, 3.0) if player == 0 else (3.0, 1.0, 2.0)
        total = sum(weights[action] for action in legal_actions)
        return {action: weights[action] / total for action in legal_actions}

    def batched(
        player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
    ) -> np.ndarray:
        assert observations.shape == (1, 1)
        assert action_space == (0, 1, 2)
        weights = np.array((1.0, 2.0, 3.0) if player == 0 else (3.0, 1.0, 2.0))
        probabilities = legal_action_mask * weights
        return probabilities / probabilities.sum(axis=1, keepdims=True)

    game = _rps()

    assert game.evaluate(batched) == game.evaluate(PolicyProfile.from_scalar_callable(scalar))


def test_batched_policy_profile_probabilities_are_validated() -> None:
    def invalid_policy_profile(
        player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
    ) -> np.ndarray:
        del player, observations, action_space
        return legal_action_mask.astype(float) * 0.3

    with pytest.raises(ValueError, match="must sum to one"):
        _rps().evaluate(invalid_policy_profile)
