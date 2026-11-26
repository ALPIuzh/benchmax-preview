from itertools import product

import numpy as np
import pytest

from benchmax import PolicyProfile, load_game
from benchmax.evaluation.matrix import MatrixEvaluator
from benchmax.evaluation.tabular import DiscountedNashGapEvaluator
from benchmax.games.matrix.game import TwoPlayerZeroSumMatrixGame
from benchmax.games.tabular.game import TabularZeroSumMarkovGame
from benchmax.games.tabular.solver import best_response_value


@pytest.mark.parametrize("discount,max_iterations", [(0.0, 1), (0.99, 10_000)])
@pytest.mark.parametrize("method", ["value_iteration", "policy_iteration"])
def test_best_response_tolerance_bounds_value_error(discount, max_iterations, method):
    tolerance = 1e-6
    value = best_response_value(
        np.array([[-1.0, 2.0]]), np.ones((1, 2, 1)), np.ones(1), discount,
        tolerance=tolerance, max_iterations=max_iterations, method=method
    )
    assert abs(value - 2.0 / (1 - discount)) <= tolerance


@pytest.mark.parametrize("discount", [0.0, 0.5, 0.99])
def test_policy_iteration_matches_exhaustive_deterministic_policies(discount):
    rng = np.random.default_rng(17)
    for _ in range(5):
        transitions = rng.random((3, 2, 3))
        transitions /= transitions.sum(axis=-1, keepdims=True)
        rewards = rng.normal(size=(3, 2))
        initial = np.array([0.2, 0.3, 0.5])
        candidates = []
        for actions in product(range(2), repeat=3):
            values = np.linalg.solve(np.eye(3) - discount * transitions[np.arange(3), actions],
                                     rewards[np.arange(3), actions])
            candidates.append(initial @ values)
        result = best_response_value(rewards, transitions, initial, discount, method="policy_iteration")
        assert result == pytest.approx(max(candidates), rel=0, abs=1e-6)


def test_policy_iteration_cap_does_not_return_a_suboptimal_policy():
    rewards = np.array([[1.0, 0.0], [2.0, 2.0]])
    transitions = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]])
    with pytest.raises(RuntimeError, match="policy iteration did not converge in 1"):
        best_response_value(rewards, transitions, np.array([1.0, 0.0]), 0.9,
                            method="policy_iteration", max_iterations=1)
    assert best_response_value(rewards, transitions, np.array([1.0, 0.0]), 0.9,
                               method="policy_iteration", max_iterations=2) == pytest.approx(18.0)


def test_unknown_best_response_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        DiscountedNashGapEvaluator(method="auto")
    with pytest.raises(ValueError, match="method"):
        best_response_value(np.ones((1, 1)), np.ones((1, 1, 1)), np.ones(1), 0.9, method="auto")


@pytest.mark.parametrize("method,discount,reward", [
    ("policy_iteration", 0.999999, 1.0),
    ("value_iteration", 0.9, 1e10),
])
def test_best_response_rejects_tolerance_hidden_by_residual_roundoff(method, discount, reward):
    rewards = np.full((2, 1), reward)
    transitions = np.array([[[0.25, 0.75]], [[0.25, 0.75]]])
    initial = np.array([1.0, 0.0])
    with pytest.raises(RuntimeError, match="cannot verify tolerance at float64 precision"):
        best_response_value(rewards, transitions, initial, discount, method=method, tolerance=1e-6)
    value = best_response_value(rewards, transitions, initial, discount, method=method, tolerance=0.01)
    assert value == pytest.approx(reward / (1 - discount), rel=0, abs=0.01)


def test_policy_iteration_zero_discount_uses_immediate_rewards():
    assert best_response_value(np.array([[-1e9, 1e9]]), np.ones((1, 2, 1)), np.ones(1), 0.0,
                               method="policy_iteration", max_iterations=1) == 1e9


@pytest.fixture
def single_action_game():
    return TabularZeroSumMarkovGame(
        name="single", transitions=np.ones((1, 1, 1, 1)), payoffs=np.ones((1, 1, 1)),
        initial_state_distribution=np.ones(1), discount=0.9
    )


@pytest.mark.parametrize("method", ["value_iteration", "policy_iteration"])
def test_unique_profile_has_no_negative_improvements(single_action_game, method):
    policy = single_action_game.tabular_profile({0: np.ones((1, 1)), 1: np.ones((1, 1))})
    tolerance = 1e-9
    result = DiscountedNashGapEvaluator(tolerance=tolerance, method=method).evaluate(single_action_game, policy)
    assert min(result["player_improvements"].values()) >= 0
    assert result["nash_gap"] <= result["nash_conv"] <= tolerance


def test_evaluation_reports_nonconvergence(single_action_game):
    policy = single_action_game.tabular_profile({0: np.ones((1, 1)), 1: np.ones((1, 1))})
    evaluator = DiscountedNashGapEvaluator(max_iterations=1)
    with pytest.raises(RuntimeError, match="did not converge"):
        evaluator.evaluate(single_action_game, policy)


@pytest.mark.parametrize("discount", [None, 0.99999], ids=["matrix", "tabular"])
def test_float32_policy_preserves_constant_payoffs(discount):
    payoffs = np.ones((3, 3))
    if discount is None:
        game = TwoPlayerZeroSumMatrixGame(name="constant", payoffs=payoffs, evaluator=MatrixEvaluator())
        value, atol = 1.0, 1e-12
    else:
        game = TabularZeroSumMarkovGame(
            name="constant", transitions=np.ones((1, 3, 3, 1)), payoffs=payoffs[None],
            initial_state_distribution=np.ones(1), discount=discount,
            evaluator=DiscountedNashGapEvaluator(method="policy_iteration", tolerance=0.001),
        )
        value, atol = 1 / (1 - discount), 1e-6

    result = game.evaluate(lambda player, observations, actions, mask: np.full(mask.shape, 1 / 3, dtype=np.float32))
    assert result["expected_returns"] == pytest.approx({0: value, 1: -value}, rel=0, abs=atol)
    assert result["player_improvements"] == pytest.approx({0: 0, 1: 0}, abs=atol)
    assert result["exploitability"] == pytest.approx(0, abs=atol)


@pytest.mark.parametrize("backend", ["torch", "jax"])
@pytest.mark.parametrize("game_name", ["rock_paper_scissors", "gridworld_3x3"])
def test_exact_evaluation_matches_numpy_for_backend_arrays(backend, game_name):
    if backend == "torch":
        torch = pytest.importorskip("torch")

        def convert(probabilities):
            return torch.tensor(probabilities, requires_grad=True)
    else:
        convert = pytest.importorskip("jax.numpy").asarray

    def uniform(player, observations, actions, mask):
        return mask.astype(np.float32) / len(actions)

    game = load_game(game_name)
    policy = PolicyProfile(lambda *args: convert(uniform(*args)))
    assert game.evaluate(policy) == game.evaluate(uniform)
