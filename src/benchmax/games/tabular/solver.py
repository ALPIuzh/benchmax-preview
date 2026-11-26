"""Exact model-based value computations for zero-sum tabular Markov games.

The fixed-profile value uses a linear solve. Best responses use value iteration
or explicitly selected policy iteration, with a shared value-error tolerance.
"""

from __future__ import annotations

import numpy as np


def profile_value(
    transitions: np.ndarray, payoffs: np.ndarray, policy_0: np.ndarray, policy_1: np.ndarray,
    initial_state_distribution: np.ndarray, discount: float
) -> float:
    """Return player 0's discounted value under a fixed strategy profile.

    The profile induces a Markov chain, so the value solves a linear system
    exactly rather than by iteration.
    """

    weights = policy_0[:, :, None] * policy_1[:, None, :]
    expected_reward = (payoffs * weights).sum(axis=(1, 2))
    chain = (transitions * weights[:, :, :, None]).sum(axis=(1, 2))
    values = np.linalg.solve(
        np.eye(len(chain)) - discount * chain, expected_reward
    )
    return float(initial_state_distribution @ values)


def best_response_value(
    rewards: np.ndarray, transitions: np.ndarray, initial_state_distribution: np.ndarray, discount: float, *,
    tolerance: float = 1e-6, max_iterations: int = 10_000, method: str = "value_iteration"
) -> float:
    """Return the optimal discounted value of a single-agent MDP.

    Args:
        rewards: Expected reward, shape ``(S, A)``.
        transitions: Transition tensor, shape ``(S, A, S)``.
        initial_state_distribution: Distribution over starting states.
        discount: Discount factor in ``[0, 1)``.
        tolerance: Upper bound on the sup-norm error in the returned values.
        max_iterations: Cap on value sweeps or policy-evaluation/improvement rounds.
        method: ``value_iteration`` (default) or ``policy_iteration``. Policy
            iteration solves a dense state-by-state linear system each round.

    Returns:
        The optimal value averaged over the initial state distribution.

    Raises:
        ValueError: If the method, discount, tolerance, or iteration cap is invalid.
        RuntimeError: If the chosen method exhausts its cap before converging,
            or cannot verify the tolerance at float64 precision.
    """

    if not 0 <= discount < 1 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("discount must be in [0, 1) and tolerance must be finite and positive")

    if type(max_iterations) is not int or max_iterations <= 0:
        raise ValueError("max_iterations must be a positive integer")

    if method not in ("value_iteration", "policy_iteration"):
        raise ValueError("method must be 'value_iteration' or 'policy_iteration'")

    if discount == 0:
        immediate = rewards.max(axis=1).astype(np.result_type(rewards, np.float64), copy=False)
        return float(initial_state_distribution @ immediate)

    if method == "policy_iteration":
        return _policy_iteration(rewards, transitions, initial_state_distribution, discount,
                                 tolerance=tolerance, max_iterations=max_iterations)

    values = np.zeros(transitions.shape[0])
    threshold = tolerance * (1 - discount)

    for _ in range(max_iterations):
        updated = np.max(rewards + discount * transitions.dot(values), axis=1)
        residual = np.max(np.abs(updated - values))
        if residual <= threshold:
            if residual + _bellman_roundoff(rewards, values, discount) <= threshold:
                return float(initial_state_distribution @ values)
            if residual == 0:
                raise RuntimeError("best-response value iteration cannot verify tolerance at float64 precision")

        values = updated

    raise RuntimeError(f"best-response value iteration did not converge in {max_iterations} iterations")


def _bellman_roundoff(rewards, values, discount):
    factor = (len(values) + 3) * np.finfo(np.float64).eps
    return factor / (1 - factor) * (np.max(np.abs(rewards)) + (1 + discount) * np.max(np.abs(values)))


def _policy_iteration(rewards, transitions, initial_state_distribution, discount, *, tolerance, max_iterations):
    states = np.arange(len(rewards))
    identity = np.eye(len(rewards))
    actions = rewards.argmax(axis=1)
    threshold = tolerance * (1 - discount)
    for _ in range(max_iterations):
        values = np.linalg.solve(identity - discount * transitions[states, actions], rewards[states, actions])
        action_values = rewards + discount * transitions.dot(values)
        residual = np.max(np.abs(action_values.max(axis=1) - values))
        if residual <= threshold:
            if residual + _bellman_roundoff(rewards, values, discount) > threshold:
                raise RuntimeError("best-response policy iteration cannot verify tolerance at float64 precision")
            return float(initial_state_distribution @ values)
        actions = action_values.argmax(axis=1)

    raise RuntimeError(f"best-response policy iteration did not converge in {max_iterations} iterations")
