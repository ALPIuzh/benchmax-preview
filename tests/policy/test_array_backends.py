"""Tests for array helpers and policy validation on NumPy, PyTorch, and JAX."""

import numpy as np
import pytest

from benchmax.arrays import to_numpy
from benchmax.policy import InvalidPolicyError, PolicyProfile
from benchmax.training._inputs import _encode_actor_inputs


def test_shared_encoding_and_masking_preserve_arrays(xp):
    observations = xp.asarray([[1., 2.], [3., 4.]])
    active = xp.asarray([True, False])
    mask = xp.asarray([[True, False, True], [False, False, False]])
    inputs, legal = _encode_actor_inputs(observations, active, mask)
    np.testing.assert_array_equal(to_numpy(inputs), [[1, 2, 1], [0, 0, 0]])
    np.testing.assert_array_equal(to_numpy(legal), [[True, False, True], [True, False, False]])


def test_validated_policy_preserves_backend_and_rejects_invalid_values(xp):
    probabilities = xp.asarray([[.25, .75]])
    policy = PolicyProfile(lambda *args: probabilities)
    actual = policy(0, xp.asarray([[0.]]), (0, 1), xp.asarray([[True, True]]))
    assert type(actual) is type(probabilities)
    with pytest.raises(InvalidPolicyError, match="illegal action"):
        policy(0, xp.asarray([[0.]]), (0, 1), xp.asarray([[True, False]]))


def test_deviation_validates_once_and_greedy_still_rejects_invalid_input(monkeypatch):
    import benchmax.policy as policy_module
    from benchmax.evaluation.approximate import _deviation, _greedy

    original, calls = policy_module._validate_batched_distribution, []

    def validate(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(policy_module, "_validate_batched_distribution", validate)
    profile = PolicyProfile(lambda *args: np.array([[.25, .75]]))
    _deviation(profile, profile, 0)(0, np.zeros((1, 1)), (0, 1), np.ones((1, 2), dtype=bool))
    assert calls == [True]
    invalid = PolicyProfile(lambda *args: np.array([[-1., 2.]]))
    with pytest.raises(InvalidPolicyError, match="negative probability"):
        _greedy(invalid)(0, np.zeros((1, 1)), (0, 1), np.ones((1, 2), dtype=bool))


def test_half_precision_validation_does_not_round_invalid_total_to_one(xp):
    values = xp.asarray([[1 / 3] * 3], dtype=xp.float16)
    profile = PolicyProfile(lambda *args: values)
    with pytest.raises(InvalidPolicyError, match="sum to one"):
        profile(0, np.zeros((1, 1)), (0, 1, 2), np.ones((1, 3), dtype=bool))
