"""Tests for inverse-CDF sampling at boundaries and on each array backend."""

import numpy as np
import pytest
from array_api_compat import is_jax_array

from benchmax.arrays import sample_categorical, to_numpy


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_sampling_respects_cdf_intervals_zero_mass_and_native_arrays(xp, dtype):
    weights = xp.asarray([[0., 1., 0., 3., 0.]] * 4, dtype=getattr(xp, dtype))
    draws = xp.asarray([0., np.nextafter(np.float32(.25), np.float32(0)), .25,
                        np.nextafter(np.float32(1), np.float32(0))], dtype=xp.float32)
    sample = sample_categorical
    if is_jax_array(weights):
        import jax
        sample = jax.jit(sample)
    result = sample(weights, draws)
    assert type(result) is type(weights)
    np.testing.assert_array_equal(to_numpy(result), [1, 1, 3, 3])
    # Evenly spaced draws give exact expected counts, so the test is deterministic.
    weights = xp.asarray([[0., .125, .375, 0., .5]] * 8, dtype=getattr(xp, dtype))
    draws = xp.asarray((np.arange(8) + .5) / 8, dtype=xp.float32)
    np.testing.assert_array_equal(np.bincount(to_numpy(sample(weights, draws)), minlength=5), [0, 1, 3, 0, 4])
