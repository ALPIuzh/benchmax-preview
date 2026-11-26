"""Array backends shared by policy tests."""

import numpy as np
import pytest


@pytest.fixture(params=["numpy", "torch", "jax"])
def xp(request):
    if request.param == "torch":
        pytest.importorskip("torch")
        import array_api_compat.torch as xp
        return xp

    if request.param == "jax":
        return pytest.importorskip("jax.numpy")

    return np
