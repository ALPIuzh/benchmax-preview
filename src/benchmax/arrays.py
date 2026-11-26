"""Helpers that work on NumPy, PyTorch, and JAX arrays."""

import numpy as np
from array_api_compat import array_namespace, device, is_torch_array


def to_numpy(value):
    """Return the array as a NumPy array on the host."""
    if is_torch_array(value):
        value = value.detach().cpu().numpy()

    return np.asarray(value)


def normalized_numpy_probabilities(probabilities):
    """Remove rounding drift from validated probability rows in float64."""
    weights = to_numpy(probabilities).astype(np.float64, copy=True)
    weights /= weights.sum(axis=-1, keepdims=True)
    return weights


def select_rows(mask, selected, other):
    xp = array_namespace(selected, other)
    row_shape = mask.shape + (1,) * (selected.ndim - mask.ndim)
    return xp.where(xp.reshape(mask, row_shape), selected, other)


def masked_log_probs(logits, mask):
    """Numerically stable log-softmax over legal actions. Logits must be finite and every row needs a legal action."""
    xp = array_namespace(logits, mask)
    maximum = xp.max(xp.where(mask, logits, -float("inf")), axis=-1, keepdims=True)
    shifted = xp.where(mask, logits - maximum, xp.finfo(logits.dtype).min)
    return shifted - xp.log(xp.sum(xp.exp(shifted), axis=-1, keepdims=True))


def accumulation_dtype(values):
    """Accumulate floating-point values in at least float32 precision."""
    xp = array_namespace(values)
    return xp.float32 if xp.finfo(values.dtype).bits < 32 else values.dtype



def sample_categorical(probabilities, uniforms):
    """Sample one column per row from nonnegative weights and uniform draws in [0, 1).

    Each row needs a positive total weight. The caller validates the weights and
    supplies the draws. The result stays on the weights' backend and device.
    """
    xp = array_namespace(probabilities)
    dtype = accumulation_dtype(probabilities)
    uniforms = xp.asarray(uniforms, dtype=dtype, device=device(probabilities))
    cumulative = xp.cumulative_sum(probabilities, axis=-1, dtype=dtype)
    selected = xp.sum(xp.astype(cumulative <= uniforms[..., None] * cumulative[..., -1:], xp.int32), axis=-1)
    # Rounding can push the threshold to the total, so never pick a trailing zero-weight column.
    columns = xp.arange(probabilities.shape[-1], device=device(probabilities))
    last = xp.max(xp.where(probabilities > 0, columns, 0), axis=-1)
    return xp.minimum(selected, last)
