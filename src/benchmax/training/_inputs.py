"""Observation encoding shared by neural training and inference."""

from math import prod

from array_api_compat import array_namespace


def _encode_actor_inputs(observations, active, legal_mask):
    """Flatten observations, append an active flag, and make the first action legal in inactive rows."""
    xp = array_namespace(observations, active, legal_mask)
    features = prod(observations.shape[active.ndim:])
    observations = xp.astype(xp.reshape(observations, (*active.shape, features)), xp.float32)
    inputs = xp.concat((xp.where(active[..., None], observations, 0),
                        xp.astype(active[..., None], observations.dtype)), axis=-1)
    mask = legal_mask & active[..., None]
    return inputs, xp.concat((mask[..., :1] | ~active[..., None], mask[..., 1:]), axis=-1)
