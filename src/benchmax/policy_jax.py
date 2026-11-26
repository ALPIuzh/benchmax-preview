"""Flax MLP policy behind the PolicyProfile interface."""

from functools import partial

import flax.linen as nn
import jax
import jax.numpy as jnp

from benchmax.arrays import masked_log_probs
from benchmax.policy import PolicyProfile
from benchmax.training._inputs import _encode_actor_inputs


class MLP(nn.Module):
    width: int
    outputs: int

    @nn.compact
    def __call__(self, x):
        for _ in range(2):
            x = nn.tanh(nn.Dense(self.width)(x))
        return nn.Dense(self.outputs)(x)


@partial(jax.jit, static_argnames=("model",))
def _predict(params, index, observations, mask, *, model):
    active = jnp.any(mask, axis=-1)
    encoded, safe_mask = _encode_actor_inputs(observations, active, mask)
    params = jax.tree.map(lambda x: x[index], params)
    logits = model.apply(params, encoded)
    return jnp.where(mask, jnp.exp(masked_log_probs(logits, safe_mask)), 0)


class JAXPolicy(PolicyProfile):
    """Policy profile returned by JAX training, with one Flax MLP actor per player.

    Strategies are computed on the JAX device, and the JAX approximate exploitability evaluator starts its response
    training from these actors. The policy answers only queries with the observation shape and action space it was
    trained on; other queries raise ``ValueError``. Training creates it, so you do not construct it yourself.
    """

    backend = "jax"

    def __init__(self, params, interface, width):
        super().__init__(self._predict)
        self.params = params
        self.interface = interface
        self.players = {p: (i, shape, actions) for i, (p, shape, actions) in enumerate(interface.players)}
        self.model = MLP(width, len(interface.players[0][2]))

    def _predict(self, player, observations, action_space, legal_action_mask):
        index, shape, actions = self.players[player]
        if tuple(action_space) != actions or tuple(observations.shape[1:]) != shape:
            raise ValueError("policy observation or action space differs from its trained interface")
        observation, mask = jnp.asarray(observations), jnp.asarray(legal_action_mask)
        return _predict(self.params, index, observation, mask, model=self.model)
