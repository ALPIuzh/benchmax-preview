"""JAX helpers for timesteps and batched state."""

import jax

from benchmax.arrays import select_rows as select_array_rows
from benchmax.core import TimeStep

jax.tree_util.register_dataclass(TimeStep)


def select_rows(mask, selected, other):
    """Select batched pytree rows without moving arrays to the host."""
    return jax.tree.map(lambda a, b: select_array_rows(mask, a, b), selected, other)
