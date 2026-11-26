"""BenchMARL algorithms and task adapters for BenchMAX."""

from __future__ import annotations

from typing import TYPE_CHECKING

from benchmax.integrations.benchmarl.task import BenchMARLTaskGame

if TYPE_CHECKING:
    from benchmarl.algorithms.common import AlgorithmConfig

__all__ = ["BenchMARLTaskGame", "algorithm_config_class"]


def algorithm_config_class(name: str) -> type[AlgorithmConfig]:
    """Return BenchMARL's configuration class for a registered algorithm."""
    from benchmarl.algorithms import algorithm_config_registry

    try:
        return algorithm_config_registry[name]
    except KeyError as error:
        available = ", ".join(sorted(algorithm_config_registry))
        raise ValueError(f"unknown benchmarl algorithm {name!r}; available: {available}") from error
