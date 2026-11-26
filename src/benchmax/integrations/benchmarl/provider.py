"""Supplying BenchMARL's own training algorithms as BenchMAX configuration."""

from __future__ import annotations

from benchmax.integrations.benchmarl import algorithm_config_class

__all__ = ["algorithm_config_class", "available_entries", "base_config"]

_TRAINING_TARGET = "benchmax.integrations.benchmarl.training.build_training_function"


def base_config(entry: str) -> dict[str, object]:
    """Return the configuration for a BenchMARL algorithm with its own defaults.

    No parameters are set, so the result is the algorithm exactly as
    BenchMARL defines it, untouched by BenchMAX's tuning.

    The provider validates the name when it builds algorithm settings on the
    execution target, so resolving a job does not depend on that runtime.
    """

    # Which algorithm this is comes from the entry name, and is frozen for the
    # same reason as an OpenSpiel game's: a name BenchMAX ships must keep
    # meaning the algorithm it names.
    return {
        "_target_": _TRAINING_TARGET,
        "provider": "benchmarl",
        "name": entry,
        "_fixed_": ["provider", "name"],
    }


def available_entries() -> list[str]:
    """Return every algorithm BenchMARL can build, sorted."""
    from benchmarl.algorithms import algorithm_config_registry

    return sorted(algorithm_config_registry)
