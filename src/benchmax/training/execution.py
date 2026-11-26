"""The shared training loop for built-in algorithms and user update callables."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

from benchmax.core import Game
from benchmax.policy import PolicyProfile
from benchmax.release import capture_producer
from benchmax.training.algorithm import Algorithm

if TYPE_CHECKING:
    from benchmax.training.monitoring import TrainingMonitor


def execute_training(
    game: Game, create: Callable[..., Algorithm], *, seed: int, steps: int | None = None,
    monitor: TrainingMonitor | None = None
) -> PolicyProfile | None:
    """Build one learner with ``create(game, seed=seed)``, run its updates and return its final policy, if any."""
    producer = capture_producer()
    learner = create(game, seed=seed)

    def snapshot() -> PolicyProfile:
        profile = learner.policy_snapshot()
        if not isinstance(profile, PolicyProfile):
            raise TypeError("policy_snapshot() must return a PolicyProfile")

        profile._artifact_annotations = {"producer": deepcopy(producer)}
        return profile

    try:
        steps = learner._resolve_steps(steps)
        if monitor is not None:
            monitor.report(0, snapshot, frames=learner.frames)

        for step in range(1, steps + 1):
            if learner() is not None:
                raise TypeError("an algorithm update must return None; expose policies through policy_snapshot()")

            if monitor is not None:
                monitor.report(step, snapshot, frames=learner.frames, final=step == steps)

        if not learner._supports_snapshots():
            return None

        return snapshot()
    finally:
        learner.close()
