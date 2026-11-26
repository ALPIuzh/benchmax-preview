"""Prepare portable workloads and jobs from public games, algorithms, and policies."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmax.config import ResolvedEntry
from benchmax.execution.artifacts.policies import artifact_directory
from benchmax.execution.jobs.job import Job
from benchmax.execution.jobs.policy_inputs import PolicyInput, validate_evaluation_input
from benchmax.execution.jobs.reference import Reference
from benchmax.execution.specs import EntrySpec, EvaluationSpec, TrainingSpec
from benchmax.execution.targets.service import JobError
from benchmax.policy import _as_policy_profile

if TYPE_CHECKING:
    from benchmax.core import Game
    from benchmax.evaluation import Evaluator
    from benchmax.training.algorithm import RegisteredAlgorithm


def game_entry(game: Game, *, evaluator_sensitive: bool = False, evaluator: str | Mapping | None = None) -> EntrySpec:
    """Return the portable registration behind one loaded game."""

    origin = getattr(game, "_benchmax_origin", None)
    if not isinstance(origin, ResolvedEntry) or origin.group != "game":
        raise JobError("portable workloads require a game created by benchmax.load_game()")

    if (evaluator_sensitive and evaluator is None
            and getattr(game, "_benchmax_configured_evaluator", None) is not game.evaluator):
        raise JobError("Use submit=False with the game's attached evaluator instance, "
                       "and omit output when calling game.evaluate(). "
                       "Pass a registered evaluator name for submitted jobs or durable evaluation results.")

    overrides = origin.overrides
    resolved = origin.configuration

    if evaluator is not None:
        from benchmax.evaluation._base import evaluator_configuration, evaluator_entry, validate_evaluations

        if isinstance(evaluator, Mapping) and "name" not in evaluator:
            validate_evaluations(None, evaluator, 1, portable=True)
            overrides["evaluator"] = {name: evaluator_configuration(value) for name, value in evaluator.items()}
            resolved["evaluator"] = {name: evaluator_entry(value).resolved for name, value in evaluator.items()}
        else:
            overrides["evaluator"] = evaluator_configuration(evaluator)
            resolved["evaluator"] = evaluator_entry(evaluator).resolved

    return EntrySpec(origin.name, overrides, resolved)


def training_spec(game: Game, algorithm: RegisteredAlgorithm, *, seed: int, steps: int | None = None) -> TrainingSpec:
    """Describe a loaded algorithm without losing its configuration snapshot."""
    from benchmax.training.algorithm import RegisteredAlgorithm

    if not isinstance(algorithm, RegisteredAlgorithm):
        raise JobError("portable training requires an algorithm returned by load_algorithm()")

    algorithm._require_game(game)
    origin = algorithm._origin
    return TrainingSpec.create(
        game=game_entry(game), algorithm=EntrySpec(origin),
        total_frames=algorithm.total_frames, seed=seed, device=algorithm.device, steps=steps
    )


def portable_training_spec(
    game: Game, algorithm: RegisteredAlgorithm, *, seed: int, steps: int | None = None
) -> TrainingSpec | None:
    """Describe training when its game has a portable registration."""
    try:
        return training_spec(game, algorithm, seed=seed, steps=steps)
    except JobError:
        return None


def evaluation_job(
    game: Game, policy: PolicyInput, *, output: str | os.PathLike[str] | None, evaluator: Evaluator | str | Mapping | None = None,
    evaluators: Mapping | None = None, max_workers: int = 1,
) -> Job[dict[str, Any]]:
    """Build an unstarted evaluation job from a safe policy reference."""
    from benchmax.evaluation._base import evaluator_entries

    evaluator_name = validate_evaluation_input(
        policy, evaluator=evaluator, evaluators=evaluators, max_workers=max_workers, portable=True)
    entries = evaluator_entries(evaluators)
    entry = game_entry(game, evaluator_sensitive=evaluators is None, evaluator=evaluator_name)
    destination = Path(output).expanduser().resolve() if output is not None else None
    if isinstance(policy, (str, os.PathLike)):
        policy = Path(policy).expanduser().resolve()

    if isinstance(policy, Reference):
        policy = policy._for_submission(output=destination)

    def prepare() -> EvaluationSpec:
        if isinstance(policy, Reference):
            reference = policy
        elif isinstance(policy, (str, os.PathLike)):
            reference = Reference.from_path(policy)
        else:
            reference = Reference.from_policy(
                _as_policy_profile(policy), game=game, directory=artifact_directory(destination))
        return EvaluationSpec(game=entry, policy=reference, evaluators=entries, max_workers=max_workers)

    return Job._create(prepare, output=output)
