"""Policy inputs validated at entry and resolved at execution boundaries."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, TypeAlias

from benchmax.execution.artifacts.policies import load_policy
from benchmax.execution.jobs.job import Job
from benchmax.execution.jobs.reference import Reference
from benchmax.policy import BatchedCallable, PolicyProfile, _as_policy_profile

if TYPE_CHECKING:
    from benchmax.core import Game
    from benchmax.evaluation import Evaluator

PolicyInput: TypeAlias = PolicyProfile | BatchedCallable | Reference[PolicyProfile] | str | os.PathLike[str]


def validate_evaluation_input(
    policy: PolicyInput, *, evaluator: Evaluator | str | Mapping | None, evaluators: Mapping | None, max_workers: int,
    portable: bool
) -> str | dict | None:
    """Validate shared evaluation inputs and return a portable evaluator selection."""

    from benchmax.evaluation._base import evaluator_configuration, validate_evaluations

    validate_evaluations(evaluator, evaluators, max_workers, portable=portable)
    validate_policy_input(policy)
    return evaluator_configuration(evaluator)


def validate_policy_input(policy: PolicyInput) -> None:
    """Check accepted inputs without loading, pinning, or waiting."""

    if isinstance(policy, Job):
        raise TypeError("pass job.reference() explicitly")

    if isinstance(policy, Reference):
        if policy.output != "policy":
            raise TypeError("evaluation requires a policy output")
    elif not isinstance(policy, (PolicyProfile, str, os.PathLike)) and not callable(policy):
        raise TypeError("policy must be a PolicyProfile, callable, policy Reference, or local artifact path")


def resolve_policy(policy: PolicyInput, *, game: Game) -> PolicyProfile:
    """Load a validated input for synchronous evaluation."""

    if isinstance(policy, Reference):
        from benchmax.execution.jobs.submission import game_entry

        return policy._load_policy(expected_game=game_entry(game))

    if isinstance(policy, (str, os.PathLike)):
        from benchmax.execution.jobs.submission import game_entry

        return load_policy(os.fspath(policy), expected_game=game_entry(game))

    return _as_policy_profile(policy)
