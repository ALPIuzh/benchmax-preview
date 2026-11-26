"""Execute workloads and capture their durable results."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

from benchmax.execution.artifacts.policies import artifact_directory, load_policy, resolve_policy_artifact, write_policy
from benchmax.execution.artifacts.results import WorkloadResult
from benchmax.execution.specs import (
    EntrySpec,
    EvaluationSpec,
    TrainingSpec,
    WorkloadSpec,
    validate_workload_resolution,
)
from benchmax.execution.targets.service import _now
from benchmax.registry import load_game
from benchmax.release import capture_producer
from benchmax.utils.json import write_document


def evaluate_recorded(workload: EvaluationSpec, evaluate: Callable[[], dict[str, Any]]) -> WorkloadResult:
    """Retain requested settings separately from recorded execution evidence."""
    _, manifest, _ = resolve_policy_artifact(workload.policy)
    provenance = {
        "producer": capture_producer(),
        "policy": {key: manifest.get(key) for key in ("training", "producer", "progress")},
        "started_at": _now(),
    }
    started = perf_counter()
    metrics = evaluate()
    provenance.update(finished_at=_now(), duration_seconds=perf_counter() - started)
    return WorkloadResult.evaluation(workload.digest, metrics, workload=workload, provenance=provenance)


def _execute_training(spec: TrainingSpec, output: Path, *, run: Path | None) -> WorkloadResult:
    from benchmax.execution.jobs.checkpoints import checkpoint_directory, job_checkpoint_directory
    from benchmax.training.algorithm import load_algorithm
    from benchmax.training.execution import execute_training
    from benchmax.training.monitoring import TrainingMonitor
    from benchmax.training.monitoring_config import validate_monitoring

    game = load_game(spec.game.name, **spec.game.overrides)
    overrides = spec.algorithm.overrides
    backend = spec.algorithm.resolved.get("backend")
    if backend not in (None, "auto"):
        overrides["backend"] = backend

    algorithm = load_algorithm(
        spec.algorithm.name, game=game, total_frames=spec.total_frames, device=spec.device, verbose=False,
        **overrides
    )
    resolved = replace(spec, algorithm=EntrySpec(spec.algorithm.name, spec.algorithm.overrides,
                                                algorithm._origin.configuration))
    if run is not None:
        write_document(resolved, run / "resolved-spec.json", replace=False)

    monitor = None
    if spec.monitoring is not None:
        entry = validate_monitoring(spec.monitoring)
        entry.validate_resolution("game")
        evaluation_game = load_game(entry.name, **entry.overrides)
        directory = job_checkpoint_directory(run) if run is not None else checkpoint_directory(output)
        monitor = TrainingMonitor.create(evaluation_game, algorithm, spec.monitoring, directory=directory, source=resolved)
    profile = execute_training(game, algorithm._create, seed=spec.seed, steps=spec.steps, monitor=monitor)
    policy = write_policy(profile, resolved, artifact_directory(output))
    return WorkloadResult.training(spec.digest, spec.seed, policy)


def _execute_evaluation(spec: EvaluationSpec) -> WorkloadResult:
    game = load_game(spec.game.name, **spec.game.overrides)
    policy = load_policy(spec.policy, expected_game=spec.game)
    evaluators = (None if spec.evaluators is None else {
        name: {"name": entry.name, **entry.overrides} for name, entry in spec.evaluators
    })
    return evaluate_recorded(spec, lambda: game.evaluate(policy, evaluators=evaluators, max_workers=spec.max_workers))


def execute_workload(workload: WorkloadSpec, output: Path, *, run: Path | None = None) -> WorkloadResult:
    """Run one allocated workload and return its durable result document."""

    output.parent.mkdir(parents=True, exist_ok=True)
    validate_workload_resolution(workload)

    if isinstance(workload, TrainingSpec):
        return _execute_training(workload, output, run=run)

    return _execute_evaluation(workload)
