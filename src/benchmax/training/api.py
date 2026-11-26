"""Public synchronous/deferred training adapter."""

from __future__ import annotations

import inspect
import os
import warnings
from collections.abc import Callable, Mapping
from copy import deepcopy
from functools import partial
from typing import TYPE_CHECKING, Literal, overload

from benchmax.config import ConfigValue
from benchmax.core import Game
from benchmax.execution.jobs.job import Job
from benchmax.execution.jobs.submission import game_entry, portable_training_spec, training_spec
from benchmax.execution.operation import executable
from benchmax.execution.specs import TrainingSpec
from benchmax.policy import PolicyProfile, _attach_policy_metadata
from benchmax.seeding import resolve_seed
from benchmax.training.algorithm import (
    Algorithm,
    RegisteredAlgorithm,
    TrainingFunction,
    _UpdateFunction,
    _validate_training_controls,
    load_algorithm,
)
from benchmax.training.execution import execute_training
from benchmax.training.monitoring import TrainingMonitor
from benchmax.training.monitoring_config import monitoring_config

if TYPE_CHECKING:
    from benchmax.evaluation import Evaluator
    from benchmax.execution.targets.base import Target

    EvaluatorConfig = str | Mapping[str, ConfigValue]
    EvaluatorSelection = Evaluator | EvaluatorConfig


def _prepare_training(game: Game, *, seed: int | None, steps: int | None, has_evaluator: bool) -> int:
    """Validate the run and choose its seed before executing or deferring."""

    if not isinstance(game, Game):
        raise TypeError("game must be a BenchMAX Game")

    if steps is not None and (type(steps) is not int or steps <= 0):
        raise ValueError("steps must be a positive integer")

    seed = resolve_seed(seed, purpose="training")
    if game.evaluator is None and not has_evaluator:
        warnings.warn(
            f"{game.name!r}: no evaluator is configured; "
            "training will proceed, but evaluation requires a compatible evaluator "
            "to be configured or passed to game.evaluate()",
            stacklevel=4,
        )

    return seed


def training_job(
    game: Game, algorithm: str | type[Algorithm] | RegisteredAlgorithm | TrainingFunction, *, steps: int | None = None,
    total_frames: int | None, seed: int | None, device: str, verbose: bool, output: str | os.PathLike[str] | None,
    checkpoint_every=None, evaluate_every=None, keep_checkpoints=1, training_callback=None,
    checkpoint_directory=None, evaluator: EvaluatorConfig | None = None,
    evaluators: Mapping[str, EvaluatorConfig] | None = None, max_workers=1, **overrides: ConfigValue
) -> Job[PolicyProfile]:
    """Capture a portable training request without importing the training provider."""

    config = monitoring_config(checkpoint_every=checkpoint_every, evaluate_every=evaluate_every,
                               keep_checkpoints=keep_checkpoints, evaluator=evaluator, evaluators=evaluators, max_workers=max_workers,
                               training_callback=training_callback)
    if checkpoint_directory is not None:
        raise ValueError("submitted checkpoints belong to the job output; omit checkpoint_directory")

    seed = _prepare_training(game, seed=seed, steps=steps,
                                  has_evaluator=evaluator is not None or evaluators is not None)
    if isinstance(algorithm, RegisteredAlgorithm):
        _require_bound_settings(total_frames, device, verbose, overrides)
        algorithm._require_game(game)
        total_frames, device = algorithm.total_frames, algorithm.device
        overrides = algorithm._origin.overrides
        algorithm = algorithm.name
    elif isinstance(algorithm, str):
        if not algorithm:
            raise TypeError("algorithm must be a non-empty string")

        _validate_training_controls(total_frames=total_frames, device=device, verbose=verbose)
    else:
        raise ValueError(  # noqa: TRY004 -- these algorithms are valid for synchronous training
            "submit=True requires a registered algorithm name or an algorithm returned by load_algorithm(); "
            "custom Algorithm classes and update callables run locally with submit=False"
        )

    if config is not None:
        evaluates = config["evaluate_every"] is not None
        evaluation_game = game_entry(
            game, evaluator_sensitive=evaluates, evaluator=(config.get("evaluators") or config["evaluator"]) if evaluates else None,
        )
        config = config | {"evaluation_game": evaluation_game.to_document()}

    prepare = partial(TrainingSpec.create, game=game_entry(game), algorithm=algorithm, total_frames=total_frames,
                      seed=seed, device=device, algorithm_overrides=deepcopy(overrides), steps=steps, monitoring=config)
    job = Job._create(prepare, output=output)
    job._training_callback = training_callback
    return job


@overload
def train(
    game: Game, algorithm: str | type[Algorithm] | RegisteredAlgorithm | TrainingFunction = "mappo", *,
    steps: int | None = None, total_frames: int | None = None, seed: int | None = None, device: str = "auto",
    verbose: bool = True, submit: Literal[False] = False, target: None = None,
    output: str | os.PathLike[str] | None = None,
    checkpoint_every=None, evaluate_every=None, keep_checkpoints=1, training_callback=None,
    checkpoint_directory=None, evaluator: EvaluatorSelection | None = None,
    evaluators: Mapping[str, EvaluatorSelection] | None = None, max_workers=1, **overrides: ConfigValue
) -> PolicyProfile | None: ...


@overload
def train(
    game: Game, algorithm: str | RegisteredAlgorithm = "mappo", *, steps: int | None = None,
    total_frames: int | None = None, seed: int | None = None, device: str = "auto", verbose: bool = True,
    submit: Literal[True], target: str | Target | None = None, output: str | os.PathLike[str] | None = None,
    checkpoint_every=None, evaluate_every=None, keep_checkpoints=1, training_callback=None,
    checkpoint_directory=None, evaluator: EvaluatorConfig | None = None,
    evaluators: Mapping[str, EvaluatorConfig] | None = None, max_workers=1, **overrides: ConfigValue
) -> Job[PolicyProfile]: ...


@overload
def train(
    game: Game, algorithm: str | type[Algorithm] | RegisteredAlgorithm | TrainingFunction = "mappo", *,
    steps: int | None = None, total_frames: int | None = None, seed: int | None = None, device: str = "auto",
    verbose: bool = True, submit: bool, target: str | Target | None = None,
    output: str | os.PathLike[str] | None = None,
    checkpoint_every=None, evaluate_every=None, keep_checkpoints=1, training_callback=None,
    checkpoint_directory=None, evaluator: EvaluatorSelection | None = None,
    evaluators: Mapping[str, EvaluatorSelection] | None = None, max_workers=1, **overrides: ConfigValue
) -> PolicyProfile | None | Job[PolicyProfile]: ...


@executable(job=training_job)
def train(
    game: Game, algorithm: str | type[Algorithm] | RegisteredAlgorithm | TrainingFunction = "mappo", *,
    steps: int | None = None, total_frames: int | None = None, seed: int | None = None, device: str = "auto",
    verbose: bool = True, output: str | os.PathLike[str] | None = None,
    checkpoint_every=None, evaluate_every=None, keep_checkpoints=1, training_callback=None,
    checkpoint_directory=None, evaluator: EvaluatorSelection | None = None,
    evaluators: Mapping[str, EvaluatorSelection] | None = None, max_workers=1, **overrides: ConfigValue
) -> PolicyProfile | None:
    """Train directly, or return a job with explicit submission controls.

    ``submit=False`` trains synchronously and returns a policy. ``submit=True``
    captures the operation in a :class:`benchmax.execution.Job`. An explicit
    target submits it immediately, otherwise its ``run()`` method selects the
    target later.

    Args:
        game: Registered or custom BenchMAX game.
        algorithm: Registered name, an ``Algorithm`` subclass, or an update callable accepting ``(game, *, seed)``.
            Each call performs one update and returns None. Algorithm subclasses may implement ``policy_snapshot()``.
        steps: Number of updates. Required for plain callables; otherwise defaults to the algorithm's budget.
        total_frames: Positive environment-frame budget.
        seed: Reproducible seed, generated once for a job when omitted.
        device: ``auto`` or an explicit training device.
        verbose: Whether synchronous training writes framework output.
        submit: True creates a job, and False runs synchronously.
        target: Execution target to submit to immediately in job mode.
        output: Optional durable training result. In job mode this is the
            target's primary output path.
        evaluator: Override the game's evaluator with a name, configuration, or, with ``submit=False``, an instance.
        evaluators: Mapping from labels to evaluator selections. With ``submit=False``, values can mix instances
            and registered selections. Callbacks receive metrics grouped by label. Mutually exclusive with
            ``evaluator``. Omit both to use the game's default.
        max_workers: Concurrent monitoring evaluations, default 1. Uses the same thread-safety contract
            as ``game.evaluate``. All selected evaluations share the ``evaluate_every`` schedule.
        overrides: Registered configuration overrides. For custom classes, params maps to constructor keywords.

    Returns:
        A final policy when snapshots are supported, None for update-only callables, or a submitted job.
    """

    config = monitoring_config(checkpoint_every=checkpoint_every, evaluate_every=evaluate_every,
                               keep_checkpoints=keep_checkpoints, evaluator=evaluator, evaluators=evaluators, max_workers=max_workers,
                               training_callback=training_callback, portable=False)

    if config is None and checkpoint_directory is not None:
        raise ValueError("checkpoint_directory requires an evaluation or checkpoint schedule")

    training_seed = _prepare_training(game, seed=seed, steps=steps,
                                  has_evaluator=evaluator is not None or evaluators is not None)
    create, registered = _normalize_algorithm(
        game, algorithm, seed=training_seed, steps=steps, total_frames=total_frames, device=device,
        verbose=verbose, overrides=overrides
    )

    synchronous_spec = None
    if output is not None:
        if registered is None:
            raise ValueError("durable output requires a registered algorithm; custom algorithms return their policy")

        from benchmax.execution.jobs.synchronous import output_path, persist_training_result

        output_path(output)
        synchronous_spec = training_spec(game, registered, seed=training_seed, steps=steps)

    source = synchronous_spec
    if source is None and registered is not None and config is not None:
        source = portable_training_spec(game, registered, seed=training_seed, steps=steps)

    monitor = TrainingMonitor.create(game, registered if registered is not None else algorithm, config,
                                     callback=training_callback, directory=checkpoint_directory, source=source)
    profile = execute_training(game, create, seed=training_seed, steps=steps, monitor=monitor)
    if registered is None:
        return profile

    training = source or portable_training_spec(game, registered, seed=training_seed, steps=steps)
    if training is not None:
        _attach_policy_metadata(profile, training=training)
        if output is not None:
            persist_training_result(profile, training, output)

    return profile


def _normalize_algorithm(
    game: Game, algorithm: str | RegisteredAlgorithm | type[Algorithm] | TrainingFunction, *, seed: int,
    steps: int | None, total_frames: int | None, device: str, verbose: bool, overrides: dict[str, ConfigValue]
) -> tuple[Callable[..., Algorithm], RegisteredAlgorithm | None]:
    """Return a learner constructor and its registration, if any, for every accepted input."""

    if isinstance(algorithm, str):
        try:
            registered = load_algorithm(algorithm, game=game, total_frames=total_frames, device=device,
                                        verbose=verbose, **overrides)
        except ModuleNotFoundError as error:
            raise ModuleNotFoundError(
                f"direct training requires the selected training provider: {error}. "
                "Alternatively, construct a job with submit=True and run it on a compatible target"
            ) from error

        return registered._create, registered

    if isinstance(algorithm, RegisteredAlgorithm):
        _require_bound_settings(total_frames, device, verbose, overrides)
        return algorithm._create, algorithm

    if isinstance(algorithm, Algorithm):
        raise TypeError("pass the Algorithm class, not an instance; train() constructs a fresh learner for each run")

    if isinstance(algorithm, type) and issubclass(algorithm, Algorithm):
        params = overrides.pop("params", None)
        if params is not None and not isinstance(params, Mapping):
            raise TypeError("params must be a mapping of constructor keyword arguments or None")

        if overrides:
            raise TypeError("custom Algorithm options must be passed in params={...}")

        _require_bound_settings(total_frames, device, verbose, {})
        return lambda game, *, seed: algorithm(game, seed=seed, **(params or {})), None

    if not callable(algorithm):
        raise TypeError("algorithm must be a registered name, an Algorithm subclass, or an update callable")

    _require_bound_settings(total_frames, device, verbose, overrides)
    inspect.signature(algorithm).bind(game, seed=seed)
    if steps is None:
        raise ValueError("steps is required for a plain update callable")

    return partial(_UpdateFunction, update=algorithm), None


def _require_bound_settings(
    total_frames: int | None, device: str, verbose: bool, overrides: dict[str, ConfigValue]
) -> None:
    _validate_training_controls(total_frames=total_frames, device=device, verbose=verbose)
    if total_frames is not None or device != "auto" or not verbose or overrides:
        raise ValueError("configure a custom algorithm directly or bind settings with load_algorithm()")
