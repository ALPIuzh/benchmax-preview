"""One-update algorithms and internal construction of registered implementations."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import partial
from typing import Protocol, runtime_checkable

from benchmax.config import ConfigValue, ResolvedEntry
from benchmax.core import Game
from benchmax.policy import PolicyProfile


@runtime_checkable
class TrainingFunction(Protocol):
    """A callable performing one update of caller-owned state."""

    def __call__(self, game: Game, *, seed: int) -> None: ...


class Algorithm:
    """Base for stateful algorithms. One call performs one update.

    Pass the subclass to train(); its constructor receives the game and seed.
    Implement policy_snapshot to enable evaluation, checkpoints and a final
    returned policy. close releases optional resources.
    """

    steps: int | None = None
    frames: int | None = None

    @property
    def name(self) -> str:
        """Name recorded with the trained policy; defaults to the class name."""
        return type(self).__name__

    def __init__(self, game: Game, *, seed: int) -> None:
        self.game, self.seed = game, seed

    def __call__(self) -> None:
        """Perform one training update. ``train`` calls this once per step."""
        raise NotImplementedError("implement one training update in __call__")

    def policy_snapshot(self) -> PolicyProfile:
        """Return the current strategies as a frozen policy profile.

        ``train`` calls this for scheduled evaluations, checkpoints and the final result, so the profile must not
        change when training continues. Copy mutable arrays the profile reads.
        """
        raise NotImplementedError("this algorithm does not provide policy snapshots")

    @classmethod
    def _supports_snapshots(cls) -> bool:
        return cls.policy_snapshot is not Algorithm.policy_snapshot

    def _resolve_steps(self, steps: int | None) -> int:
        count = self.steps if steps is None else steps
        if type(count) is not int or count <= 0:
            raise ValueError("provide steps or set Algorithm.steps to a positive integer")
        return count

    def close(self) -> None:
        """Release resources such as environments or devices. ``train`` calls this when training ends."""


class _FrameBudgetAlgorithm(Algorithm):
    """A learner whose ``steps`` is the most updates its ``total_frames`` budget allows."""

    def _resolve_steps(self, steps: int | None) -> int:
        count = super()._resolve_steps(steps)
        if count > self.steps:
            raise ValueError("steps exceeds the configured frame budget; increase total_frames instead")

        return count


class _UpdateFunction(Algorithm):
    """Runs a plain ``update(game, *, seed)`` callable, which owns its state, as a learner without snapshots."""

    def __init__(self, game: Game, *, seed: int, update: TrainingFunction) -> None:
        super().__init__(game, seed=seed)
        self.update = update

    def __call__(self) -> None:
        return self.update(self.game, seed=self.seed)


@dataclass(frozen=True, slots=True)
class RegisteredAlgorithm:
    """A loaded implementation and its configuration. Each training run creates a fresh learner."""

    _origin: ResolvedEntry
    _implementation: partial[Algorithm] = field(repr=False, compare=False)
    total_frames: int | None = None
    device: str = "auto"
    verbose: bool = True

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented

        # Recipes retain exact provenance; resolved entries compare effective settings.
        return (self._origin, self._origin._overrides_json, self.total_frames, self.device, self.verbose) == (
            other._origin, other._origin._overrides_json, other.total_frames, other.device, other.verbose
        )

    @property
    def name(self) -> str:
        """Registered name the algorithm was loaded from, such as ``"cfr"`` or ``"presets.ippo_kuhn_poker"``."""
        return self._origin.name

    @property
    def backend(self) -> str:
        """Native backend the implementation runs on, such as ``"numpy"``, ``"jax"`` or ``"torch"``."""
        from benchmax.registry import _backend_of

        return _backend_of(self.name, self._origin.configuration)

    @property
    def configuration(self) -> dict[str, ConfigValue]:
        """Resolved constructor arguments, including explicit execution controls."""
        return self._origin.configuration | self._controls

    @property
    def _controls(self) -> dict[str, ConfigValue]:
        return _training_controls(self.total_frames, self.device, self.verbose)

    def __repr__(self) -> str:
        return f"RegisteredAlgorithm(name={self.name!r}, configuration={self.configuration!r})"

    def _create(self, game: Game, *, seed: int) -> Algorithm:
        self._require_game(game)
        return self._implementation(game, seed=seed)

    def _require_game(self, game: Game) -> None:
        """Reject a game that selects another backend, or a registry that changed since loading."""
        from benchmax.registry import _resolve_algorithm

        resolved, _ = _resolve_algorithm(self.name, self._origin.overrides | self._controls, game.backend)
        if resolved.configuration != self.configuration:
            raise ValueError(f"algorithm {self.name!r} resolves differently for this game or its configuration "
                             "has changed; call load_algorithm(..., game=game) again")

    def best_response(self, game, opponents, player, *, seed, checkpoint_frames=(), on_checkpoint=None, **options):
        """Train one player's response against fixed opponent policies.

        ``options`` are backend-specific, such as an ``initial_policy`` to start from.
        """
        response = getattr(self._implementation.func, "best_response", None)
        if not callable(response):
            raise TypeError("algorithm does not support best-response training; otherwise supply response_profiles")

        return response(game, opponents, player, seed=seed, checkpoint_frames=checkpoint_frames,
                        on_checkpoint=on_checkpoint, **options, **self._implementation.keywords)


def load_algorithm(
    name: str, *, game: Game | None = None, total_frames: int | None = None, device: str = "auto", verbose: bool = True,
    **overrides: ConfigValue
) -> RegisteredAlgorithm:
    """Load and validate an implementation without creating a learner or initializing model parameters.

    Automatic backend selection requires a game; alternatively pass an explicit
    backend override. Overrides are kept as given, and the resolved configuration
    names the selected backend. Missing dependencies and invalid provider settings
    fail here. To defer loading to an execution target, submit a job using the algorithm name.

    ``params`` contains algorithm hyperparameters. PPO and BenchMARL accept execution
    options under ``backend_params``, keyed by backend, for example
    ``backend_params={"torch": {"cuda_graphs": False, "torch_threads": 2}}``.
    Only the selected backend's options apply; unknown options for that backend are rejected.
    ``cuda_graphs``, ``torch_threads``, and ``matmul_precision`` belong in the Torch mapping,
    not at the top level. Each training run constructs a fresh learner from the loaded implementation.
    """
    from benchmax.registry import _ALGORITHMS, _backend_of, _resolve_algorithm

    if not isinstance(name, str) or not name:
        raise TypeError("algorithm must be a non-empty string")

    if game is not None and not isinstance(game, Game):
        raise TypeError("game must be a BenchMAX Game")

    _validate_training_controls(total_frames=total_frames, device=device, verbose=verbose)
    resolved, selected = _resolve_algorithm(name, overrides, None if game is None else game.backend)
    if _backend_of(name, resolved.configuration) == "unknown":
        raise ValueError(f"algorithm {name!r} does not declare an execution backend")

    implementation = _ALGORITHMS.load(name, **(selected | _training_controls(total_frames, device, verbose)))
    origin = ResolvedEntry(resolved.group, resolved.name, resolved.configuration, overrides=overrides)
    return RegisteredAlgorithm(origin, implementation, total_frames, device, verbose)


def _training_controls(total_frames: int | None, device: str, verbose: bool) -> dict[str, ConfigValue]:
    settings: dict[str, ConfigValue] = {}
    if total_frames is not None:
        settings["total_frames"] = total_frames

    if device != "auto":
        settings["device"] = device

    if not verbose:
        settings["verbose"] = False

    return settings


def _validate_training_controls(*, total_frames: object, device: object, verbose: object) -> None:
    if total_frames is not None and (
        not isinstance(total_frames, int) or isinstance(total_frames, bool) or total_frames <= 0
    ):
        raise ValueError("total_frames must be a positive integer")

    if not isinstance(device, str) or not device:
        raise TypeError("device must be a non-empty string")

    if not isinstance(verbose, bool):
        raise TypeError("verbose must be a bool")


def _backend_options(backend_params, backend, *, supported_backends=None):
    """Select one backend's options while keeping automatic requests portable."""
    if backend_params is None:
        return {}

    if not isinstance(backend_params, Mapping) or any(
        not isinstance(name, str) or not isinstance(options, Mapping) for name, options in backend_params.items()
    ):
        raise TypeError("backend_params must map backend names to option mappings")

    if supported_backends is not None:
        unknown = set(backend_params) - set(supported_backends)
        if unknown:
            raise ValueError(f"unknown backend_params backends: {sorted(unknown)}")

    return dict(backend_params.get(backend, {}))
