"""Evaluator contracts, selection, and compatibility checks."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

if TYPE_CHECKING:
    from benchmax.core import Game
    from benchmax.policy import PolicyProfile


_GameT_contra = TypeVar("_GameT_contra", contravariant=True)


class IncompatibleEvaluatorError(TypeError):
    """Raised when an evaluator cannot serve the game passed to it.

    BenchMAX's evaluators raise this when evaluation starts if the game does
    not provide the semantics or data they require.
    """


@runtime_checkable
class Evaluator(Protocol[_GameT_contra]):
    """Contract implemented by evaluation backends.

    Evaluators are composed onto a game rather than inherited by it, so the
    same game can be evaluated by different methods and the same method can
    serve many games. Which evaluator a game uses is part of its configuration.

    An evaluator may be expensive to construct. Any such cost belongs inside
    the evaluator and must be deferred until :meth:`evaluate` is first called,
    so that merely loading a game stays cheap.

    Compatibility checks belong to the implementation of :meth:`evaluate`.
    """

    def evaluate(self, game: _GameT_contra, policy_profile: PolicyProfile) -> dict[str, Any]:
        """Return metrics for a fixed policy profile.

        Args:
            game: The game being evaluated. Evaluators may read whatever the
                game exposes. OpenSpiel evaluators require ``spiel_game``.
            policy_profile: Fixed batched strategies for every player.

        Returns:
            Metrics dictionary.
        """

        ...


def require_undiscounted(game: Game, evaluator: str) -> None:
    """Reject a discounted game for an evaluator that sums rewards undiscounted.

    Raises:
        IncompatibleEvaluatorError: If ``game`` declares a discount factor.
    """

    if game.discount is not None:
        raise IncompatibleEvaluatorError(
            f"{evaluator} computes undiscounted episodic returns, but "
            f"{game.name!r} declares discount={game.discount!r}; its "
            "equilibrium is defined by the discounted objective"
        )


def require_discounted(game: Game, evaluator: str) -> None:
    """Reject an undiscounted game for an evaluator that needs a discount factor.

    Raises:
        IncompatibleEvaluatorError: If ``game`` declares no discount factor.
    """

    if game.discount is None:
        raise IncompatibleEvaluatorError(
            f"{evaluator} computes discounted value, but {game.name!r} "
            "declares no discount factor; its objective is the undiscounted "
            "episodic return"
        )


def _name_and_overrides(config):
    if isinstance(config, str):
        return config, {}
    overrides = dict(config)
    return overrides.pop('name'), overrides


def is_evaluator_instance(value):
    return not isinstance(value, type) and callable(getattr(value, "evaluate", None))


def evaluator_configuration(value, *, portable=False, allow_config=False):
    """Return a detached registered selection, or None for a local object."""
    if isinstance(value, str):
        if not value:
            raise ValueError("evaluator name must be non-empty")
        return value
    if isinstance(value, Mapping):
        if allow_config:
            return value
        if 'name' not in value:
            raise ValueError("evaluator configuration requires a registered 'name'")
        from benchmax.execution.specs import EntrySpec

        entry = EntrySpec(*_name_and_overrides(value))
        return {'name': entry.name, **entry.overrides}
    if value is None:
        return None
    if not is_evaluator_instance(value):
        raise TypeError("expected a registered evaluator name, configuration, or evaluator instance")
    if portable:
        raise ValueError("Use submit=False with an evaluator instance, and omit output when calling game.evaluate(). "
                         "Pass a registered name or configuration for submitted jobs or durable evaluation results.")
    return None


def evaluator_entry(value):
    from benchmax.execution.specs import EntrySpec

    config = evaluator_configuration(value, portable=True)
    if config is None:
        raise ValueError("portable evaluation requires a registered name or configuration")
    return EntrySpec.create('evaluator', *_name_and_overrides(config))


def evaluator_entries(evaluators):
    """Return labelled portable entries for named evaluations, or None."""
    if evaluators is None:
        return None
    return tuple((name, evaluator_entry(value)) for name, value in evaluators.items())


def resolve_evaluator(value):
    # The registry imports Game, whose module imports this one.
    from benchmax.registry import load_evaluator

    config = evaluator_configuration(value)
    if config is None:
        return value
    name, overrides = _name_and_overrides(config)
    return load_evaluator(name, **overrides)


def validate_evaluations(evaluator, evaluators, max_workers, *, portable=False, allow_config=False):
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    if evaluators is not None:
        if evaluator is not None:
            raise ValueError("evaluator and evaluators are mutually exclusive")
        if not isinstance(evaluators, Mapping) or not evaluators:
            raise ValueError("evaluators must be a nonempty mapping")
        if any(not isinstance(name, str) or not name.strip() for name in evaluators):
            raise ValueError("evaluation labels must be nonempty strings")
        values = list(evaluators.values())
        if any(value is None for value in values):
            raise ValueError("each named evaluation must select an evaluator")
    else:
        values = [evaluator] if evaluator is not None else []
    objects = []
    for value in values:
        if evaluator_configuration(value, portable=portable, allow_config=allow_config) is None:
            objects.append(value)
    if max_workers > 1 and len({id(value) for value in objects}) != len(objects):
        raise ValueError("parallel evaluations must use distinct evaluator instances")


def evaluate_many(game, policy, evaluators, max_workers):
    # Resolve all selections before starting any expensive evaluation.
    selected = [(name, resolve_evaluator(value)) for name, value in evaluators.items()]

    def run(item):
        name, evaluator = item
        try:
            return name, evaluator.evaluate(game, policy)
        except Exception as error:
            error.add_note(f"Evaluation {name!r} failed")
            raise

    if max_workers == 1:
        return dict(map(run, selected))
    with ThreadPoolExecutor(max_workers=min(max_workers, len(selected))) as executor:
        return dict(executor.map(run, selected))
