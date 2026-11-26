"""Discovery and loading of the games, algorithms, and evaluators BenchMAX ships.

The groups are resolved by the same machinery, whose rules are
documented in ``conf/README.md``.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

from omegaconf import DictConfig, OmegaConf

from benchmax.config import ConfigGroup, ConfigValue, _resolve, entry_definition, is_provider_entry
from benchmax.core import Game
from benchmax.evaluation._base import evaluator_configuration, is_evaluator_instance, validate_evaluations
from benchmax.providers import PROVIDERS, get_backend, require_provider

if TYPE_CHECKING:
    from benchmax.config import ResolvedEntry
    from benchmax.evaluation import Evaluator

_GAMES: ConfigGroup[Game] = ConfigGroup("game", Game, references={"evaluator": "evaluator"})
_EVALUATORS: ConfigGroup[Evaluator] = ConfigGroup("evaluator", "benchmax.evaluation.Evaluator")

#: Algorithm entries validate options and bind them to a concrete learner constructor.
_ALGORITHMS: ConfigGroup[partial] = ConfigGroup("algorithm", partial)


def _provider_of(name: str, config: DictConfig) -> str:
    """Which library implements this entry."""
    declared = config.get("provider")
    if isinstance(declared, str):
        return declared

    if is_provider_entry(name):
        return name.partition(".")[0]

    target = str(config.get("_target_", ""))

    for provider in PROVIDERS:
        if f"integrations.{provider}." in target:
            return provider

    return "benchmax"


def _backend_of(name: str, config) -> str:
    """An implementation may override its provider's default backend."""
    return str(config.get("backend") or get_backend(_provider_of(name, config)))


def _resolve_algorithm(
    name: str, overrides: Mapping[str, ConfigValue], game_backend: str | None
) -> tuple[ResolvedEntry, dict[str, ConfigValue]]:
    """Resolve an algorithm for a game's backend, returning its snapshot and the overrides that build it.

    An automatic backend becomes JAX for JAX games and Torch otherwise, so the snapshot names what runs.
    """
    overrides = dict(overrides)
    resolved = _ALGORITHMS.resolve(name, **overrides)
    if _backend_of(name, resolved.configuration) != "auto":
        return resolved, overrides

    if game_backend is None:
        raise ValueError("automatic backend selection requires game=... or an explicit backend='jax' or 'torch'")

    overrides["backend"] = "jax" if game_backend == "jax" else "torch"
    return _ALGORITHMS.resolve(name, **overrides), overrides


def _inspect_entry(group: str, name: str) -> dict[str, Any]:
    """Describe an entry without building it, locally or on a target.

    Implementation modules may expose availability_error(config) to check deferred dependencies.
    """
    report = {"name": name, "group": group, "config": None, "definition": {}, "provider": "benchmax",
              "available": False, "error": "", "python": sys.executable, "workspace": str(Path.cwd()),
              "scope": "local execution environment; GPU/runtime capacity is not tested"}
    try:
        if any(part.startswith("_") for part in name.split(".")):
            raise ValueError(f"{group} configuration {name!r} is not selectable")
        config = _resolve(group, name)
    except ValueError as error:
        return {**report, "error": str(error)}
    except ModuleNotFoundError as error:
        return {**report, "config": {}, "error": str(error)}

    provider = _provider_of(name, config)
    report.update(config=OmegaConf.to_container(config, resolve=True), provider=provider,
                  definition=OmegaConf.to_container(entry_definition(group, name), resolve=True))
    try:
        if provider in PROVIDERS:
            source = require_provider(provider)
            provider_module = source.implementation_for(group)
            if provider_module is not None:
                entries = importlib.import_module(provider_module).available_entries()
                entry = config[source.entry_key]
                if entry not in entries:
                    return {**report, "error": f"unknown {provider} {group} {entry!r}"}

        module, _, attribute = str(config["_target_"]).rpartition(".")
        implementation = importlib.import_module(module)
        if not callable(getattr(implementation, attribute)):
            raise TypeError(f"{group} implementation {config['_target_']!r} is not callable")

        check = getattr(implementation, "availability_error", None)
        if check is not None and (error := check(config)):
            return {**report, "error": error}
    except ModuleNotFoundError as error:
        extra = PROVIDERS[provider].extra if provider in PROVIDERS else None
        install = f"benchmax[{extra}]" if extra else "benchmax"
        return {**report, "error": f"{error}. Install {install} in the inspected Python environment."}

    return {**report, "available": True}


def list_available_games() -> list[str]:
    """Return the names of loadable games in sorted order.

    Includes bare names, provider entries that have a configuration, and the
    games implemented in BenchMAX. Provider entries without a configuration are
    loadable but not listed, since a provider may supply hundreds.
    """

    return _GAMES.names()


def list_available_algorithms() -> list[str]:
    """Return the names of bundled training algorithms in sorted order.

    Listing does not require the training dependencies to be installed.
    """

    return _ALGORITHMS.names()


# Only the evaluator keyword accepts a live instance. Other overrides are configuration values.
@overload
def load_game(
    name: str, *, evaluator: Evaluator | Mapping[str, Evaluator | ConfigValue], **overrides: ConfigValue
) -> Game: ...


@overload
def load_game(name: str, **overrides: ConfigValue) -> Game: ...


def load_game(name: str, **overrides: Any) -> Game:
    """Create a game from its configuration.

    Args:
        name: A bare name such as ``"kuhn_poker"``, a provider entry such as
            ``"openspiel.leduc_poker"``, or the name of a game BenchMAX
            configures itself.
        overrides: Configuration keys to replace, such as ``params={"board_size": 4}``.
            ``evaluator`` accepts a registered name, configuration, evaluator instance,
            or a mapping of labels to those selections.
            Use instances with ``submit=False`` and omit ``output`` when evaluating.
            Pass ``evaluator=None`` to disable the configured evaluator.

    Returns:
        The configured game.

    Raises:
        TypeError: If ``name`` is not a string.
        ValueError: If no game has that name.
        FixedParameterError: If an override changes a parameter this game's
            name depends on.
        ImportError: If the named provider is not installed.
    """

    local_evaluator = None
    if "evaluator" in overrides:
        evaluator = overrides["evaluator"]
        if isinstance(evaluator, Mapping) and not {"name", "_use_"} & evaluator.keys():
            instances = {label for label, value in evaluator.items() if is_evaluator_instance(value)}
            if instances:
                validate_evaluations(None, evaluator, 1, allow_config=True)
                local_evaluator = evaluator
                overrides["evaluator"] = {label: value for label, value in evaluator.items() if label not in instances} or None
        else:
            overrides["evaluator"] = evaluator_configuration(evaluator, allow_config=True)
            if overrides["evaluator"] is None:
                local_evaluator = evaluator

    game, resolved = _GAMES.load_resolved(name, **overrides)
    # A detached job must reconstruct the exact registered entry rather than
    # guess from Game.name, which custom games may share. This private origin
    # is deliberately structural and contains no execution machinery.
    game._benchmax_origin = resolved
    # Portable evaluation must reproduce the configured evaluator exactly.
    # Record the configured evaluator before attaching an instance for direct calls.
    game._benchmax_configured_evaluator = game.evaluator
    if isinstance(local_evaluator, Mapping):
        configured = game.evaluator or {}
        game.evaluator = {label: configured.get(label, value) for label, value in local_evaluator.items()}
    elif local_evaluator is not None:
        game.evaluator = local_evaluator
    return game


def load_evaluator(name: str, **overrides: ConfigValue) -> Evaluator:
    """Create a registered evaluator with optional constructor overrides.

    For example, ``load_evaluator("discounted_nash_gap", method="policy_iteration")``.
    Evaluator objects can be passed to local ``game.evaluate`` calls; use their
    registered names or JSON configurations for saved and submitted evaluations.
    """
    return _EVALUATORS.load(name, **overrides)
