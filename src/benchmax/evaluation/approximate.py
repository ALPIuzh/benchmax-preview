"""Budgeted best-response search with sampled or model-based return evaluation."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from array_api_compat import array_namespace, device

from benchmax._rollout import episode_returns
from benchmax.core import Game
from benchmax.evaluation._base import IncompatibleEvaluatorError, require_undiscounted
from benchmax.evaluation.matrix import _query_policy
from benchmax.games.matrix import MatrixGame, TwoPlayerZeroSumMatrixGame
from benchmax.games.tabular.game import TabularZeroSumMarkovGame
from benchmax.games.tabular.solver import profile_value
from benchmax.policy import PolicyProfile, PolicyProfileLike, _as_policy_profile
from benchmax.seeding import SEED_SCHEME, derive_seed, validate_seed
from benchmax.types import Player

if TYPE_CHECKING:
    from benchmarl.experiment import Experiment

    from benchmax.training.algorithm import RegisteredAlgorithm

_STREAM = "approximate-exploitability"
_GROUP_VALUES = ("sum", "mean")

#: Sampled returns for one profile, optionally with one player replaced: ``(player, policy)``.
_Returns = Callable[..., np.ndarray]


def _deviation(reference: PolicyProfile, response: PolicyProfile, player: Player) -> PolicyProfile:
    return PolicyProfile(lambda p, obs, actions, mask: (response if p == player else reference).probabilities(p, obs, actions, mask))


def _greedy(profile: PolicyProfile) -> PolicyProfile:
    def policy(player, observations, actions, mask):
        probabilities = profile(player, observations, actions, mask)
        xp = array_namespace(probabilities)
        columns = xp.arange(probabilities.shape[-1], device=device(probabilities))
        return xp.astype(columns == xp.argmax(probabilities, axis=-1, keepdims=True), probabilities.dtype)

    return PolicyProfile(policy)


def _is_two_player_zero_sum(game: Game) -> bool:
    spiel = getattr(game, "spiel_game", None)
    return len(game.players) == 2 and (
        isinstance(game, (TwoPlayerZeroSumMatrixGame, TabularZeroSumMarkovGame))
        or getattr(game, "is_zero_sum", False) is True
        or spiel is not None
        and spiel.get_type().utility.name == "ZERO_SUM"
    )


@dataclass
class _Search:
    """The response selected for each player; ``None`` keeps the reference."""

    selected: dict[Any, Any]
    sources: dict[Any, str]
    modes: dict[Any, str]
    seeds: dict[Any, int | None]
    frames: dict[Any, int | None]
    checkpoints: dict[Any, int]
    actual_training_frames: int


class ApproximateExploitabilityEvaluator:
    """Approximate unilateral deviation gains from trained or supplied best responses.

    Each player's response trains against the other players' frozen policies. Validation selects among
    checkpoints, their greedy variants and the reference, and validation and testing play every profile on
    shared episode seeds. Every game reports NashConv and Nash gap; two-player zero-sum games, including PGX
    games configured as zero-sum, also report exploitability. Sampling errors ignore response suboptimality.

    Responses start from random weights. ``warm_start`` starts them from the evaluated actors, ``initial_policy``
    from another trained policy's actors, and ``initial_critics`` adds BenchMARL PPO critics. A BenchMARL
    starting policy's training record replaces ``algorithm`` and ``params``. ``backend_params`` holds backend
    options, for example ``{"torch": {"cuda_graphs": False}}``. JAX responses need a ``JAXPolicy`` reference.

    Matrix games are scored from their payoffs and tabular games by their solver; ``training_reset_horizon``
    truncates tabular training episodes. Other episodes must end within ``game.max_episode_steps``.
    :meth:`evaluate_experiment` evaluates a BenchMARL task with one player per group.
    """

    def __init__(
        self,
        *,
        algorithm: str = "benchmarl.ippo",
        total_frames: int = 100_000,
        restarts: int = 1,
        checkpoints: int = 4,
        greedy: bool = True,
        per_player_metrics: bool = False,
        episodes: int = 1_000,
        validation_episodes: int = 256,
        batch_size: int = 128,
        seed: int = 0,
        device: str = "auto",
        backend_params: Mapping[str, Mapping[str, Any]] | None = None,
        params: Mapping[str, Any] | None = None,
        response_profiles: Mapping[Player, PolicyProfileLike] | None = None,
        warm_start: bool = False,
        initial_policy: PolicyProfile | None = None,
        initial_critics: Mapping[Player, Mapping[str, Any]] | None = None,
        training_reset_horizon: int | None = None,
        deterministic_reference: bool = False,
        group_value: str = "sum",
        verbose: bool = False,
    ) -> None:
        for name, value in (
            ("total_frames", total_frames),
            ("restarts", restarts),
            ("checkpoints", checkpoints),
            ("episodes", episodes),
            ("validation_episodes", validation_episodes),
            ("batch_size", batch_size),
            ("training_reset_horizon", 1 if training_reset_horizon is None else training_reset_horizon),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < (2 if name == "episodes" else 1):
                raise ValueError(f"{name} must be an integer >= {2 if name == 'episodes' else 1}")
        for name, value in (
            ("greedy", greedy), ("per_player_metrics", per_player_metrics), ("warm_start", warm_start),
            ("deterministic_reference", deterministic_reference), ("verbose", verbose),
        ):
            if not isinstance(value, bool):
                raise TypeError(f"{name} must be a bool")
        if group_value not in _GROUP_VALUES:
            raise ValueError(f"group_value must be one of {_GROUP_VALUES}")
        if initial_policy is not None and (warm_start or response_profiles is not None):
            raise ValueError("initial_policy cannot be combined with warm_start or response_profiles")
        if initial_critics is not None and not (warm_start or initial_policy is not None):
            raise ValueError("initial_critics require warm_start or initial_policy")
        self.seed = validate_seed(seed)
        self.algorithm, self.total_frames, self.restarts = algorithm, total_frames, restarts
        self.checkpoints, self.greedy, self.per_player_metrics = checkpoints, greedy, per_player_metrics
        self.episodes, self.validation_episodes, self.batch_size = episodes, validation_episodes, batch_size
        self.device = device
        self.params = params
        self.backend_params = backend_params
        self.warm_start, self.initial_policy, self.initial_critics = warm_start, initial_policy, initial_critics
        self.training_reset_horizon = training_reset_horizon
        self.deterministic_reference, self.group_value, self.verbose = deterministic_reference, group_value, verbose
        self._provided = response_profiles
        self.responses: dict[Any, Any] = {}

    def _returns(self, game: Game, profile: PolicyProfile, episodes: int, *stream: str | int) -> np.ndarray:
        """Return sampled episodes, or one exact expectation for a matrix game or tabular model."""
        if isinstance(game, MatrixGame):
            policies = _query_policy(game, profile)
            values = []
            for player in game.players:
                value = game.rewards[player]
                for other in reversed(game.players):
                    value = value @ policies[other]
                values.append(float(value))
            return np.asarray([values])
        if isinstance(game, TabularZeroSumMarkovGame):
            policies = game._policy_tables(profile)
            value = profile_value(
                game.transitions,
                game.payoffs,
                policies[0],
                policies[1],
                game.initial_state_distribution,
                game.discount,
            )
            return np.asarray([[value, -value]])
        return episode_returns(
            game,
            profile,
            episodes=episodes,
            batch_size=self.batch_size,
            seed=derive_seed(self.seed, _STREAM, *stream),
        )

    def evaluate(self, game: Game, policy_profile: PolicyProfile) -> dict[str, Any]:
        """Estimate each player's gain from deviating to a trained or supplied response.

        Returns:
            ``approximate_nash_conv``, each player's response return, and the source, checkpoint and seed of every
            selected response. Two-player zero-sum games add ``approximate_exploitability`` and its sampling
            standard error, and report ``approximate_nash_gap`` and per-player improvements only with
            ``per_player_metrics``; other games always report them.

        Raises:
            ValueError: If ``response_profiles`` or ``initial_critics`` do not cover exactly the game's players.
            IncompatibleEvaluatorError: If the game has fewer than two players or is discounted without being a
                tabular Markov game, or if ``training_reset_horizon`` is set for a non-tabular game.
        """
        exact_returns = isinstance(game, (MatrixGame, TabularZeroSumMarkovGame))
        if not isinstance(game, TabularZeroSumMarkovGame):
            require_undiscounted(game, "approximate_exploitability")
            if self.training_reset_horizon is not None:
                raise IncompatibleEvaluatorError("training_reset_horizon applies only to tabular Markov games")
        if len(game.players) < 2:
            raise IncompatibleEvaluatorError("approximate_exploitability requires at least two players")
        zero_sum = _is_two_player_zero_sum(game)
        for name, mapping in (("response_profiles", self._provided), ("initial_critics", self.initial_critics)):
            if mapping is not None and set(mapping) != set(game.players):
                raise ValueError(f"{name} must contain exactly the game's players")

        base_profile = _as_policy_profile(policy_profile)
        start = base_profile if self.warm_start else self.initial_policy
        trainer, algorithm = (None, None) if self._provided is not None else self._response_trainer(game, start)
        reference = _greedy(base_profile) if self.deterministic_reference else base_profile

        def returns(deviation: tuple[Player, PolicyProfile] | None, episodes: int, *stream: str | int) -> np.ndarray:
            profile = reference if deviation is None else _deviation(reference, deviation[1], deviation[0])
            return self._returns(game, profile, episodes, *stream)

        def candidates(response: PolicyProfile) -> dict[str, PolicyProfile]:
            return {"stochastic": response, **({"greedy": _greedy(response)} if self.greedy else {})}

        train = None
        if trainer is not None:
            options = {} if start is None else {"initial_policy": start}
            opponents = reference
            if self.deterministic_reference and trainer.backend == "jax":
                opponents = base_profile
                options["deterministic_opponents"] = True
            if self.training_reset_horizon is not None:
                options["reset_horizon"] = self.training_reset_horizon

            def train(player, *, seed, checkpoint_frames, on_checkpoint):
                critic = {} if self.initial_critics is None else {"initial_critic": self.initial_critics[player]}
                trainer.best_response(
                    game, opponents, player, seed=seed, checkpoint_frames=checkpoint_frames,
                    on_checkpoint=on_checkpoint, **options, **critic,
                )

        provided = None if self._provided is None else {
            player: _as_policy_profile(response) for player, response in self._provided.items()
        }
        search = self._search(game.players, returns, candidates, train, provided=provided)
        response_returns, baseline = self._test(
            game.players, returns, search, need_baseline=self.per_player_metrics or not zero_sum,
        )
        self.responses = {
            player: reference if response is None else response for player, response in search.selected.items()
        }
        if zero_sum:
            metrics = self._zero_sum_metrics(game.players, search, response_returns, baseline, exact=exact_returns)
        else:
            metrics = self._nash_conv_metrics(game.players, response_returns, baseline, exact=exact_returns)
        return {
            **metrics,
            **self._search_metadata(search, algorithm=algorithm),
            "return_estimation": "exact_model" if exact_returns else "monte_carlo",
            "training_reset_horizon": self.training_reset_horizon,
            "discount": game.discount,
            "episodes_per_profile": 0 if exact_returns else self.episodes,
            "validation_episodes_per_candidate": 0 if exact_returns else self.validation_episodes,
            "seed": self.seed,
            "seed_scheme": SEED_SCHEME,
        }

    def evaluate_experiment(self, reference: Experiment | str | os.PathLike[str]) -> dict[str, Any]:
        """Evaluate a BenchMARL experiment or checkpoint; group values sum or average agents' undiscounted returns.

        Responses train with the experiment's algorithm and discount, and ``warm_start`` copies actors and critics.
        Exploitability is not reported, because task rewards are not validated as zero-sum.
        """
        settings = (self._provided, self.initial_policy, self.initial_critics, self.training_reset_horizon)
        if any(setting is not None for setting in settings):
            raise ValueError("response_profiles, initial_policy, initial_critics and training_reset_horizon apply to games")

        from benchmax.integrations.benchmarl.best_response import _TaskBackend

        with _TaskBackend.open(reference, self) as backend:
            search = self._search(backend.groups, backend.returns, backend.candidates, backend.train)
            response_returns, baseline = self._test(backend.groups, backend.returns, search, need_baseline=True)
            algorithm, group_sizes = backend.algorithm, backend.group_sizes
        self.responses = {group: response for group, response in search.selected.items() if response is not None}
        return {
            **self._nash_conv_metrics(tuple(group_sizes), response_returns, baseline, exact=False),
            **self._search_metadata(search, algorithm=algorithm),
            "group_sizes": group_sizes,
            "group_value": self.group_value,
            "return_estimation": "monte_carlo",
            "episodes_per_profile": self.episodes,
            "validation_episodes_per_candidate": self.validation_episodes,
            "seed": self.seed,
            "seed_scheme": SEED_SCHEME,
        }

    def _response_trainer(self, game: Game, start: PolicyProfile | None) -> tuple[RegisteredAlgorithm, str]:
        """Load the response algorithm; a BenchMARL starting policy's training record replaces it."""
        from benchmax.training.algorithm import load_algorithm

        controls = {"total_frames": self.total_frames, "device": self.device, "verbose": self.verbose}
        if self.backend_params is not None:
            controls["backend_params"] = self.backend_params

        params = {} if self.params is None else {"params": self.params}
        trainer = load_algorithm(self.algorithm, game=game, **controls, **params)
        training = getattr(start, "_portable_training", None)
        # JAX responses take the reference's width. BenchMARL needs the reference's own model.
        if training is None or trainer.backend == "jax":
            return trainer, self.algorithm

        settings = training.algorithm.overrides
        backend = (training.algorithm.resolved or {}).get("backend")
        if backend not in (None, "auto"):
            settings["backend"] = backend

        return load_algorithm(training.algorithm.name, game=game, **settings | controls), training.algorithm.name

    def _search(
        self, players: tuple[Any, ...], returns: _Returns, candidates: Callable[[Any], Mapping[str, Any]],
        train: Callable[..., None] | None, *, provided: Mapping[Any, Any] | None = None,
    ) -> _Search:
        """Select each player's response among checkpoints and the reference, by validation return."""
        validation = returns(None, self.validation_episodes, "validation").mean(axis=0)
        search = _Search({}, {}, {}, {}, {}, dict.fromkeys(players, 0), 0)
        # Geometric spacing spends most of the budget learning, while retaining
        # useful early responses. The final completed update is always included.
        checkpoint_frames = tuple(sorted({
            max(1, (self.total_frames + (1 << i) - 1) // (1 << i)) for i in range(self.checkpoints)
        }))
        for column, player in enumerate(players):
            search.selected[player], search.seeds[player], search.sources[player] = None, None, "reference"
            search.modes[player], search.frames[player] = "reference", None
            best = validation[column]
            for restart in range(self.restarts if train is not None else 1):
                training_seed = derive_seed(self.seed, _STREAM, "training", player, restart)
                seen_frames = 0

                def select(
                    response: Any, frames: int, *, player=player, column=column, training_seed=training_seed,
                ) -> None:
                    nonlocal best, seen_frames
                    seen_frames = frames
                    search.checkpoints[player] += 1
                    for mode, candidate in candidates(response).items():
                        score = returns((player, candidate), self.validation_episodes, "validation")[:, column].mean()
                        if score > best:
                            best = score
                            search.selected[player] = candidate
                            search.seeds[player] = training_seed if train is not None else None
                            search.sources[player] = "trained" if train is not None else "provided"
                            search.modes[player] = mode
                            search.frames[player] = frames if train is not None else None

                if train is not None:
                    train(player, seed=training_seed, checkpoint_frames=checkpoint_frames, on_checkpoint=select)
                    search.actual_training_frames += seen_frames
                else:
                    select(provided[player], 0)
        return search

    def _test(
        self, players: tuple[Any, ...], returns: _Returns, search: _Search, *, need_baseline: bool,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Return each selected response's test returns and, when needed, the reference's, on shared episodes."""
        baseline = None
        if need_baseline or "reference" in search.sources.values():
            baseline = returns(None, self.episodes, "test")
        samples = [
            baseline[:, column] if search.sources[player] == "reference"
            else returns((player, search.selected[player]), self.episodes, "test")[:, column]
            for column, player in enumerate(players)
        ]
        return np.column_stack(samples), baseline

    def _zero_sum_metrics(
        self, players: tuple[Player, ...], search: _Search, response_returns: np.ndarray,
        baseline: np.ndarray | None, *, exact: bool,
    ) -> dict[str, Any]:
        means = response_returns.mean(axis=0)
        raw_exploitability = float(means.sum() / 2)
        reference_only = all(source == "reference" for source in search.sources.values())
        # Both responses play the same episodes, so their returns are paired.
        standard_error = (
            0.0 if exact or reference_only
            else float(response_returns.sum(axis=1).std(ddof=1) / np.sqrt(self.episodes) / 2)
        )
        metrics = {
            "approximate_exploitability": max(0.0, raw_exploitability),
            "approximate_nash_conv": max(0.0, 2 * raw_exploitability),
            "raw_approximate_exploitability": raw_exploitability,
        }
        if self.per_player_metrics:
            gains = response_returns - baseline
            raw = gains.mean(axis=0)
            errors = np.zeros(2) if exact else gains.std(axis=0, ddof=1) / np.sqrt(self.episodes)
            metrics.update({
                "expected_returns": dict(zip(players, baseline.mean(axis=0).tolist(), strict=True)),
                "player_improvements": dict(zip(players, np.maximum(0, raw).tolist(), strict=True)),
                "raw_player_improvements": dict(zip(players, raw.tolist(), strict=True)),
                "player_improvement_standard_errors": dict(zip(players, errors.tolist(), strict=True)),
                "approximate_nash_gap": float(max(0, raw.max())),
            })
        return {
            **metrics,
            "response_returns": dict(zip(players, means.tolist(), strict=True)),
            "raw_exploitability_standard_error": standard_error,
        }

    def _nash_conv_metrics(
        self, players: tuple[Any, ...], response_returns: np.ndarray, baseline: np.ndarray, *, exact: bool,
    ) -> dict[str, Any]:
        gains = response_returns - baseline
        raw = gains.mean(axis=0)
        errors = np.zeros(len(players)) if exact else gains.std(axis=0, ddof=1) / np.sqrt(self.episodes)
        # As in deviation_metrics, NashConv sums the nonnegative improvements,
        # so it never falls below the Nash gap; the raw sum is reported too.
        return {
            "approximate_nash_conv": float(np.maximum(0, raw).sum()),
            "approximate_nash_gap": float(max(0, raw.max())),
            "raw_approximate_nash_conv": float(raw.sum()),
            "raw_nash_conv_standard_error": (
                0.0 if exact else float(gains.sum(axis=1).std(ddof=1) / np.sqrt(self.episodes))
            ),
            "expected_returns": dict(zip(players, baseline.mean(axis=0).tolist(), strict=True)),
            "player_improvements": dict(zip(players, np.maximum(0, raw).tolist(), strict=True)),
            "raw_player_improvements": dict(zip(players, raw.tolist(), strict=True)),
            "player_improvement_standard_errors": dict(zip(players, errors.tolist(), strict=True)),
            "response_returns": dict(zip(players, response_returns.mean(axis=0).tolist(), strict=True)),
        }

    def _search_metadata(self, search: _Search, *, algorithm: str | None) -> dict[str, Any]:
        trained = algorithm is not None
        initialization = "reference" if self.warm_start else "random" if self.initial_policy is None else "initial_policy"
        return {
            "response_policy_sources": search.sources,
            "response_action_modes": search.modes,
            "selected_response_seeds": search.seeds,
            "selected_response_frames": search.frames,
            "evaluated_checkpoints_per_player": search.checkpoints,
            "training_frames_per_restart": self.total_frames if trained else 0,
            "actual_training_frames": search.actual_training_frames,
            "restarts_per_player": self.restarts if trained else 0,
            "response_algorithm": algorithm,
            "response_initialization": initialization if trained else None,
            "initial_critics": trained and self.initial_critics is not None,
            "reference_action_mode": "greedy" if self.deterministic_reference else "stochastic",
        }
