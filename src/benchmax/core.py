"""Core interfaces for BenchMAX games."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Collection, Hashable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Self, TypeVar, overload

import numpy as np

from benchmax.execution.jobs.policy_inputs import resolve_policy, validate_evaluation_input
from benchmax.execution.jobs.reference import Reference
from benchmax.execution.jobs.submission import evaluation_job
from benchmax.execution.operation import executable
from benchmax.providers import get_backend
from benchmax.types import (
    Action,
    ActionSpace,
    Info,
    LegalActionMasks,
    Observation,
    Observations,
    ObservationSpace,
    Player,
    PlayerMasks,
    Rewards,
)

_Stream = TypeVar("_Stream")

if TYPE_CHECKING:
    from benchmax.evaluation import Evaluator
    from benchmax.execution.jobs.job import Job
    from benchmax.execution.jobs.policy_inputs import PolicyInput
    from benchmax.execution.targets.base import Target
    from benchmax.policy import PolicyProfileLike


@dataclass(frozen=True, slots=True)
class TimeStep:
    """Snapshot of a batch of environment decision points.

    Every field has a leading batch axis, even when the environment's
    ``batch_size`` is one. ``observations[player]`` has shape ``(B, *shape)``,
    ``rewards[player]`` and ``players_to_act[player]`` have shape ``(B,)``, and
    ``legal_action_masks[player]`` has shape ``(B, A)``. Inactive observation
    rows are zero and inactive legal-action rows are false. ``info`` maps metadata
    names to arrays whose first axis is the batch, so ``info[name][row]`` reads
    one row. It is ``{}`` when the environment has no extra metadata.
    Numerical fields may be native arrays; host environment adapters return NumPy arrays.
    At truncation, native timesteps keep the active-player fields for bootstrapping.
    """

    #: Batched observations for each player.
    observations: Observations
    #: Batched rewards for each player.
    rewards: Rewards
    #: Boolean masks identifying which players act in each environment row.
    players_to_act: PlayerMasks
    #: Boolean masks identifying each player's legal actions.
    legal_action_masks: LegalActionMasks
    #: Boolean mask of environment rows that reached a terminal state.
    terminated: np.ndarray
    #: Boolean mask of environment rows stopped at a rollout limit.
    truncated: np.ndarray
    #: Additional batched environment metadata.
    info: Info

    @property
    def batch_size(self) -> int:
        """Number of environment rows in this snapshot."""
        return len(self.terminated)


class Game(ABC):
    """Episode-independent description and evaluation interface for a game.

    A game defines its players and their observation and action spaces. Mutable
    episode state lives in :class:`GameInstance` objects created by
    :meth:`new_env`, so separate instances can be used independently.
    :meth:`evaluate` evaluates a complete strategy profile using a composed
    evaluator. A game without one remains playable and trainable.

    Attributes:
        name: Stable name identifying the game.
        players: All valid player identifiers in the game.
        is_fully_observable: Whether every player can observe the full current
            game state. This does not imply that policy inputs retain history.
        is_simultaneous: Whether the game's dynamics include simultaneous
            choices. False means exclusively sequential decisions. Simultaneous
            games can still be fully observable before players choose actions.
        observation_spaces: Observation shape for every player.
        action_spaces: Full action space for every player. The actions legal at
            a particular decision point are provided by
            :attr:`TimeStep.legal_action_masks`.
        state_space: Optional shape of the global training state used by
            centralized critics. Policies never receive this state.
        max_episode_steps: Upper bound on episode length, used to bound training
            rollouts. For games that never terminate it is only a rollout budget.
        discount: Discount factor of the game's objective, or ``None`` when the
            objective is the undiscounted episodic return. A value here means
            the game is evaluated on discounted return, which is what makes an
            objective well defined for a game whose episodes never end.
        description: Human-readable account of the rules, observation encoding,
            and rewards. For configured games this comes from the game's
            configuration file rather than from a class docstring.
        provenance: Which library implements the game dynamics. ``"benchmax"``
            for games written here, and providers override it.
        evaluator: The composed evaluator, or ``None`` when this game is not
            currently evaluable. May also be a mapping of labels to evaluators.
            Evaluators are independent of the dynamics
            and do not contribute to the game's identity.
    """

    provenance: str = "benchmax"

    def __init__(
        self, *, name: str, players: tuple[Player, ...], observation_spaces: Mapping[Player, ObservationSpace],
        action_spaces: Mapping[Player, ActionSpace], is_fully_observable: bool, is_simultaneous: bool,
        state_space: ObservationSpace | None = None, max_episode_steps: int = 1000, discount: float | None = None,
        description: str = "", evaluator: Evaluator[Self] | Mapping[str, Evaluator] | None = None
    ) -> None:
        self.name = name
        self.players = players
        self.observation_spaces = dict(observation_spaces)
        self.action_spaces = dict(action_spaces)
        self.is_fully_observable = is_fully_observable
        self.is_simultaneous = is_simultaneous
        self.state_space = state_space
        self.max_episode_steps = max_episode_steps

        if discount is not None and not 0.0 <= discount < 1.0:
            raise ValueError(
                f"discount must lie in [0, 1); got {discount!r}. Use None for "
                "an undiscounted episodic objective rather than a discount of "
                "one, whose value does not converge when episodes never end"
            )

        self.discount = discount
        self.description = description
        self.evaluator = evaluator

    @property
    def backend(self) -> str:
        """Native backend declared by the game's provider, independent of the device and environment output format."""
        return get_backend(self.provenance)

    def reset_native(self, keys):
        """Reset a batch of games from random keys and return ``(state, TimeStep)``.

        Games may implement this pure function for compiled training. Nothing is
        copied to the host. The state is an opaque pytree whose array leaves all
        have a leading batch dimension. Timesteps use the declared player keys and
        an empty ``info``. Truncated rows keep their final observations, active
        players and legal actions for bootstrapping, and must be reset before the
        next step. Terminated rows are inactive.
        """
        raise NotImplementedError(f"{self.name} does not implement native reset/step; use a host-compatible trainer")

    def step_native(self, state, actions, keys, active):
        """Advance a batch of games by one pure transition and return ``(state, TimeStep)``.

        ``actions`` maps each declared player to action-column indices. Only rows
        where ``active`` is true advance. The others keep their state and get zero
        rewards. The caller supplies the random keys and resets finished episodes,
        so terminal observations come back unchanged. See :meth:`reset_native`
        for the state layout.
        """
        raise NotImplementedError(f"{self.name} does not implement native reset/step; use a host-compatible trainer")

    def state_native(self, state):
        """Return centralized critic inputs for a batch of native states, without copying to the host.

        Optional, like :meth:`GameInstance.state`. Actors never see these inputs.
        At truncation, the values describe the final state before the reset.
        """
        raise NotImplementedError(f"{self.name} does not expose native centralized state for MAPPO")

    @abstractmethod
    def new_env(self, batch_size: int = 1) -> GameInstance:
        """Create a new batched environment for this game.

        The returned instance owns ``batch_size`` independent episode rows and
        does not share mutable state with other instances. A batch axis is
        always present, including when ``batch_size`` is one.
        """

        raise NotImplementedError

    def new_tree(self) -> GameTreeNode:
        """Return the root of an exact extensive-form game tree.

        Tree-based algorithms branch from this immutable view instead of the
        sampled, mutable environment returned by :meth:`new_env`. Games that
        support exact traversal override this method.
        """

        raise NotImplementedError(f"{self.name!r} does not expose an exact game tree")

    def rollout(
        self, policy_profile: PolicyProfileLike, *, episodes: int = 1, seed: int, batch_size: int = 32,
        max_steps: int | Sequence[int] | np.ndarray | None = None, collect_data: bool = False,
        require_complete: bool = False
    ) -> tuple[np.ndarray, dict[Player, dict[str, np.ndarray]]]:
        """Sample episodes, optionally collecting decision arrays for each player.

        Each episode stops at termination, environment truncation, or its step
        budget. Only acting players' observations and legal actions reach the
        policy.

        Args:
            policy_profile: A PolicyProfile or batched callable, as with
                :meth:`evaluate`.
            episodes: Number of episodes to sample. May be zero.
            seed: Root seed in ``[0, 2**31)``. Each episode derives independent
                environment and action RNG streams from it.
            batch_size: Positive number of episodes run together. For a fixed
                policy, it does not change the sampled decisions, only the row
                order of ``data``.
            max_steps: Step budget, ``self.max_episode_steps`` by default. A
                scalar applies to every episode, and a sequence of length
                ``episodes`` sets one positive budget per episode.
            collect_data: Whether to return each player's decision arrays.
                They are held in memory.
            require_complete: Raise if any episode is truncated or reaches its
                step budget.

        Returns:
            ``(returns, data)``. ``returns`` has shape
            ``(episodes, len(self.players))`` and sums each episode's sampled
            rewards in player order, without discounting or a bootstrap value.
            ``data`` is empty unless ``collect_data=True``. Then it maps each
            player to ``observations`` ``(N, *observation_spaces[player])``,
            ``actions`` ``(N,)``, a boolean ``legal_action_mask``
            ``(N, len(action_spaces[player]))``, and integer ``episode_ids`` and
            ``step_ids``. Rows follow collection order and contain only that
            player's turns.

        Raises:
            TypeError: If ``episodes``, ``batch_size``, ``max_steps``, or
                ``seed`` is not an integer.
            ValueError: If one of them is out of range, or if
                ``require_complete=True`` and an episode is incomplete.

        Example::

            returns, data = game.rollout(expert, episodes=1000, seed=7, collect_data=True)
            observations = data[0]["observations"]
            actions = data[0]["actions"]
        """
        from benchmax._rollout import rollout

        return rollout(
            self, policy_profile, episodes=episodes, seed=seed, batch_size=batch_size,
            max_steps=max_steps, collect_data=collect_data, require_complete=require_complete
        )

    @overload
    def evaluate(
        self, policy_profile: PolicyInput, *, evaluator: str | Mapping[str, Any] | None = None, submit: Literal[False] = False,
        evaluators: Mapping[str, Any] | None = None, max_workers: int = 1,
        target: None = None, output: str | os.PathLike[str] | None = None
    ) -> dict[str, Any]: ...

    @overload
    def evaluate(
        self, policy_profile: PolicyInput, *, evaluator: Evaluator, submit: Literal[False] = False, target: None = None,
        evaluators: Mapping[str, Any] | None = None, max_workers: int = 1, output: None = None
    ) -> dict[str, Any]: ...

    @overload
    def evaluate(
        self, policy_profile: PolicyInput, *, evaluator: str | Mapping[str, Any] | None = None, submit: Literal[True],
        evaluators: Mapping[str, Any] | None = None, max_workers: int = 1,
        target: str | Target | None = None, output: str | os.PathLike[str] | None = None
    ) -> Job[dict[str, Any]]: ...

    @overload
    def evaluate(
        self, policy_profile: PolicyInput, *, evaluator: Evaluator | str | Mapping[str, Any] | None = None, submit: bool,
        evaluators: Mapping[str, Any] | None = None, max_workers: int = 1,
        target: str | Target | None = None, output: str | os.PathLike[str] | None = None
    ) -> dict[str, Any] | Job[dict[str, Any]]: ...

    @executable(job=evaluation_job)
    def evaluate(
        self, policy_profile: PolicyInput, *, evaluator: Evaluator | str | Mapping[str, Any] | None = None,
        evaluators: Mapping[str, Any] | None = None, max_workers: int = 1,
        output: str | os.PathLike[str] | None = None
    ) -> dict[str, Any]:
        """Evaluate one fixed strategy profile with shared equilibrium metrics.

        Evaluation may query ``policy_profile`` at arbitrary reachable
        information states, including states that were not encountered during
        training, and may do so in any order. It must represent the same fixed
        strategy profile for the entire evaluation. Evaluation always supplies
        batches of observations and legal-action masks.

        A bare callable is always interpreted as a batched policy profile and
        is wrapped in a :class:`~benchmax.policy.PolicyProfile`. Scalar
        policies must first be converted with
        :meth:`~benchmax.policy.PolicyProfile.from_scalar_callable`.

        Args:
            policy_profile: Fixed batched strategies for every player, as a
                :class:`~benchmax.policy.PolicyProfile` or a batched callable.
                A safe policy artifact path is loaded before synchronous
                evaluation or pinned into a submitted job. A policy Reference
                resolves synchronously or records an explicit job dependency.
            evaluator: Registered name, configuration with a ``name`` and
                constructor settings, or an instance with ``submit=False``
                and no ``output``. Overrides the game's default for this call.
            evaluators: Mapping of labels to the same evaluator selections.
                Each runs once and returns all its metrics under its label.
                Mutually exclusive with ``evaluator``. Submitted jobs and
                durable output use registered names or configurations.
            max_workers: Maximum concurrent evaluations, default 1. Larger
                values use threads sharing the game and policy; these and the
                evaluators must support concurrent calls and independent RNGs.
                This does not allocate devices or isolate GPU memory. Failures
                propagate with the evaluation label; running calls finish before
                returning. Results retain the mapping's declaration order.
            submit: True creates a job, and False runs synchronously.
            target: Execution target to submit to immediately in job mode.
            output: Optional durable evaluation result. In job mode this is
                the target's primary output path.

        Returns:
            Metrics (flat for one evaluator, grouped by label for ``evaluators``),
            or a job with ``submit=True``.
        """

        # Evaluator backends depend on Game.
        from benchmax.evaluation._base import evaluate_many, resolve_evaluator, validate_evaluations

        lease = policy_profile.pin() if isinstance(policy_profile, Reference) else nullcontext()
        with lease:
            selection = validate_evaluation_input(policy_profile, evaluator=evaluator, evaluators=evaluators,
                                                  max_workers=max_workers, portable=output is not None)
            profile = resolve_policy(policy_profile, game=self)

            named = evaluators
            if named is None and evaluator is None and isinstance(self.evaluator, Mapping):
                named = self.evaluator
                validate_evaluations(None, named, max_workers)
            if named is not None:
                evaluate = lambda: evaluate_many(self, profile, named, max_workers)
            else:
                selected = resolve_evaluator(evaluator) if evaluator is not None else self.evaluator
                if selected is None:
                    raise NotImplementedError(f"{self.name!r} is playable but has no evaluator configured")
                evaluate = lambda: selected.evaluate(self, profile)

            if output is not None:
                # Durable execution imports the game registry, which depends on Game.
                from benchmax.execution.jobs.synchronous import evaluate_and_save

                return evaluate_and_save(self, profile, output, evaluate=evaluate, evaluator_name=selection,
                                         evaluators=evaluators, max_workers=max_workers)
            return evaluate()


def _validate_joint_actions(actions: Mapping[Player, Action], legal: Mapping[Player, Collection[Action]]) -> None:
    """Require exactly one legal action from each player in ``legal``."""

    expected = set(legal)
    if set(actions) != expected:
        raise ValueError(f"actions must contain exactly players {expected!r}")

    for player, action in actions.items():
        if action not in legal[player]:
            raise ValueError(f"illegal action {action} for player {player}")


class GameInstance(ABC):
    """Mutable environment for a fixed batch of independent episodes.

    ``reset`` and ``step`` accept an optional boolean row mask. This gives
    collectors partial reset/step support without requiring a second vector
    environment wrapper. Chance events remain internal to each row.

    Attributes:
        game: The episode-independent game definition for this environment.
        batch_size: Number of independent episode rows.
    """

    def __init__(self, game: Game, batch_size: int = 1) -> None:
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")

        self.game = game
        self.batch_size = batch_size

    def close(self) -> None:
        """Release resources owned by this environment."""

    def state(self) -> np.ndarray:
        """Return the current batch of global states for centralized training.

        Exposes a privileged, global view of the current environment
        for centralized-critic algorithms such as MAPPO. The state may contain
        privileged information and must never be supplied to an actor/policy.

        Returns:
            An array of shape ``(B, *game.state_space)``.
        """
        raise NotImplementedError(f"{self.game.name!r} does not expose global state")

    def _row_mask(self, mask: np.ndarray | None) -> np.ndarray:
        """Normalize an optional row mask for concrete implementations."""
        if mask is None:
            return np.ones(self.batch_size, dtype=bool)

        rows = np.asarray(mask, dtype=bool)
        if rows.shape != (self.batch_size,):
            raise ValueError(f"mask must have shape {(self.batch_size,)!r}; got {rows.shape!r}")

        return rows

    def _action_batches(self, actions: Mapping[Player, np.ndarray]) -> dict[Player, np.ndarray]:
        """Validate the shared shape/type contract for batched actions."""
        expected = set(self.game.players)
        if set(actions) != expected:
            raise ValueError(f"actions must contain exactly players {expected!r}")

        normalized = {}

        for player, values in actions.items():
            values = np.asarray(values)
            if values.shape != (self.batch_size,):
                raise ValueError(f"actions[{player}] must have shape {(self.batch_size,)!r}; got {values.shape!r}")

            if not np.issubdtype(values.dtype, np.integer):
                raise TypeError(f"actions[{player}] must contain integers")

            normalized[player] = values.astype(int, copy=False)

        return normalized

    @staticmethod
    def _reseed_streams(
        current: tuple[_Stream, ...] | None, streams: tuple[_Stream, ...], rows: np.ndarray
    ) -> tuple[_Stream, ...]:
        """Replace selected random streams, initializing all streams on the first reset."""
        if current is None:
            return streams

        return tuple(new if selected else old for old, new, selected in zip(current, streams, rows, strict=True))

    def _simultaneous_masks(self, active: np.ndarray) -> tuple[PlayerMasks, LegalActionMasks]:
        """Let every player act with every action legal in the active rows."""
        players = {player: active.copy() for player in self.game.players}
        actions = {
            player: np.broadcast_to(active[:, None], (self.batch_size, len(self.game.action_spaces[player]))).copy()
            for player in self.game.players
        }
        return players, actions

    def _zero_rewards(self) -> Rewards:
        """Return a zero reward column for every player the game declares."""
        return {player: np.zeros(self.batch_size, dtype=float) for player in self.game.players}

    @abstractmethod
    def reset(
        self, seed: int | Sequence[int] | np.ndarray | None = None, *, mask: np.ndarray | None = None
    ) -> TimeStep:
        """Reset selected rows and return the current batched snapshot.

        Any current or completed episode state is discarded. ``seed``, when
        provided, controls the environment's randomness for the new episode,
        including internally resolved chance events. The returned time step
        describes the first player decision.

        For the built-in games, its rewards contain zero for every player,
        both episode flags are false, and ``info`` is empty.

        Args:
            seed: One seed for the whole batch, or a sequence of ``batch_size`` seeds,
                one per row. A row seeded with ``s`` behaves like a one-row environment
                seeded with ``s``, whatever its position. Random environments need a seed
                on their first reset, and later resets without one continue the same
                streams. With ``mask``, only the selected rows are reseeded.
            mask: Optional shape-``(B,)`` boolean array selecting rows. All rows
                are reset when omitted.

        Returns:
            A snapshot of the initial decision point.
        """

        raise NotImplementedError

    @abstractmethod
    def step(self, actions: Mapping[Player, np.ndarray], *, mask: np.ndarray | None = None) -> TimeStep:
        """Advance selected rows by one environment step.

        ``actions`` contains one shape-``(B,)`` action array for every player.
        Values belonging to rows where that player does not act are ignored.
        The environment resolves subsequent chance events internally.

        The returned rewards are the immediate rewards from this transition.
        Its observations, acting players, and legal actions describe the next
        decision point.

        Args:
            actions: One batched action array per player.
            mask: Optional shape-``(B,)`` boolean array selecting rows.

        Returns:
            A snapshot of the resulting decision point.

        Raises:
            RuntimeError: If :meth:`reset` has not been called, or the current
                episode has already ended.
            ValueError: If the action mapping has the wrong players or contains
                an illegal action.
        """

        raise NotImplementedError


class GameTreeNode(ABC):
    """One immutable node in an exact extensive-form game tree.

    Exactly one of three cases applies: ``returns`` is non-``None`` at a
    terminal node, ``chance_outcomes`` is nonempty at a chance node, and
    ``players_to_act`` is nonempty at a decision node. Multiple acting players
    represent a simultaneous decision.
    """

    @abstractmethod
    def returns(self) -> dict[Player, float] | None:
        """Return terminal utilities, or ``None`` before termination."""

        raise NotImplementedError

    @abstractmethod
    def chance_outcomes(self) -> tuple[tuple[Action, float], ...]:
        """Return every chance action and its probability at a chance node."""

        raise NotImplementedError

    @abstractmethod
    def players_to_act(self) -> tuple[Player, ...]:
        """Return the players acting at this decision node."""

        raise NotImplementedError

    @abstractmethod
    def observation(self, player: Player) -> Observation:
        """Return the acting player's policy input, matching the environment."""

        raise NotImplementedError

    def information_state_key(self, player: Player) -> Hashable:
        """Identify the player's perfect-recall information set within this tree.

        Defaults to the observation. Override when policy inputs omit history:
        a perfect-information board can be reached by different move sequences.
        Hidden information must never distinguish keys within an information set.
        """
        return self.observation(player)

    @abstractmethod
    def legal_actions(self, player: Player) -> tuple[Action, ...]:
        """Return the acting player's legal actions."""

        raise NotImplementedError

    @abstractmethod
    def chance_child(self, action: Action) -> GameTreeNode:
        """Return the child reached by one chance action."""

        raise NotImplementedError

    @abstractmethod
    def child(self, actions: Mapping[Player, Action]) -> GameTreeNode:
        """Return the child reached by one sequential or joint decision."""

        raise NotImplementedError
