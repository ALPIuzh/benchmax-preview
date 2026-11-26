"""Generic OpenSpiel-backed game and environment."""

from __future__ import annotations

import contextlib
import io
import math
from collections.abc import Mapping, Sequence
from random import Random
from typing import TYPE_CHECKING, Any, Self

import numpy as np

with contextlib.redirect_stdout(io.StringIO()):
    import pyspiel

from benchmax.core import Game, GameInstance, GameTreeNode, TimeStep, _validate_joint_actions
from benchmax.seeding import python_streams
from benchmax.types import (
    Action,
    LegalActionMasks,
    Observation,
    Observations,
    Player,
    PlayerMasks,
    Rewards,
)

if TYPE_CHECKING:
    from benchmax.evaluation import Evaluator


class OpenSpielGame(Game):
    """An OpenSpiel game exposed through the BenchMAX environment interface.

    Chance events are resolved internally and each acting player's observations
    have a leading batch axis. Information-state tensors are preferred; fully
    observable games can instead use observation tensors, such as a board
    encoding. Partially observable games must provide information-state tensors
    to retain the player's visible history.

    Attributes:
        spiel_name: OpenSpiel's own name for this game.
        params: The parameters it was loaded with.
        spiel_game: The loaded OpenSpiel game, used by exact evaluators.
        evaluator: The composed evaluator, or ``None`` when no evaluation
            method is available for this game.
    """

    provenance = "openspiel"

    def __init__(
        self, *, spiel_name: str | None = None, params: Mapping[str, Any] | None = None, name: str | None = None,
        evaluator: Evaluator[Self] | None = None, max_episode_steps: int = 1000, description: str = ""
    ) -> None:
        """Load an OpenSpiel game and derive its BenchMAX spaces.

        Args:
            spiel_name: OpenSpiel's own name for the game, such as
                ``"dark_hex"``. Defaults to ``name``, so a configuration whose
                BenchMAX name is already OpenSpiel's needs only one of the two.
            params: Parameters passed to OpenSpiel verbatim. Omitted parameters
                keep OpenSpiel's defaults, so an empty mapping is the game
                exactly as OpenSpiel defines it.
            name: Canonical BenchMAX name. Defaults to ``spiel_name``. At
                least one of the two is required.
            evaluator: Method used to compute exploitability. ``None`` leaves
                the game playable and trainable, and training warns before work
                begins that evaluation is not yet available.
            max_episode_steps: Upper bound on episode length for training.
            description: Human-readable account of the game's rules.
        """

        if spiel_name is None and name is None:
            raise ValueError("an OpenSpiel game needs a spiel_name or a name")

        self.spiel_name = spiel_name if spiel_name is not None else str(name)
        if self.spiel_name not in set(pyspiel.registered_names()):
            raise ValueError(f"OpenSpiel has no game named {self.spiel_name!r}")

        self.params = dict(params or {})
        name = name if name is not None else self.spiel_name
        self.spiel_game = pyspiel.load_game(self.spiel_name, self.params)
        game_type = self.spiel_game.get_type()
        if game_type.dynamics not in (pyspiel.GameType.Dynamics.SEQUENTIAL, pyspiel.GameType.Dynamics.SIMULTANEOUS):
            raise ValueError("the OpenSpiel adapter supports sequential or simultaneous dynamics")

        is_fully_observable = game_type.information in (
            pyspiel.GameType.Information.PERFECT_INFORMATION, pyspiel.GameType.Information.ONE_SHOT,
        )
        self._has_sampled_chance = game_type.chance_mode == pyspiel.GameType.ChanceMode.SAMPLED_STOCHASTIC
        self._uses_information_state = game_type.provides_information_state_tensor

        if self._uses_information_state:
            observation_shape = self.spiel_game.information_state_tensor_shape()
        elif is_fully_observable and game_type.provides_observation_tensor:
            observation_shape = self.spiel_game.observation_tensor_shape()
        else:
            raise ValueError(
                f"OpenSpiel game {self.spiel_name!r} requires an information-state tensor "
                "or an observation tensor for a fully observable game"
            )

        players = tuple(range(self.spiel_game.num_players()))
        # The declared tensor shape is not always one-dimensional (phantom_ttt
        # declares (1, 108)), and games whose initial state is a chance node
        # cannot be encoded before it is resolved, so flatten the declared shape
        # rather than measuring an actual observation.
        observation_size = math.prod(observation_shape)
        actions = tuple(range(self.spiel_game.num_distinct_actions()))
        super().__init__(
            name=name, players=players, observation_spaces={player: (observation_size,) for player in players},
            action_spaces={player: actions for player in players}, is_fully_observable=is_fully_observable,
            is_simultaneous=game_type.dynamics == pyspiel.GameType.Dynamics.SIMULTANEOUS,
            state_space=(observation_size * len(players),), max_episode_steps=max_episode_steps,
            description=description, evaluator=evaluator
        )

    def new_env(self, batch_size: int = 1) -> GameInstance:
        """Create a batched environment with independent chance RNGs.

        Sampled-chance games are rejected because the generic adapter cannot
        seed OpenSpiel's hidden chance draws.
        """
        if self._has_sampled_chance:
            raise NotImplementedError(f"{self.name!r} uses sampled chance, which BenchMAX cannot seed")

        return _OpenSpielInstance(self, batch_size)

    def new_tree(self) -> GameTreeNode:
        """Return an exact tree rooted at OpenSpiel's initial state.

        Requires deterministic or enumerable chance outcomes and OpenSpiel
        information-state strings. Sampled-chance games are rejected.
        """
        if self._has_sampled_chance:
            raise NotImplementedError(f"{self.name!r} uses sampled chance, which cannot be enumerated in an exact tree")

        if not self.spiel_game.get_type().provides_information_state_string:
            raise NotImplementedError(f"{self.name!r} needs OpenSpiel information-state strings for exact traversal")

        return _OpenSpielTreeNode(self, self.spiel_game.new_initial_state())

    def _encode_observation(self, state: pyspiel.State, player: Player) -> Observation:
        """Use the same player input for environments, policies and evaluation."""

        return tuple(self._observation_tensor(state, player))

    def _observation_tensor(self, state: pyspiel.State, player: Player) -> list[float]:
        """Read OpenSpiel's values without intermediate tuples for array construction."""
        if self._uses_information_state:
            return state.information_state_tensor(player)

        return state.observation_tensor(player)

    def _apply_actions(self, state: pyspiel.State, actions: Mapping[Player, Action]) -> None:
        if state.is_simultaneous_node():
            state.apply_actions([actions[player] for player in self.players])
        else:
            state.apply_action(actions[int(state.current_player())])


class _OpenSpielInstance(GameInstance):
    """Batched OpenSpiel state, with the provider loop kept private."""

    game: OpenSpielGame

    def __init__(self, game: OpenSpielGame, batch_size: int) -> None:
        super().__init__(game, batch_size)
        self._states: list[pyspiel.State | None] = [None] * batch_size
        self._rngs: tuple[Random, ...] | None = None
        self._action_columns = {
            player: {action: column for column, action in enumerate(game.action_spaces[player])}
            for player in game.players
        }

    def reset(
        self, seed: int | Sequence[int] | np.ndarray | None = None, *, mask: np.ndarray | None = None
    ) -> TimeStep:
        rows = self._row_mask(mask)
        if seed is not None:
            streams = python_streams(seed, "openspiel-environment", self.batch_size)
            self._rngs = self._reseed_streams(self._rngs, streams, rows)

        if self._rngs is None:
            raise RuntimeError("the first reset requires an explicit seed")

        for row in np.flatnonzero(rows):
            self._states[row] = self.game.spiel_game.new_initial_state()
            self._advance_chance_nodes(row)

        return self._time_step(self._zero_rewards())

    def state(self) -> np.ndarray:
        if any(state is None for state in self._states):
            raise RuntimeError("reset must be called before state")

        return np.asarray([
            [self.game._observation_tensor(state, player) for player in self.game.players]
            for state in self._states
        ], dtype=float).reshape(self.batch_size, -1)

    def spiel_state(self, row: int = 0) -> pyspiel.State:
        """Return a copy of one row's OpenSpiel state, for solvers that read full positions."""
        state = self._states[row]
        if state is None:
            raise RuntimeError("reset must be called before spiel_state")

        return state.clone()

    def step(self, actions: Mapping[Player, np.ndarray], *, mask: np.ndarray | None = None) -> TimeStep:
        rows = self._row_mask(mask)
        normalized = self._action_batches(actions)

        rewards = self._zero_rewards()

        moves = []
        for row in np.flatnonzero(rows):
            state = self._states[row]
            if state is None:
                raise RuntimeError("reset must be called before step")

            if state.is_terminal():
                raise RuntimeError("the episode has terminated")

            legal = {player: self._legal_actions(state, player) for player in self._players_to_act(state)}
            row_actions = {player: int(normalized[player][row]) for player in legal}
            _validate_joint_actions(row_actions, legal)
            moves.append((row, state, row_actions))

        for row, state, row_actions in moves:
            previous_returns = state.returns()
            self.game._apply_actions(state, row_actions)
            self._advance_chance_nodes(row)
            # Include rewards across chance actions, without counting earlier transitions again.
            values = state.returns()

            for player_id in self.game.players:
                rewards[player_id][row] = float(values[player_id] - previous_returns[player_id])

        return self._time_step(rewards)

    def _players_to_act(self, state: pyspiel.State) -> tuple[Player, ...]:
        if state.is_terminal():
            return ()

        if state.is_simultaneous_node():
            return self.game.players

        return (int(state.current_player()),)

    def _legal_actions(self, state: pyspiel.State, player: Player) -> tuple[Action, ...]:
        return tuple(int(action) for action in state.legal_actions(player))

    def _advance_chance_nodes(self, row: int) -> None:
        """Sample through any chance nodes, so they are never exposed."""
        state = self._states[row]
        assert state is not None

        while state.is_chance_node():
            outcomes = state.chance_outcomes()
            assert self._rngs is not None
            action = self._rngs[row].choices(
                [int(action) for action, _ in outcomes],
                weights=[float(probability) for _, probability in outcomes],
                k=1,
            )[0]
            state.apply_action(action)

    def _time_step(self, rewards: Rewards) -> TimeStep:
        observations: Observations = {
            player: np.zeros((self.batch_size, *self.game.observation_spaces[player]), dtype=float)
            for player in self.game.players
        }
        players_to_act: PlayerMasks = {player: np.zeros(self.batch_size, dtype=bool) for player in self.game.players}
        legal_action_masks: LegalActionMasks = {
            player: np.zeros((self.batch_size, len(self.game.action_spaces[player])), dtype=bool)
            for player in self.game.players
        }
        terminated = np.zeros(self.batch_size, dtype=bool)

        for row, state in enumerate(self._states):
            if state is None:
                continue

            terminated[row] = bool(state.is_terminal())
            if terminated[row]:
                continue

            for player in self._players_to_act(state):
                players_to_act[player][row] = True
                observations[player][row] = self.game._observation_tensor(state, player)
                columns = self._action_columns[player]

                for action in self._legal_actions(state, player):
                    legal_action_masks[player][row, columns[action]] = True

        return TimeStep(
            observations=observations,
            rewards=rewards,
            players_to_act=players_to_act,
            legal_action_masks=legal_action_masks,
            terminated=terminated,
            truncated=np.zeros(self.batch_size, dtype=bool),
            info={},
        )


class _OpenSpielTreeNode(GameTreeNode):
    """Backend-independent exact-tree view of one OpenSpiel state."""

    def __init__(self, game: OpenSpielGame, state: pyspiel.State) -> None:
        self._game = game
        self._state = state

    def returns(self) -> dict[Player, float] | None:
        if not self._state.is_terminal():
            return None

        values = self._state.returns()
        return {player: float(values[player]) for player in self._game.players}

    def chance_outcomes(self) -> tuple[tuple[Action, float], ...]:
        if not self._state.is_chance_node():
            return ()

        return tuple(
            (int(action), float(probability))
            for action, probability in self._state.chance_outcomes()
        )

    def players_to_act(self) -> tuple[Player, ...]:
        if self._state.is_terminal() or self._state.is_chance_node():
            return ()

        if self._state.is_simultaneous_node():
            return self._game.players

        return (int(self._state.current_player()),)

    def observation(self, player: Player) -> Observation:
        return self._game._encode_observation(self._state, player)

    def information_state_key(self, player: Player) -> str:
        return self._state.information_state_string(player)

    def legal_actions(self, player: Player) -> tuple[Action, ...]:
        return tuple(int(action) for action in self._state.legal_actions(player))

    def chance_child(self, action: Action) -> GameTreeNode:
        return _OpenSpielTreeNode(self._game, self._state.child(action))

    def child(self, actions: Mapping[Player, Action]) -> GameTreeNode:
        child = self._state.clone()
        self._game._apply_actions(child, actions)
        return _OpenSpielTreeNode(self._game, child)
