"""Finite one-step games represented by explicit payoff matrices."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Self

import numpy as np

from benchmax.core import Game, GameInstance, GameTreeNode, TimeStep
from benchmax.types import Action, ActionSpace, Observation, ObservationSpace, Player, Rewards

if TYPE_CHECKING:
    from benchmax.evaluation import Evaluator


class MatrixGame(Game):
    """A simultaneous one-step game given by one payoff tensor per player.

    Players are the sorted keys of ``rewards``. Axis ``i`` of every payoff
    tensor represents the actions of ``game.players[i]``, regardless of mapping
    insertion order.
    """

    state_space: ObservationSpace
    _rewards: dict[Player, np.ndarray]

    def __init__(
        self, *, name: str, rewards: Mapping[Player, np.ndarray],
        action_spaces: Mapping[Player, ActionSpace] | None = None, evaluator: Evaluator[Self] | None = None,
        max_episode_steps: int = 1, description: str = ""
    ) -> None:
        players = tuple(sorted(rewards))
        if not players:
            raise ValueError("a matrix game needs at least one player")

        tensors = {player: np.array(rewards[player], dtype=float, copy=True) for player in players}
        shape = tensors[players[0]].shape
        if len(shape) != len(players):
            raise ValueError(
                f"payoff tensors need one action axis per player; got shape {shape!r} for {len(players)} players"
            )

        if any(tensor.shape != shape for tensor in tensors.values()):
            raise ValueError("every player's payoff tensor must have the same shape")

        if any(size == 0 for size in shape):
            raise ValueError("every player needs at least one action")

        if any(not np.all(np.isfinite(tensor)) for tensor in tensors.values()):
            raise ValueError("payoff tensors must contain only finite values")

        if action_spaces is None:
            spaces = {player: tuple(range(shape[index])) for index, player in enumerate(players)}
        else:
            if set(action_spaces) != set(players):
                raise ValueError(f"action_spaces must contain exactly players {set(players)!r}")

            spaces = {player: tuple(action_spaces[player]) for player in players}

            for index, player in enumerate(players):
                if len(spaces[player]) != shape[index]:
                    raise ValueError(
                        f"player {player}'s action space has {len(spaces[player])} "
                        f"actions but payoff axis {index} has size {shape[index]}"
                    )

                if len(set(spaces[player])) != len(spaces[player]):
                    raise ValueError(f"player {player}'s actions must be distinct")

        # A matrix game's payoff tensors are its dynamics. Back each array with
        # immutable bytes, rather than only clearing NumPy's WRITEABLE flag on
        # an owning array (which callers could turn on again). The dictionary
        # stays private and the public property returns a detached mapping.
        self._rewards = {player: _immutable_tensor(tensor) for player, tensor in tensors.items()}
        self._action_indices = {
            player: {action: index for index, action in enumerate(spaces[player])} for player in players
        }
        super().__init__(
            name=name, players=players, observation_spaces={player: (1,) for player in players}, action_spaces=spaces,
            is_fully_observable=True, is_simultaneous=True, state_space=(1 + sum(shape),),
            max_episode_steps=max_episode_steps, description=description, evaluator=evaluator
        )

    @property
    def rewards(self) -> Mapping[Player, np.ndarray]:
        """Return immutable payoff tensors indexed by player."""

        return dict(self._rewards)

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore payoff immutability after pickle reconstructs NumPy arrays."""

        self.__dict__.update(state)
        self._rewards = {player: _immutable_tensor(tensor) for player, tensor in self._rewards.items()}

    def new_env(self, batch_size: int = 1) -> GameInstance:
        """Create a vectorized one-step environment."""

        return _MatrixGameInstance(self, batch_size)

    def new_tree(self) -> GameTreeNode:
        """Return the root simultaneous decision."""

        return _MatrixGameTreeNode(self)

    def _joint_action_indices(self, actions: Mapping[Player, Action]) -> tuple[int, ...]:
        expected = set(self.players)
        if set(actions) != expected:
            raise ValueError(f"actions must contain exactly players {expected!r}")

        indices = []

        for player in self.players:
            try:
                indices.append(self._action_indices[player][actions[player]])
            except KeyError:
                raise ValueError(f"illegal action {actions[player]} for player {player}") from None

        return tuple(indices)


class TwoPlayerZeroSumMatrixGame(MatrixGame):
    """A two-player matrix game defined by player 0's payoff matrix."""

    def __init__(
        self, *, name: str, payoffs: np.ndarray, action_spaces: Mapping[Player, ActionSpace] | None = None,
        evaluator: Evaluator[Self] | None = None, max_episode_steps: int = 1, description: str = ""
    ) -> None:
        payoffs = np.asarray(payoffs, dtype=float)
        if payoffs.ndim != 2:
            raise ValueError(f"a two-player payoff matrix must have two dimensions; got shape {payoffs.shape!r}")

        super().__init__(
            name=name, rewards={0: payoffs, 1: -payoffs}, action_spaces=action_spaces, evaluator=evaluator,
            max_episode_steps=max_episode_steps, description=description
        )

    @property
    def payoffs(self) -> np.ndarray:
        """Return player 0's immutable payoff matrix."""

        return self.rewards[0]


class _MatrixGameInstance(GameInstance):
    """Vectorized mutable state for independent matrix-game plays."""

    game: MatrixGame

    def __init__(self, game: MatrixGame, batch_size: int) -> None:
        super().__init__(game, batch_size)
        self._started = np.zeros(batch_size, dtype=bool)
        self._selected_indices = np.full((batch_size, len(game.players)), -1, dtype=int)

    def reset(
        self, seed: int | Sequence[int] | np.ndarray | None = None, *, mask: np.ndarray | None = None
    ) -> TimeStep:
        del seed
        rows = self._row_mask(mask)
        self._started[rows] = True
        self._selected_indices[rows] = -1
        return self._time_step(self._zero_rewards())

    def state(self) -> np.ndarray:
        if not self._started.all():
            raise RuntimeError("reset must be called before state")

        states = np.zeros((self.batch_size, self.game.state_space[0]), dtype=float)
        undecided = self._selected_indices[:, 0] < 0
        states[undecided, 0] = 1.0
        decided = np.flatnonzero(~undecided)
        offset = 1

        for position, player in enumerate(self.game.players):
            states[decided, offset + self._selected_indices[decided, position]] = 1.0
            offset += len(self.game.action_spaces[player])

        return states

    def step(self, actions: Mapping[Player, np.ndarray], *, mask: np.ndarray | None = None) -> TimeStep:
        rows = self._row_mask(mask)
        if np.any(rows & ~self._started):
            raise RuntimeError("reset must be called before step")

        if np.any(rows & (self._selected_indices[:, 0] >= 0)):
            raise RuntimeError("the episode has terminated")

        normalized = self._action_batches(actions)
        selected = np.flatnonzero(rows)
        joint_indices = []

        for player in self.game.players:
            try:
                indices = np.array(
                    [self.game._action_indices[player][action] for action in normalized[player][selected]], dtype=int
                )
            except KeyError:
                raise ValueError(f"actions contain an illegal action for player {player}") from None

            joint_indices.append(indices)

        self._selected_indices[selected] = np.stack(joint_indices, axis=1)
        rewards = self._zero_rewards()
        joint = tuple(joint_indices)

        for player in self.game.players:
            rewards[player][selected] = self.game._rewards[player][joint]

        return self._time_step(rewards)

    def _time_step(self, rewards: Rewards) -> TimeStep:
        terminated = self._selected_indices[:, 0] >= 0
        active = self._started & ~terminated
        players, actions = self._simultaneous_masks(active)
        return TimeStep(
            observations={player: np.zeros((self.batch_size, 1), dtype=float) for player in self.game.players},
            rewards=rewards,
            players_to_act=players,
            legal_action_masks=actions,
            terminated=terminated,
            truncated=np.zeros(self.batch_size, dtype=bool),
            info={},
        )



class _MatrixGameTreeNode(GameTreeNode):
    """Exact tree view of a matrix game's simultaneous decision."""

    def __init__(self, game: MatrixGame, actions: Mapping[Player, Action] | None = None) -> None:
        self._game = game
        self._actions = dict(actions) if actions is not None else None

    def returns(self) -> dict[Player, float] | None:
        if self._actions is None:
            return None

        indices = self._game._joint_action_indices(self._actions)
        return {player: float(self._game._rewards[player][indices]) for player in self._game.players}

    def chance_outcomes(self) -> tuple[tuple[Action, float], ...]:
        return ()

    def players_to_act(self) -> tuple[Player, ...]:
        return self._game.players if self._actions is None else ()

    def observation(self, player: Player) -> Observation:
        if player not in self._game.players:
            raise ValueError(f"unknown player {player}")

        return (0.0,)

    def legal_actions(self, player: Player) -> tuple[Action, ...]:
        try:
            return self._game.action_spaces[player]
        except KeyError:
            raise ValueError(f"unknown player {player}") from None

    def chance_child(self, action: Action) -> GameTreeNode:
        del action
        raise RuntimeError("matrix games have no chance nodes")

    def child(self, actions: Mapping[Player, Action]) -> GameTreeNode:
        if self._actions is not None:
            raise RuntimeError("a terminal node has no children")

        self._game._joint_action_indices(actions)
        return _MatrixGameTreeNode(self._game, actions)


def _immutable_tensor(tensor: np.ndarray) -> np.ndarray:
    """Copy one tensor onto an immutable byte buffer."""

    return np.frombuffer(tensor.tobytes(order="C"), dtype=tensor.dtype).reshape(tensor.shape)
