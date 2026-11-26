"""Helpers for tests of the batched game interface."""

from collections.abc import Mapping

import numpy as np

from benchmax.core import Game, TimeStep
from benchmax.types import Player


def first_legal_actions(game: Game, time_step: TimeStep) -> dict[Player, np.ndarray]:
    """Choose each acting player's lowest-indexed legal action.

    ``step`` needs an action for every player in every row, so rows where a
    player does not act get a placeholder that the environment ignores.
    """

    actions = {player: np.zeros(time_step.batch_size, dtype=int) for player in game.players}

    for player in game.players:
        action_space = game.action_spaces[player]

        for row in np.flatnonzero(time_step.players_to_act[player]):
            column = np.flatnonzero(time_step.legal_action_masks[player][row])[0]
            actions[player][row] = action_space[column]

    return actions


def acting_player(time_step: TimeStep) -> Player:
    """Return the sole acting player in row zero of a sequential game."""
    (player,) = [player for player, active in time_step.players_to_act.items() if active[0]]
    return player


def single_row_actions(actions: Mapping[Player, int]) -> dict[Player, np.ndarray]:
    """Wrap an explicit action per player in a one-row batch."""
    return {player: np.array([action], dtype=int) for player, action in actions.items()}


def assert_rewards(time_step: TimeStep, expected: Mapping[Player, float]) -> None:
    """Check every player's reward in a single-row snapshot."""
    assert time_step.rewards.keys() == expected.keys()

    for player, reward in expected.items():
        np.testing.assert_array_equal(time_step.rewards[player], [reward])
