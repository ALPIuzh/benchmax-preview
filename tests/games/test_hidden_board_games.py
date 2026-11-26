import numpy as np
import pytest

from benchmax import load_game
from tests.helpers import acting_player, assert_rewards, single_row_actions


@pytest.fixture(params=[
    ("dark_hex_3x3", 162, 0, (0, 1, 3, 2, 6)),
    ("abrupt_dark_hex_3x3", 162, 1, (0, 1, 3, 2, 6)),
    ("phantom_tic_tac_toe", 108, 0, (0, 3, 1, 4, 2)),
    ("abrupt_phantom_tic_tac_toe", 108, 1, (0, 3, 1, 4, 2)),
], ids=lambda case: case[0])
def variant(request):
    return request.param


def play_actions(env, actions):
    time_step = env.reset(seed=0)

    for action in actions:
        player = acting_player(time_step)
        actions_by_player = {candidate: action if candidate == player else 0 for candidate in env.game.players}
        time_step = env.step(single_row_actions(actions_by_player))

    return time_step


def test_registry_games_reset(variant) -> None:
    name, observation_size, _, _ = variant
    game = load_game(name)
    time_step = game.new_env().reset(seed=0)

    assert game.players == (0, 1)
    assert game.observation_spaces == {0: (observation_size,), 1: (observation_size,)}
    assert game.action_spaces == {0: tuple(range(9)), 1: tuple(range(9))}
    assert time_step.players_to_act[0][0]
    assert not time_step.players_to_act[1][0]
    np.testing.assert_array_equal(time_step.legal_action_masks[0], np.ones((1, 9), dtype=bool))
    assert time_step.observations[0].shape == (1, observation_size)
    assert time_step.observations[0].dtype == float


def test_collision_rule(variant) -> None:
    name, _, expected_player, _ = variant
    time_step = play_actions(load_game(name).new_env(), (0, 1, 1))

    assert time_step.players_to_act[expected_player][0]


def test_winning_sequence_terminates_with_win_rewards(variant) -> None:
    name, _, _, winning_actions = variant
    time_step = play_actions(load_game(name).new_env(), winning_actions)

    assert time_step.terminated[0]
    assert not time_step.truncated[0]
    assert_rewards(time_step, {0: 1.0, 1: -1.0})
