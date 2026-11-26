import numpy as np

from benchmax import load_game
from benchmax.integrations.exp_a_spiel import ExpASpielEvaluator
from tests.helpers import assert_rewards, single_row_actions


def test_reset_exposes_spaces_and_legal_bids_and_is_seeded() -> None:
    game = load_game("liars_dice_2d5f")
    first = game.new_env().reset(seed=17)
    second = game.new_env().reset(seed=17)

    assert game.observation_spaces == {0: (33,), 1: (33,)}
    assert game.action_spaces == {0: tuple(range(21)), 1: tuple(range(21))}
    assert first.observations[0].shape == (1, 33)
    np.testing.assert_array_equal(first.legal_action_masks[0][0], [*([True] * 20), False])
    assert first.players_to_act[0][0]

    for player in game.players:
        np.testing.assert_array_equal(first.observations[player], second.observations[player])
        np.testing.assert_array_equal(first.rewards[player], [0.0])

    assert not first.terminated[0]
    assert not first.truncated[0]
    assert first.info == {}


def test_after_a_bid_liar_and_only_higher_bids_are_legal() -> None:
    env = load_game("liars_dice_2d5f").new_env()
    env.reset(seed=3)

    time_step = env.step(single_row_actions({0: 6, 1: 0}))

    assert time_step.players_to_act[1][0]
    np.testing.assert_array_equal(time_step.legal_action_masks[1][0], [False] * 7 + [True] * 14)
    assert_rewards(time_step, {0: 0.0, 1: 0.0})


def test_calling_liar_terminates_with_unit_zero_sum_rewards() -> None:
    env = load_game("liars_dice_2d5f").new_env()
    env.reset(seed=3)
    env.step(single_row_actions({0: 0, 1: 0}))

    time_step = env.step(single_row_actions({0: 0, 1: 20}))

    assert time_step.terminated[0]
    assert not time_step.truncated[0]
    assert not any(active[0] for active in time_step.players_to_act.values())
    assert sum(reward[0] for reward in time_step.rewards.values()) == 0.0
    assert {abs(reward[0]) for reward in time_step.rewards.values()} == {1.0}


def test_registry_loading_attaches_exact_evaluation() -> None:
    game = load_game("liars_dice_2d5f")

    assert game.name == "liars_dice_2d5f"

    assert isinstance(game.evaluator, ExpASpielEvaluator)
    assert game.evaluator._traverser_name == "Ld2d5fEvaluator"
