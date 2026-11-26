import numpy as np
import pytest

from benchmax import load_game
from benchmax.evaluation import IncompatibleEvaluatorError
from benchmax.integrations.openspiel import OpenSpielGame
from benchmax.integrations.openspiel.evaluation import OpenSpielNashConvEvaluator


def _uniform(
    player: int, observations: np.ndarray, action_space: tuple[int, ...], legal_action_mask: np.ndarray
) -> np.ndarray:
    del player, observations, action_space
    probabilities = legal_action_mask.astype(float)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def test_openspiel_game_is_concrete_once_an_evaluator_is_composed() -> None:
    game = OpenSpielGame(name="kuhn", spiel_name="kuhn_poker", evaluator=OpenSpielNashConvEvaluator())

    assert game.name == "kuhn"
    assert game.observation_spaces == {0: (11,), 1: (11,)}
    assert game.state_space == (22,)


@pytest.mark.parametrize("operation,error", [
    ("new_env", NotImplementedError), ("new_tree", NotImplementedError), ("evaluate", IncompatibleEvaluatorError),
])
def test_sampled_chance_is_rejected_before_rollout_or_traversal(operation, error, monkeypatch):
    game = OpenSpielGame(spiel_name="bridge_uncontested_bidding", evaluator=OpenSpielNashConvEvaluator())
    monkeypatch.setattr("benchmax.integrations.openspiel.evaluation._collect_reachable_queries",
                        lambda _: pytest.fail("sampled chance must be rejected before traversal"))
    args = (_uniform,) if operation == "evaluate" else ()
    with pytest.raises(error, match="sampled chance"):
        getattr(game, operation)(*args)


@pytest.mark.parametrize("batch_size", [1, 3])
def test_connect_four_uses_board_observations_through_a_complete_episode(batch_size: int) -> None:
    game = load_game("openspiel.connect_four")
    env = game.new_env(batch_size=batch_size)
    time_step = env.reset(seed=7)
    references = [game.spiel_game.new_initial_state() for _ in range(batch_size)]
    trees = [game.new_tree() for _ in range(batch_size)]

    assert game.observation_spaces == {0: (126,), 1: (126,)}
    assert game.state_space == (252,)

    for action in (0, 1, 0, 1, 0, 1, 0):
        actions = {player: np.full(batch_size, -1, dtype=int) for player in game.players}
        for row, reference in enumerate(references):
            player = reference.current_player()
            expected = tuple(reference.observation_tensor(player))
            assert time_step.players_to_act[player][row]
            assert not time_step.players_to_act[1 - player][row]
            np.testing.assert_array_equal(time_step.observations[player][row], expected)
            assert not time_step.observations[1 - player][row].any()
            assert trees[row].observation(player) == expected
            assert tuple(np.flatnonzero(time_step.legal_action_masks[player][row])) == tuple(reference.legal_actions())
            np.testing.assert_array_equal(
                env.state()[row], [value for p in game.players for value in reference.observation_tensor(p)]
            )
            actions[player][row] = action + row
            reference.apply_action(action + row)
            trees[row] = trees[row].child({player: action + row})

        time_step = env.step(actions)

    assert time_step.terminated.all()

    for player in game.players:
        assert not time_step.players_to_act[player].any()
        assert not time_step.observations[player].any()
        assert not time_step.legal_action_masks[player].any()
        np.testing.assert_array_equal(time_step.rewards[player], [tree.returns()[player] for tree in trees])

    np.testing.assert_array_equal(time_step.rewards[0], np.ones(batch_size))
    np.testing.assert_array_equal(time_step.rewards[1], -np.ones(batch_size))
    assert env.state().shape == (batch_size, *game.state_space)


def test_spiel_state_returns_an_independent_copy_of_the_selected_row() -> None:
    env = OpenSpielGame(spiel_name="tic_tac_toe").new_env(batch_size=2)
    with pytest.raises(RuntimeError, match="reset must be called"):
        env.spiel_state()

    env.reset(seed=0)
    env.step({0: np.array([0, 1]), 1: np.zeros(2, dtype=int)})
    assert env.spiel_state().history() == [0]
    assert env.spiel_state(1).history() == [1]
    copy = env.spiel_state(1)
    copy.apply_action(2)
    assert env.spiel_state(1).history() == [1]
    assert env.spiel_state().history() == [0]


@pytest.mark.parametrize("name", ["kuhn_poker", "phantom_tic_tac_toe", "openspiel.connect_four"])
def test_global_state_preserves_player_order_and_snapshots_across_partial_resets(name):
    game = load_game(name)
    env = game.new_env(3)
    with pytest.raises(RuntimeError, match="reset must be called"):
        env.state()
    step = env.reset(seed=71)
    snapshots = []
    for index in range(16):
        state = env.state()
        expected = np.asarray([
            [game._encode_observation(env.spiel_state(row), p) for p in game.players] for row in range(3)
        ], dtype=float).reshape(3, -1)
        np.testing.assert_array_equal(state, expected)
        assert state.shape == (3, *game.state_space)
        assert state.dtype == np.dtype(float)
        snapshots.append((state, state.copy()))
        actions = {p: np.asarray(game.action_spaces[p])[step.legal_action_masks[p].argmax(-1)] for p in game.players}
        step = env.step(actions)
        reset = step.terminated | step.truncated
        reset[index % 3] = True
        step = env.reset(mask=reset)
    for snapshot, expected in snapshots:
        np.testing.assert_array_equal(snapshot, expected)


def test_partial_observability_does_not_fall_back_to_a_history_free_observation() -> None:
    with pytest.raises(ValueError, match="requires an information-state tensor"):
        OpenSpielGame(spiel_name="blackjack")


@pytest.mark.parametrize(
    "name,observable,simultaneous",
    [("connect_four", True, False), ("kuhn_poker", False, False),
     ("goofspiel", True, True), ("matrix_rps", True, True)],
)
def test_observability_and_dynamics_are_independent(name, observable, simultaneous) -> None:
    game = OpenSpielGame(spiel_name=name)
    assert game.is_fully_observable is observable
    assert game.is_simultaneous is simultaneous


def test_simultaneous_environment_validates_and_applies_the_whole_joint_action() -> None:
    game = load_game("openspiel.matrix_rps")
    env = game.new_env(batch_size=3)
    initial = env.reset(seed=7)
    assert all(active.all() for active in initial.players_to_act.values())
    assert initial.observations.keys() == {0, 1}

    with pytest.raises(ValueError, match="exactly players"):
        env.step({0: np.zeros(3, dtype=int)})

    with pytest.raises(ValueError, match="illegal action"):
        env.step({0: np.zeros(3, dtype=int), 1: np.array([0, 3, 0])})
    assert all(not env.spiel_state(row).history() for row in range(3))

    actions = {1: np.array([2, 1, 0]), 0: np.zeros(3, dtype=int)}
    result = env.step(actions, mask=np.array([True, False, True]))
    np.testing.assert_array_equal(result.terminated, [True, False, True])

    for player in game.players:
        np.testing.assert_array_equal(result.players_to_act[player], [False, True, False])
        np.testing.assert_array_equal(result.observations[player][1], initial.observations[player][1])
        np.testing.assert_array_equal(result.legal_action_masks[player][1], initial.legal_action_masks[player][1])
        np.testing.assert_array_equal(result.rewards[player], [1.0 if player == 0 else -1.0, 0.0, 0.0])

    completed = env.step(actions, mask=np.array([False, True, False]))
    assert completed.terminated.all()
    assert not any(active.any() for active in completed.players_to_act.values())
    terminal = game.new_tree().child({1: 1, 0: 0})

    for player in game.players:
        np.testing.assert_array_equal(completed.rewards[player], [0.0, terminal.returns()[player], 0.0])

    reset = env.reset(mask=np.array([True, False, False]))
    np.testing.assert_array_equal(reset.terminated, [False, True, True])

    for player in game.players:
        np.testing.assert_array_equal(reset.players_to_act[player], [True, False, False])


def test_observation_only_game_remains_playable_without_exact_tree_keys() -> None:
    game = load_game("openspiel.catch")
    initial = game.new_env().reset(seed=7)
    np.testing.assert_array_equal(initial.players_to_act[0], [True])
    assert initial.observations[0].shape == (1, *game.observation_spaces[0])

    with pytest.raises(NotImplementedError, match="information-state strings"):
        game.new_tree()


def test_a_missing_evaluator_fails_only_when_evaluation_is_requested() -> None:
    game = OpenSpielGame(name="kuhn", spiel_name="kuhn_poker")

    with pytest.raises(NotImplementedError, match="no evaluator"):
        game.evaluate(_uniform)


def test_the_openspiel_name_defaults_to_the_benchmax_name() -> None:
    # a configuration whose BenchMAX name is already OpenSpiel's needs only one
    # of the two, so a loadable game can be named without repeating it
    game = OpenSpielGame(name="kuhn_poker")

    assert game.spiel_name == "kuhn_poker"
    assert game.name == "kuhn_poker"


def test_an_openspiel_game_needs_one_of_the_two_names() -> None:
    with pytest.raises(ValueError, match="spiel_name or a name"):
        OpenSpielGame(params={"board_size": 4})


def test_an_openspiel_environment_rejects_an_unseeded_first_reset() -> None:
    game = OpenSpielGame(name="kuhn", spiel_name="kuhn_poker", evaluator=OpenSpielNashConvEvaluator())

    with pytest.raises(RuntimeError, match="first reset requires an explicit seed"):
        game.new_env().reset()


def test_a_seeded_openspiel_stream_continues_across_resets() -> None:
    game = OpenSpielGame(name="kuhn", spiel_name="kuhn_poker", evaluator=OpenSpielNashConvEvaluator())
    first = game.new_env()
    second = game.new_env()

    first.reset(seed=7)
    second.reset(seed=7)
    next_first = first.reset()
    next_second = second.reset()

    for player in game.players:
        np.testing.assert_array_equal(next_first.observations[player], next_second.observations[player])
