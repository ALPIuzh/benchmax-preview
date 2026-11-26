"""Native provider semantics and explicit cross-provider Connect Four conversion."""

import numpy as np
import pytest

pytest.importorskip("pgx")
import jax
import pgx
import pyspiel
from omegaconf.errors import MissingMandatoryValue

from benchmax import load_game
from benchmax.config import FixedParameterError
from benchmax.integrations.pgx.provider import available_entries


def test_provider_exposes_pgx_inventory_and_loads_registered_entry():
    assert available_entries() == sorted(pgx.available_envs())
    game = load_game("pgx.connect_four")
    assert game.provenance == "pgx" and game.observation_spaces == {0: (6, 7, 2), 1: (6, 7, 2)}
    assert game.is_zero_sum and game.evaluator.algorithm == "jax_ippo"
    with pytest.raises(MissingMandatoryValue, match="is_fully_observable"):
        load_game("pgx.no_such_game")


MASKED_GAMES = ["connect_four", "kuhn_poker", "leduc_holdem", "tic_tac_toe", "2048", "minatar-asterix"]


@pytest.mark.parametrize("name", MASKED_GAMES)
def test_masked_native_steps_and_partial_resets(name):
    game = load_game(f"pgx.{name}")
    env = game.new_env(4)
    snapshot = env.reset(seed=7)
    state = env.native
    keys = jax.vmap(jax.random.split)(env._keys)[:, 1]
    rows = np.array([True, False, True, False])
    actions = np.asarray(state.legal_action_mask).argmax(axis=1).astype(np.int32)
    expected = jax.vmap(lambda s, a, k: game.native.step(s, a, k))(state, actions, keys)
    columns = {p: actions.copy() for p in game.players}
    actual = env.step(columns, mask=rows)
    assert actual.batch_size == 4
    for p in game.players:
        assert snapshot.observations[p].shape == (4, *game.observation_spaces[p])
        assert np.isfinite(actual.rewards[p]).all()
    for old, new, ref in zip(jax.tree.leaves(state), jax.tree.leaves(env.native), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(new)[rows], np.asarray(ref)[rows])
        np.testing.assert_array_equal(np.asarray(new)[~rows], np.asarray(old)[~rows])
    for p in game.players:
        np.testing.assert_array_equal(actual.rewards[p][~rows], 0)
        assert np.all(actual.observations[p][~actual.players_to_act[p]] == 0)
    retained = env.native
    env.reset(seed=23, mask=rows)
    for old, new in zip(jax.tree.leaves(retained), jax.tree.leaves(env.native), strict=True):
        np.testing.assert_array_equal(np.asarray(new)[~rows], np.asarray(old)[~rows])
    again = game.new_env(4).reset(seed=7)
    for p in game.players:
        np.testing.assert_array_equal(snapshot.observations[p], again.observations[p])
    assert env.state().shape == (4, game.state_space[0])


def test_connect_four_rules_match_with_explicit_seat_and_observation_mapping():
    game = load_game("pgx.connect_four")
    env = game.new_env(8)
    reference = pyspiel.load_game("connect_four")
    rng = np.random.default_rng(13)
    completed = 0
    for seed in range(12):
        snapshot = env.reset(seed=seed)
        first = np.asarray(env.native.current_player).copy()
        references = [reference.new_initial_state() for _ in range(8)]
        for _ in range(42):
            actions = np.zeros(8, dtype=np.int32)
            live = ~snapshot.terminated
            for row in np.flatnonzero(live):
                ref = references[row]
                player = int(env.native.current_player[row])
                assert player ^ int(first[row]) == ref.current_player()
                np.testing.assert_array_equal(snapshot.legal_action_masks[player][row], ref.legal_actions_mask())
                obs = snapshot.observations[player][row][::-1]
                own, other = obs[..., 0], obs[..., 1]
                p0, p1 = (own, other) if ref.current_player() == 0 else (other, own)
                canonical = np.stack((p0, p1, 1 - p0 - p1)).reshape(-1)
                np.testing.assert_array_equal(canonical, ref.observation_tensor())
                actions[row] = rng.choice(ref.legal_actions())
                ref.apply_action(int(actions[row]))
            snapshot = env.step({0: actions, 1: actions}, mask=live)
            for row in np.flatnonzero(live):
                ref = references[row]
                assert bool(snapshot.terminated[row]) == ref.is_terminal()
                for p in (0, 1):
                    assert snapshot.rewards[p][row] == ref.rewards()[p ^ int(first[row])]
            if snapshot.terminated.all():
                completed += 8
                break
    assert completed == 96


def test_terminal_masking_and_validation():
    env = load_game("pgx.connect_four").new_env()
    with pytest.raises(RuntimeError, match="explicit seed"):
        env.reset()
    env.reset(seed=1)
    for action in (0, 1, 0, 1, 0, 1, 0):
        result = env.step({0: np.array([action]), 1: np.array([action])})
    assert result.terminated[0]
    assert not any(result.legal_action_masks[p].any() for p in (0, 1))
    with pytest.raises(RuntimeError, match="completed"):
        env.step({0: np.array([0]), 1: np.array([0])})
    paused = env.step({0: np.array([99]), 1: np.array([99])}, mask=np.array([False]))
    assert paused.terminated[0] and not any(paused.rewards[p].any() for p in (0, 1))
    env.reset()
    with pytest.raises(ValueError, match="legal actions"):
        env.step({0: np.array([99]), 1: np.array([99])})
    with jax.enable_x64(), pytest.raises(ValueError, match="X64"):
        load_game("pgx.connect_four")


@pytest.mark.parametrize("name", [name for name in available_entries() if name not in MASKED_GAMES])
def test_every_advertised_game_can_reset_and_step(name):
    game = load_game(f"pgx.{name}")
    env = game.new_env()
    snapshot = env.reset(seed=31)
    actions = {p: np.zeros(1, dtype=int) for p in game.players}
    for p in game.players:
        assert snapshot.observations[p].shape == (1, *game.observation_spaces[p])
        if snapshot.players_to_act[p][0]:
            actions[p][0] = np.flatnonzero(snapshot.legal_action_masks[p][0])[0]
    result = env.step(actions)
    assert result.batch_size == 1
    assert all(np.isfinite(result.rewards[p]).all() for p in game.players)


def test_serialization_rebuilds_compiled_functions():
    import pickle

    game = load_game("pgx.kuhn_poker")
    expected = game.new_env(2).reset(seed=7)  # Populate the JIT cache before serializing.
    restored = pickle.loads(pickle.dumps(game))
    actual = restored.new_env(2).reset(seed=7)
    for player in game.players:
        np.testing.assert_array_equal(actual.observations[player], expected.observations[player])


def test_compiled_timestep_matches_host_adapter_through_truncation():
    from benchmax.integrations.pgx.game import time_step

    game = load_game("pgx.tic_tac_toe", max_episode_steps=2)
    env = game.new_env(4)
    host = env.reset(seed=7)
    snapshot = jax.jit(lambda state: time_step(state, len(game.players), include_truncated=True))
    for ply in range(3):
        native = snapshot(env.native)
        assert native.info == {}
        for name in ("observations", "rewards", "players_to_act", "legal_action_masks"):
            for player in game.players:
                value = getattr(native, name)[player]
                assert isinstance(value, jax.Array)
                np.testing.assert_array_equal(value, getattr(host, name)[player])
        np.testing.assert_array_equal(native.terminated, host.terminated)
        np.testing.assert_array_equal(native.truncated, host.truncated)
        if ply < 2:
            actions = np.asarray(env.native.legal_action_mask).argmax(-1)
            host = env.step({p: actions for p in game.players})
    assert host.truncated.all()
    np.testing.assert_array_equal(sum(host.players_to_act.values()), np.ones(env.batch_size))
    with pytest.raises(RuntimeError, match="completed row"):
        env.step({p: actions for p in game.players})


@pytest.mark.parametrize("name,observable", [("connect_four", True), ("kuhn_poker", False)])
def test_observability_is_required_and_fixed(name, observable, monkeypatch, tmp_path):
    from benchmax import config

    assert load_game(f"pgx.{name}").is_fully_observable is observable
    with pytest.raises(FixedParameterError, match="is_fully_observable"):
        load_game(f"pgx.{name}", is_fully_observable=not observable)

    (tmp_path / "pgx.yaml").write_text("{}")
    monkeypatch.setattr(config, "_group_directory", lambda group: tmp_path)
    with pytest.raises(MissingMandatoryValue, match="is_fully_observable"):
        load_game(f"pgx.{name}")


def test_rollout_replays_across_batch_sizes():
    game = load_game("pgx.kuhn_poker")
    def policy(player, observations, action_space, mask):
        return mask / mask.sum(axis=1, keepdims=True)
    expected_returns, expected = game.rollout(policy, episodes=7, seed=13, batch_size=1, collect_data=True)
    for size in (3, 7):
        returns, data = game.rollout(policy, episodes=7, seed=13, batch_size=size, collect_data=True)
        np.testing.assert_array_equal(returns, expected_returns)
        for player in game.players:
            for actual in (data[player], expected[player]):
                order = np.lexsort((actual["step_ids"], actual["episode_ids"]))
                for key in actual:
                    actual[key] = actual[key][order]
            for key in data[player]:
                np.testing.assert_array_equal(data[player][key], expected[player][key])
