"""Native tasks must preserve policy groups through monitoring and export."""

import numpy as np
import pytest

from tests.training_helpers import tiny_training_params

pytest.importorskip("benchmarl")

import torch

from benchmax import list_available_games, load_game
from benchmax.integrations.benchmarl import BenchMARLTaskGame
from benchmax.training import train, train_ippo, train_mappo


def _task(kind):
    if kind == "vmas":
        pytest.importorskip("vmas")
        from benchmarl.environments.vmas.common import VmasTask

        return VmasTask.NAVIGATION.get_from_yaml()

    pytest.importorskip("pettingzoo.mpe.simple_spread_v3", exc_type=ImportError)
    from benchmarl.environments.pettingzoo.common import PettingZooTask

    return PettingZooTask.SIMPLE_SPREAD.get_from_yaml()


def _game(kind, evaluator=None):
    return BenchMARLTaskGame.from_task(_task(kind), name=f"native_{kind}", evaluator=evaluator)


@pytest.mark.parametrize(("kind", "trainer", "device"), [
    ("vmas", train_ippo, "cpu"), ("vmas", train_mappo, "cpu"), ("pettingzoo", train_ippo, "cpu"),
    pytest.param("vmas", train_ippo, "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
])
def test_native_task_snapshots_match_grouped_actor(kind, trainer, device, tmp_path):
    class Evaluator:
        def evaluate(self, game, policy):
            return {"players": len(game.players)}

    game = _game(kind, Evaluator())
    game.benchmarl_agents = dict(zip(game.players, reversed(game.benchmarl_agents.values()), strict=True))
    snapshots = []
    params = tiny_training_params()
    # Different actor weights per group slot make a reversed player mapping observable.
    params["experiment"]["share_policy_params"] = False

    def monitor(reference, metrics, info):
        assert metrics == {"players": len(game.players)}
        snapshots.append((info["step"], reference.result()))

    final = trainer(
        game, steps=1, total_frames=8, seed=7, device=device, params=params, verbose=False,
        backend_params={"torch": {"sampling_device": "auto", "torch_threads": 1}},
        evaluate_every=[0, 1], training_callback=monitor, checkpoint_directory=tmp_path,
    )
    assert [step for step, _ in snapshots] == [0, 1]
    returns, _ = game.rollout(final, episodes=2, seed=7, max_steps=[2, 3])
    assert returns.shape == (2, len(game.players))
    assert np.isfinite(returns).all()

    task = game.benchmarl_task
    env = task.get_env_fun(2, False, 9, "cpu")()
    try:
        observation = env.reset()
        implementation = final._batched_policy_profile
        for group, agents in task.group_map(env).items():
            with torch.inference_mode():
                expected = implementation._policies[group].get_dist(observation.clone()).probs.numpy()
            for index, agent in enumerate(agents):
                player = next(p for p, name in game.benchmarl_agents.items() if name == agent)
                actions = game.action_spaces[player]
                inputs = observation[group, "observation"][..., index, :].reshape(-1, *game.observation_spaces[player])
                mask = np.ones((len(inputs), len(actions)), dtype=bool)
                actual = final(player, inputs.numpy(), actions, mask)
                np.testing.assert_allclose(actual, expected[..., index, :].reshape(actual.shape), atol=1e-7)
                assert not np.allclose(snapshots[0][1](player, inputs.numpy(), actions, mask), actual)
    finally:
        env.close()


def test_named_native_task_policy_artifact_round_trip(tmp_path):
    pytest.importorskip("vmas")
    name = "benchmarl.vmas.navigation"
    assert name in list_available_games()
    game = load_game(name, params={"max_steps": 7})
    assert game.max_episode_steps == 7
    assert game.players == (0, 1, 2)

    policy = train_ippo(game, total_frames=8, seed=7, device="cpu", params=tiny_training_params(), verbose=False)
    restored = policy.save(tmp_path / "native-policy").result()
    for player in game.players:
        observations = np.zeros((2, *game.observation_spaces[player]), dtype=np.float32)
        actions = game.action_spaces[player]
        mask = np.ones((2, len(actions)), dtype=bool)
        mask[0, 0] = False
        np.testing.assert_array_equal(restored(player, observations, actions, mask),
                                      policy(player, observations, actions, mask))


@pytest.mark.parametrize("algorithm", ["benchmarl.iql", "benchmarl.masac"])
def test_native_task_off_policy_snapshots_respect_masks(algorithm):
    game = _game("vmas")
    policy = train(
        game, algorithm, seed=1, total_frames=8, device="cpu", verbose=False,
        params={"experiment": {"off_policy_collected_frames_per_batch": 8, "off_policy_n_envs_per_worker": 2,
                               "off_policy_n_optimizer_steps": 1, "off_policy_train_batch_size": 4},
                "model": {"num_cells": [8]}},
        backend_params={"torch": {"torch_threads": 1}},
    )
    player = game.players[0]
    observations = np.zeros((1, *game.observation_spaces[player]), dtype=np.float32)
    actions = game.action_spaces[player]
    mask = np.ones((1, len(actions)), dtype=bool)
    best = policy(player, observations, actions, mask).argmax()
    mask[0, best] = False
    probabilities = policy(player, observations, actions, mask)
    assert probabilities[0, best] == 0


@pytest.mark.parametrize(("kind", "name"), [
    ("vmas", "benchmarl.vmas.navigation"),
    ("vmas", "benchmarl.vmas.simple_spread"),
    ("pettingzoo", "benchmarl.pettingzoo.simple_spread"),
])
def test_native_game_rollout_is_independent_of_batch_partition(kind, name):
    _task(kind)  # Skip when the optional simulator is unavailable.
    game = load_game(name)

    def uniform(player, observations, actions, legal):
        return legal / legal.sum(axis=-1, keepdims=True)

    options = {"episodes": 4, "seed": 7, "max_steps": [1, 4, 2, 5], "collect_data": True}
    single, single_data = game.rollout(uniform, batch_size=1, **options)
    batched, batched_data = game.rollout(uniform, batch_size=4, **options)
    np.testing.assert_array_equal(batched, single)
    for player in game.players:
        data = batched_data[player]
        order = np.lexsort((data["step_ids"], data["episode_ids"]))
        for key, values in data.items():
            np.testing.assert_array_equal(values[order], single_data[player][key])


def test_native_vmas_masked_steps_and_time_limits():
    pytest.importorskip("vmas")
    from contextlib import closing

    from vmas.simulator.environment.environment import Environment

    task = _task("vmas")
    task.config["max_steps"] = 2
    rng = Environment.vmas_random_state.copy()
    game = BenchMARLTaskGame.from_task(task)
    with closing(game.new_env(batch_size=2)) as env:
        initial = env.reset(seed=[7, 8])
        actions = {player: np.array([0, 0]) for player in game.players}
        env.step(actions, mask=np.array([True, False]))
        result = env.step(actions, mask=np.array([True, False]))
        np.testing.assert_array_equal(result.truncated, [True, False])
        np.testing.assert_array_equal(result.terminated, [False, False])
        for player in game.players:
            np.testing.assert_array_equal(result.observations[player][1], initial.observations[player][1])
            assert result.rewards[player][1] == 0

        reset = env.reset(seed=[9, 10], mask=np.array([True, False]))
        for player in game.players:
            np.testing.assert_array_equal(reset.observations[player][1], initial.observations[player][1])
    assert all(before is after for before, after in zip(rng, Environment.vmas_random_state, strict=True))
