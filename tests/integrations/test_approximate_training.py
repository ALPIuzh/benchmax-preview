"""Exercise response training through the existing BenchMARL adapter."""

import copy

import numpy as np
import pytest

pytest.importorskip("benchmarl")
import torch

from benchmax import PolicyProfile, load_game
from benchmax.evaluation import ApproximateExploitabilityEvaluator, IncompatibleEvaluatorError
from benchmax.execution.specs import EvaluationSpec
from benchmax.games.matrix import MatrixGame
from benchmax.integrations.benchmarl.env import _BatchedBenchmaxEnv
from benchmax.seeding import forbid_entropy
from benchmax.training import train
from benchmax.training.algorithm import load_algorithm
from tests.training_helpers import tiny_training_params


def test_frozen_opponent_inference_is_batched_and_respects_partial_steps():
    game = load_game("rock_paper_scissors")
    calls = []

    def opponent(player, obs, actions, mask):
        calls.append((player, len(obs)))
        return np.broadcast_to([1.0, 0.0, 0.0], mask.shape)

    env = _BatchedBenchmaxEnv(
        game,
        num_envs=3,
        seed=7,
        device="cpu",
        response_player=1,
        opponents=PolicyProfile(opponent),
    )
    try:
        data = env.reset()
        assert env.group_map == {"player_1": ["player_1"]}
        data["player_1", "action"] = torch.ones((3, 1), dtype=torch.int64)
        data["_step"] = torch.tensor([[True], [False], [True]])
        step = env.step(data)["next"]
        assert calls == [(0, 2)]
        assert step["player_1", "reward"].flatten().tolist() == [1.0, 0.0, 1.0]
        assert step["done"].flatten().tolist() == [True, False, True]
    finally:
        env.close()


def test_multiplayer_response_only_acts_for_its_player_and_freezes_every_opponent():
    axes = np.indices((2, 2, 2))
    game = MatrixGame(name="three_player", rewards={p: axes.sum(axis=0) for p in (2, 7, 11)})
    calls = []

    def opponent(player, obs, actions, mask):
        calls.append((player, len(obs)))
        return np.broadcast_to([1.0, 0.0], mask.shape)

    env = _BatchedBenchmaxEnv(
        game, num_envs=3, seed=7, device="cpu", response_player=7, opponents=PolicyProfile(opponent),
    )
    try:
        data = env.reset()
        assert env.group_map == {"player_7": ["player_7"]}
        data["player_7", "action"] = torch.ones((3, 1), dtype=torch.int64)
        data["_step"] = torch.tensor([[True], [False], [True]])
        step = env.step(data)["next"]
        assert calls == [(2, 2), (11, 2)]
        assert step["player_7", "reward"].flatten().tolist() == [1.0, 0.0, 1.0]
        assert step["done"].flatten().tolist() == [True, False, True]
    finally:
        env.close()


@pytest.mark.parametrize("players", [(0, 1), (2, 7, 11)])
def test_general_sum_ppo_trains_each_player(players):
    axes = np.indices((2,) * len(players))
    game = MatrixGame(name="general_sum", rewards={p: 5 + axes[i] for i, p in enumerate(players)})
    reference = PolicyProfile(lambda p, obs, actions, mask: np.broadcast_to([1., 0.], mask.shape))
    evaluator = ApproximateExploitabilityEvaluator(
        total_frames=24, episodes=8, validation_episodes=4, seed=19, device="cpu",
        backend_params={"torch": {"cuda_graphs": False}}, params=tiny_training_params(),
    )
    with forbid_entropy():
        result = game.evaluate(reference, evaluator=evaluator)
    assert result["actual_training_frames"] == 24 * len(players)
    assert set(evaluator.responses) == set(players)
    assert result["approximate_nash_conv"] == sum(result["player_improvements"].values())
    assert "approximate_exploitability" not in result


@pytest.mark.parametrize("name", [
    "rock_paper_scissors", "kuhn_poker", "phantom_tic_tac_toe", "abrupt_phantom_tic_tac_toe",
    "dark_hex_3x3", "abrupt_dark_hex_3x3", "liars_dice_2d5f", "gridworld_3x3",
])
def test_registered_evaluator_trains_both_sides_with_a_fixed_callable_and_portable_config(name, tmp_path):
    config = {
        "name": "approximate_exploitability",
        "total_frames": 24,
        "restarts": 1,
        "episodes": 8,
        "validation_episodes": 4,
        "seed": 19,
        "device": "cpu",
        "backend_params": {"torch": {"cuda_graphs": False}},
        "params": tiny_training_params(),
    }
    game = load_game(name, evaluator=config)
    reference = PolicyProfile(lambda p, obs, actions, mask: mask / mask.sum(axis=1, keepdims=True))
    with forbid_entropy():
        result = game.evaluate(reference)
    assert result["response_initialization"] == "random"
    assert result["response_algorithm"] == "benchmarl.ippo"
    assert result["training_frames_per_restart"] == 24
    assert result["actual_training_frames"] == 48
    assert result["evaluated_checkpoints_per_player"] == {p: 3 for p in game.players}
    assert set(game.evaluator.responses) == set(game.players)
    assert np.isfinite(result["approximate_exploitability"])
    exact = game.discount is not None or name == "rock_paper_scissors"
    assert result["return_estimation"] == ("exact_model" if exact else "monte_carlo")
    # The existing configuration/spec mechanism carries the complete evaluation
    # budget and seeds; no new job type is necessary.
    policy_path = tmp_path / "policy.json"
    policy_path.write_text("{}")
    spec = EvaluationSpec.create(game=name, game_overrides={"evaluator": config}, policy=str(policy_path))
    restored = EvaluationSpec.from_document(spec.to_document())
    assert restored.game.resolved["evaluator"]["seed"] == 19
    assert restored.game.resolved["evaluator"]["params"] == game.evaluator.params
    for group, overrides in tiny_training_params().items():
        for key, value in overrides.items():
            assert game.evaluator.params[group][key] == value
    assert restored.game.resolved["evaluator"]["backend_params"]["torch"]["cuda_graphs"] is False
    from benchmax.integrations.benchmarl.evidence import resolve

    assert resolve(restored).requirements["accelerator"] == "none"


def test_checkpoint_selection_retains_an_early_greedy_response_when_training_regresses(monkeypatch):
    from benchmax import config
    from benchmax.evaluation import DiscountedNashGapEvaluator
    from benchmax.games.tabular.game import TabularZeroSumMarkovGame
    from benchmax.training import RegisteredAlgorithm

    game = TabularZeroSumMarkovGame(
        name="continuing", transitions=np.ones((1, 2, 2, 1)), payoffs=np.array([[[5, 3], [8, 6]]]),
        initial_state_distribution=np.ones(1), discount=0.5,
        evaluator=DiscountedNashGapEvaluator(),
    )
    reference = PolicyProfile(lambda p, obs, actions, mask: np.broadcast_to([1., 0.], mask.shape))

    original_aliases = config._aliases

    def aliases(group):
        entries = original_aliases(group)
        if group == "algorithm":
            entries["response_preset"] = {
                "_extends_": "benchmarl.ippo", "_params_": {"experiment": {"lr": 0.00123}},
            }
        return entries

    monkeypatch.setattr(config, "_aliases", aliases)

    def best_response(self, game, opponents, player, *, seed, checkpoint_frames, on_checkpoint):
        assert self.configuration["params"]["experiment"]["lr"] == 0.00123
        assert checkpoint_frames == (8, 16)
        for frames, probabilities in ((8, [0.2, 0.8]), (16, [0.8, 0.2])):
            def response(p, obs, actions, mask, probabilities=probabilities):
                assert p == player
                return np.broadcast_to(probabilities, mask.shape)

            policy = PolicyProfile(response)
            on_checkpoint(policy, frames)
        return policy

    monkeypatch.setattr(RegisteredAlgorithm, "best_response", best_response)
    evaluator = ApproximateExploitabilityEvaluator(algorithm="response_preset", total_frames=16, checkpoints=2)
    result = game.evaluate(reference, evaluator=evaluator)
    assert result["selected_response_frames"] == {0: 8, 1: 8}
    assert result["response_action_modes"] == {0: "greedy", 1: "greedy"}
    assert result["approximate_exploitability"] == 5
    assert result["approximate_exploitability"] == pytest.approx(game.evaluate(reference)["exploitability"])
    assert result["response_returns"] == {0: 16, 1: -6}


def test_submitted_approximation_matches_direct_evaluation(tmp_path, monkeypatch, tiny_trained_policy):
    from benchmax.execution import Job
    from benchmax.execution.artifacts.policies import write_policy

    monkeypatch.setenv("BENCHMAX_RUNS", str(tmp_path / "runs"))
    _, policy, training = tiny_trained_policy
    write_policy(policy, training, tmp_path / "policy")
    manifest = tmp_path / "policy" / "manifest.json"
    game = load_game(
        "rock_paper_scissors",
        evaluator={
            "name": "approximate_exploitability",
            "total_frames": 8,
            "restarts": 1,
            "episodes": 16,
            "validation_episodes": 8,
            "seed": 23,
            "device": "cpu",
            "params": tiny_training_params(),
        },
    )
    expected = game.evaluate(manifest, output=tmp_path / "direct.json")
    job = game.evaluate(manifest, submit=True, output=tmp_path / "submitted.json").run()
    actual = job.result(timeout=45)
    assert actual == expected
    assert Job.open(job.id).result() == actual


def _actor_state(profile, player):
    return profile._batched_policy_profile._state_dicts()[player]


def _critic_state(experiment, player):
    from benchmax.integrations.benchmarl.env import _group_name

    loss = experiment.losses[_group_name(player)]
    with loss.critic_network_params.to_module(loss.critic_network):
        return copy.deepcopy(loss.critic_network.state_dict())


def test_responses_start_from_an_initial_actor_and_critic_or_from_fresh_weights(monkeypatch):
    from benchmax.integrations.benchmarl import training

    game = load_game("rock_paper_scissors")
    params = tiny_training_params()
    reference = train(game, "ippo", total_frames=16, seed=3, device="cpu", verbose=False, params=params)
    # A zero learning rate leaves every starting weight in place.
    frozen = {"experiment": {**params["experiment"], "lr": 0.0}, "model": params["model"]}
    trainer = load_algorithm("ippo", game=game, total_frames=8, device="cpu", verbose=False, params=frozen)
    experiments = []
    create = training._create_experiment
    monkeypatch.setattr(training, "_create_experiment", lambda *args, **kwargs: experiments.append(
        create(*args, **kwargs)) or experiments[-1])

    fresh = trainer.best_response(game, reference, 0, seed=5)
    critic = _critic_state(experiments[-1], 0)
    warm = trainer.best_response(game, reference, 0, seed=6, initial_policy=reference, initial_critic=critic)

    for name, value in _actor_state(reference, 0).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(_actor_state(warm, 0)[name], value)
    assert any(
        not torch.equal(_actor_state(fresh, 0)[name], value)
        for name, value in _actor_state(reference, 0).items() if isinstance(value, torch.Tensor)
    )
    for name, value in _critic_state(experiments[-1], 0).items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, critic[name])

    critic = {name: value[..., :1] if isinstance(value, torch.Tensor) else value for name, value in critic.items()}
    with pytest.raises(ValueError, match="initial critic does not match"):
        trainer.best_response(game, reference, 0, seed=6, initial_policy=reference, initial_critic=critic)
    with pytest.raises(ValueError, match="trained BenchMARL policy"):
        trainer.best_response(game, reference, 0, seed=6, initial_policy=PolicyProfile(lambda p, o, a, m: m))


def test_warm_start_trains_with_the_reference_algorithm_and_settings(tmp_path):
    from benchmax.execution.artifacts.policies import write_policy
    from benchmax.execution.specs import TrainingSpec

    game = load_game("kuhn_poker")
    # Shared PPO settings: an 8-unit model and 8-frame batches.
    params = {"envs": 2, "steps": 4, "width": 8, "minibatch": 4, "epochs": 1}
    reference = train(game, "ippo", total_frames=16, seed=3, device="cpu", verbose=False, params=params)
    spec = TrainingSpec.create(game="kuhn_poker", algorithm="ippo", seed=3, total_frames=16,
                               algorithm_overrides={"params": params})
    write_policy(reference, spec, tmp_path / "policy")
    # The registered preset trains MAPPO responses with grouped BenchMARL settings
    # and a 64x64 model; a warm start must keep the reference's IPPO settings.
    evaluated = load_game("kuhn_poker", evaluator={
        "name": "approximate_exploitability", "algorithm": "benchmarl.mappo", "warm_start": True, "total_frames": 16,
        "episodes": 8, "validation_episodes": 4, "seed": 2, "device": "cpu",
        "backend_params": {"torch": {"cuda_graphs": False}},
    })

    for policy in (reference, tmp_path / "policy" / "manifest.json"):
        result = evaluated.evaluate(policy)
        assert result["response_initialization"] == "reference"
        assert result["response_algorithm"] == "ippo"
        assert result["evaluated_checkpoints_per_player"] == {p: 2 for p in game.players}
        assert result["actual_training_frames"] == 2 * 16


def test_training_reset_horizon_truncates_only_response_training(monkeypatch):
    from benchmax.integrations.benchmarl.env import _BenchmaxTask

    game = load_game("gridworld_3x3", evaluator={
        "name": "approximate_exploitability", "total_frames": 24, "training_reset_horizon": 3, "episodes": 8,
        "validation_episodes": 4, "device": "cpu", "backend_params": {"torch": {"cuda_graphs": False}},
        "params": tiny_training_params(),
    })
    horizon, horizons = game.max_episode_steps, []
    task = _BenchmaxTask.__init__

    def record(self, received, **kwargs):
        horizons.append(kwargs["max_episode_steps"])
        task(self, received, **kwargs)

    monkeypatch.setattr(_BenchmaxTask, "__init__", record)
    reference = PolicyProfile(lambda p, obs, actions, mask: mask / mask.sum(axis=1, keepdims=True))
    result = game.evaluate(reference)
    assert horizons == [3, 3]
    assert game.max_episode_steps == horizon
    assert result["training_reset_horizon"] == 3
    assert result["return_estimation"] == "exact_model"
    with pytest.raises(IncompatibleEvaluatorError, match="training_reset_horizon"):
        load_game("kuhn_poker").evaluate(reference, evaluator=ApproximateExploitabilityEvaluator(training_reset_horizon=3))
