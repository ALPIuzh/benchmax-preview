"""Best responses for trained BenchMARL experiments."""

import tempfile
from pathlib import Path

import pytest

pytest.importorskip("benchmarl")

import torch
from benchmarl.algorithms import IppoConfig, IqlConfig
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.models import MlpConfig
from tensordict import TensorDict

from benchmax import load_game
from benchmax.evaluation import ApproximateExploitabilityEvaluator
from benchmax.integrations.benchmarl.best_response import _group_values
from benchmax.integrations.benchmarl.env import _BenchmaxTask


def _experiment(algorithm, *, frames, folder, task=None, **settings):
    config = ExperimentConfig.get_from_yaml()
    for key, value in {
        "save_folder": str(folder), "loggers": [], "create_json": False, "evaluation": False,
        "checkpoint_interval": 0, "checkpoint_at_end": False, "max_n_frames": frames,
        "sampling_device": "cpu", "train_device": "cpu", "buffer_device": "cpu", "lr": 3e-3,
        "on_policy_collected_frames_per_batch": 64, "on_policy_n_envs_per_worker": 16,
        "on_policy_minibatch_size": 32, "on_policy_n_minibatch_iters": 4,
        "off_policy_collected_frames_per_batch": 16, "off_policy_n_envs_per_worker": 4,
        "off_policy_train_batch_size": 8, "off_policy_n_optimizer_steps": 1, "off_policy_memory_size": 64,
        "off_policy_init_random_frames": 0, "exploration_anneal_frames": 16, **settings,
    }.items():
        setattr(config, key, value)
    task = task or _BenchmaxTask(load_game("rock_paper_scissors"), max_episode_steps=1)
    model = MlpConfig(num_cells=[16], activation_class=torch.nn.Tanh, layer_class=torch.nn.Linear)
    experiment = Experiment(
        task=task, algorithm_config=algorithm.get_from_yaml(), model_config=model, seed=0, config=config,
    )
    experiment.run()
    return experiment


@pytest.fixture(scope="module")
def ippo_reference():
    with tempfile.TemporaryDirectory() as folder:
        yield _experiment(IppoConfig, frames=64, folder=folder)


def _evaluator(**settings):
    return ApproximateExploitabilityEvaluator(**{
        "total_frames": 1024, "episodes": 64, "validation_episodes": 32, "batch_size": 32, "seed": 3,
        "deterministic_reference": True, "warm_start": True, **settings,
    })


def _intercept_runs(monkeypatch):
    runs = []
    monkeypatch.setattr(Experiment, "run", lambda experiment: runs.append(experiment) or experiment.close())
    return runs


def test_responses_against_frozen_greedy_opponents_recover_exact_nash_conv(ippo_reference):
    # Every pure Rock-Paper-Scissors profile has NashConv 2; winning every episode shows opponents never explore.
    metrics = _evaluator().evaluate_experiment(ippo_reference)

    assert metrics["reference_action_mode"] == "greedy"
    assert metrics["response_returns"] == {"player_0": 1.0, "player_1": 1.0}
    assert metrics["player_improvements"] == {
        player: 1.0 - value for player, value in metrics["expected_returns"].items()
    }
    assert metrics["approximate_nash_conv"] == pytest.approx(2.0)
    assert metrics["response_policy_sources"] == {
        player: "trained" if value < 1.0 else "reference" for player, value in metrics["expected_returns"].items()
    }
    assert metrics["response_initialization"] == "reference"
    assert metrics["group_value"] == "sum"
    assert "approximate_exploitability" not in metrics


def test_responses_default_to_fresh_networks_against_a_stochastic_reference(monkeypatch, ippo_reference):
    runs = _intercept_runs(monkeypatch)
    metrics = ApproximateExploitabilityEvaluator(
        total_frames=64, checkpoints=1, episodes=8, validation_episodes=4, batch_size=8,
    ).evaluate_experiment(ippo_reference)

    assert metrics["reference_action_mode"] == "stochastic"
    assert metrics["response_initialization"] == "random"
    reference = ippo_reference.algorithm.get_policy_for_loss("player_0").state_dict()
    response = runs[0].algorithm.get_policy_for_loss("player_0").state_dict()
    assert any(not torch.equal(response[name], value) for name, value in reference.items())


def test_response_runs_start_from_reference_networks_with_fresh_training_state(monkeypatch, tmp_path):
    reference = _experiment(IqlConfig, frames=64, folder=tmp_path)
    assert float(reference.group_policies["player_0"][-1].eps) == pytest.approx(reference.config.exploration_eps_end)
    runs = _intercept_runs(monkeypatch)

    _evaluator(total_frames=16, checkpoints=1).evaluate_experiment(reference)

    assert [list(run.group_map) for run in runs] == [["player_0"], ["player_1"]]
    for run in runs:
        (learner,) = run.group_map
        for name, value in run.algorithm.get_policy_for_loss(learner).state_dict().items():
            torch.testing.assert_close(value, reference.algorithm.get_policy_for_loss(learner).state_dict()[name])
        assert float(run.group_policies[learner][-1].eps) == pytest.approx(run.config.exploration_eps_init)
        assert all(not optimizer.state for optimizer in run.optimizers[learner].values())
        assert len(run.replay_buffers[learner]) == 0


def test_response_runs_train_only_the_learner_with_the_reference_discount(monkeypatch, ippo_reference):
    runs = _intercept_runs(monkeypatch)
    _evaluator(total_frames=64, checkpoints=1).evaluate_experiment(ippo_reference)

    assert [list(run.group_map) for run in runs] == [["player_0"], ["player_1"]]
    for run in runs:
        assert run.config.gamma == ippo_reference.config.gamma
        assert list(run.test_env.full_action_spec.keys()) == list(run.group_map)


@pytest.mark.parametrize(("library", "task_name", "config"), [
    ("vmas", "VmasTask", {"max_steps": 10}),
    ("pettingzoo", "PettingZooTask", {"max_cycles": 10}),
])
def test_multi_agent_tasks_are_evaluated_per_group(library, task_name, config, tmp_path):
    pytest.importorskip(library)
    from benchmarl import environments

    task = getattr(environments, task_name).SIMPLE_TAG.get_from_yaml()
    task.config.update(config)
    reference = _experiment(IppoConfig, frames=64, folder=tmp_path, task=task)

    evaluator = _evaluator(total_frames=64, checkpoints=1, episodes=8, validation_episodes=4, batch_size=4)
    metrics = evaluator.evaluate_experiment(reference)

    assert metrics["group_sizes"] == {group: len(agents) for group, agents in reference.group_map.items()}
    assert metrics["actual_training_frames"] > 0


def test_checkpoint_files_are_restored_and_evaluated(tmp_path):
    reference = _experiment(IppoConfig, frames=64, folder=tmp_path, checkpoint_at_end=True)
    (checkpoint,) = Path(reference.folder_name, "checkpoints").glob("*.pt")

    metrics = _evaluator().evaluate_experiment(checkpoint)

    assert metrics["approximate_nash_conv"] == pytest.approx(2.0)


def test_task_parameters_name_benchmarl_settings(ippo_reference):
    with pytest.raises(ValueError, match="unknown response parameter groups"):
        _evaluator(params={"critic": {"lr": 0.1}}).evaluate_experiment(ippo_reference)
    with pytest.raises(ValueError, match="apply to games"):
        ApproximateExploitabilityEvaluator(response_profiles={}).evaluate_experiment(ippo_reference)


def test_group_values_sum_or_average_agents_until_the_first_done():
    # Two agents over three steps; the episode ends at step two.
    rewards = torch.tensor([[[1.0], [3.0]], [[2.0], [4.0]], [[100.0], [100.0]]])
    rollout = TensorDict({
        "team": TensorDict({}, batch_size=(3, 2)),
        "next": TensorDict({
            "team": TensorDict({"reward": rewards}, batch_size=(3, 2)),
            "done": torch.tensor([[False], [True], [False]]),
        }, batch_size=(3,)),
    }, batch_size=(3,))

    assert _group_values(rollout, "team", "sum") == 10.0
    assert _group_values(rollout, "team", "mean") == 5.0


def test_shared_rewards_count_once_per_agent():
    rollout = TensorDict({
        "team": TensorDict({}, batch_size=(2, 3)),
        "next": TensorDict({
            "reward": torch.tensor([[1.0], [2.0]]),
            "done": torch.tensor([[False], [False]]),
        }, batch_size=(2,)),
    }, batch_size=(2,))

    assert _group_values(rollout, "team", "sum") == 9.0
    assert _group_values(rollout, "team", "mean") == 3.0
