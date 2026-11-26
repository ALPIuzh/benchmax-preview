from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from tests.training_helpers import tiny_training_params

pytest.importorskip("benchmarl")

import torch

from benchmax import load_game
from benchmax.integrations.benchmarl import training as benchmarl_training
from benchmax.policy import PolicyProfile
from benchmax.training import list_available_algorithms, train, train_ippo, train_mappo
from benchmax.training.algorithm import load_algorithm


def test_self_play_checkpoints_freeze_both_players_without_changing_training():
    game = load_game("kuhn_poker")
    options = {"total_frames": 24, "device": "cpu", "verbose": False, "params": tiny_training_params()}
    expected = train(game, "benchmarl.ippo", seed=7, **options)._batched_policy_profile._state_dicts()
    trainer = benchmarl_training._build_settings(name="ippo", **options)
    snapshots, original_states = [], []

    def capture(policy, frames):
        snapshots.append((policy, frames))
        original_states.append({
            player: {name: value.clone() for name, value in state.items() if isinstance(value, torch.Tensor)}
            for player, state in policy._batched_policy_profile._state_dicts().items()
        })

    actual = benchmarl_training._BenchMARLAlgorithm._train(
        game, settings=trainer, seed=7, checkpoint_frames=(8, 24), on_checkpoint=capture
    )
    assert [frames for _, frames in snapshots] == [8, 24]
    for (snapshot, _), original in zip(snapshots, original_states, strict=True):
        state = snapshot._batched_policy_profile._state_dicts()
        assert set(state) == set(game.players)
        for player in game.players:
            for name, value in original[player].items():
                torch.testing.assert_close(state[player][name], value, rtol=0, atol=0)
    final = actual._batched_policy_profile._state_dicts()
    last_snapshot = snapshots[-1][0]._batched_policy_profile._state_dicts()
    for player in game.players:
        for name, value in expected[player].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(final[player][name], value, rtol=0, atol=0)
                torch.testing.assert_close(last_snapshot[player][name], value, rtol=0, atol=0)


@pytest.fixture
def experiment():
    return SimpleNamespace(
        collector=MagicMock(), close=Mock(), on_policy=True,
        config=SimpleNamespace(get_max_n_iters=lambda _: 1, collected_frames_per_batch=lambda _: 1,
                               n_envs_per_worker=lambda _: 1, collect_with_grad=False),
    )


def test_training_seeds_the_rollout_collector(monkeypatch: pytest.MonkeyPatch, experiment) -> None:
    from benchmax.seeding import derive_seed

    create_experiment = Mock(return_value=experiment)
    update = Mock(return_value=None)
    profile = PolicyProfile(lambda *args: None)
    monkeypatch.setattr(benchmarl_training, "_create_experiment", create_experiment)
    monkeypatch.setattr(benchmarl_training._BenchMARLAlgorithm, "__call__", update)
    snapshot = Mock(return_value=profile)
    monkeypatch.setattr(benchmarl_training, "_policy_from_experiment", snapshot)
    game = load_game("rock_paper_scissors")

    assert train(game, "benchmarl.mappo", seed=17, total_frames=1, device="cpu", verbose=False) is profile

    create_experiment.assert_called_once()
    assert create_experiment.call_args.args[0] is game
    assert create_experiment.call_args.kwargs["seed"] == derive_seed(17, "training", "experiment")
    experiment.collector.set_seed.assert_called_once_with(derive_seed(17, "training", "collector"))
    update.assert_called_once_with()
    snapshot.assert_called_once_with(experiment, game)
    experiment.close.assert_called_once_with()


@pytest.mark.parametrize("failure_at", ["seed", "update", "snapshot"])
def test_training_closes_the_experiment_once_on_failure(monkeypatch, experiment, failure_at) -> None:
    update = Mock(return_value=None)
    snapshot = Mock(return_value=PolicyProfile(lambda *args: None))
    operations = {"seed": experiment.collector.set_seed, "update": update, "snapshot": snapshot}
    operations[failure_at].side_effect = RuntimeError(f"{failure_at} failed")
    monkeypatch.setattr(benchmarl_training, "_create_experiment", Mock(return_value=experiment))
    monkeypatch.setattr(benchmarl_training._BenchMARLAlgorithm, "__call__", update)
    monkeypatch.setattr(benchmarl_training, "_policy_from_experiment", snapshot)

    with pytest.raises(RuntimeError, match=f"{failure_at} failed"):
        train(load_game("rock_paper_scissors"), "benchmarl.mappo", seed=17,
              total_frames=1, device="cpu", verbose=False)

    experiment.close.assert_called_once_with()


@pytest.mark.parametrize("training_function", [train_ippo, train_mappo])
@pytest.mark.parametrize(
    "name,settings",
    [("rock_paper_scissors", {}),
     ("openspiel.connect_four", {"params": {"rows": 2, "columns": 3, "x_in_row": 3}, "evaluator": "nash_conv"})],
)
def test_training_returns_an_evaluable_policy_profile(training_function: Callable[..., PolicyProfile], name, settings):
    game = load_game(name, **settings)
    game.name = f"configured_{game.name}"
    game.action_spaces = {player: tuple(reversed(actions)) for player, actions in game.action_spaces.items()}

    profile = training_function(
        game, total_frames=8, seed=7, device="cpu", verbose=False, params=tiny_training_params()
    )

    results = game.evaluate(profile)

    assert set(results) == {"expected_returns", "player_improvements", "nash_gap", "nash_conv", "exploitability"}
    assert 0 <= results["exploitability"] <= 2
    assert sum(results["expected_returns"].values()) == pytest.approx(0.0)


def test_cpu_training_is_reproducible_within_the_numerical_tolerance() -> None:
    from benchmax.seeding import SEED_SCHEME, forbid_entropy

    game = load_game("rock_paper_scissors")
    settings = {"total_frames": 8, "seed": 7, "device": "cpu", "verbose": False, "params": tiny_training_params()}

    with forbid_entropy():
        first = train_mappo(game, **settings)
        second = train_mappo(game, **settings)

    assert first._portable_training == second._portable_training
    assert first._portable_training.seed == 7
    assert first._portable_training.seed_scheme == SEED_SCHEME
    assert first._portable_training.digest == second._portable_training.digest
    first_state = first._batched_policy_profile._state_dicts()
    second_state = second._batched_policy_profile._state_dicts()

    for player in game.players:
        for name, value in first_state[player].items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, second_state[player][name], rtol=0.0, atol=1e-5)

    first_metrics = game.evaluate(first)
    second_metrics = game.evaluate(second)
    assert first_metrics["nash_conv"] == pytest.approx(second_metrics["nash_conv"], abs=1e-5)
    assert first_metrics["exploitability"] == pytest.approx(second_metrics["exploitability"], abs=1e-5)


@pytest.mark.parametrize("device,options,expected", [
    ("cpu", {}, 3), ("cuda", {}, 1), ("cuda:0", {}, 1),
    ("cpu", {"torch_threads": "auto"}, 3), ("cuda", {"torch_threads": "auto"}, 1),
    ("cuda", {"torch_threads": 1}, 1), ("cuda:0", {"torch_threads": 2}, 2),
    ("cpu", {"torch_threads": 1}, 1), ("cpu", {"torch_threads": 2}, 2),
    ("cuda", {"torch_threads": None}, 3), ("cpu", {"torch_threads": None}, 3),
])
@pytest.mark.parametrize("fail", [False, True])
def test_training_thread_setting_is_scoped_even_on_failure(device, options, expected, fail):
    settings = benchmarl_training._build_settings(name="ippo", **options)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        with (
            pytest.raises(RuntimeError, match="training failed") if fail else nullcontext(),
            benchmarl_training._training_threads(device, settings.torch_threads),
        ):
            assert torch.get_num_threads() == expected
            if fail:
                raise RuntimeError("training failed")
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("threads", [0, -1, True, 1.5, "invalid"])
def test_invalid_training_thread_settings_are_rejected(threads):
    with pytest.raises(ValueError, match="torch_threads"):
        load_algorithm("benchmarl.ippo", backend_params={"torch": {"torch_threads": threads}})


@pytest.mark.parametrize("device,requested,initial,expected", [
    ("cuda", "tf32", "ieee", "tf32"),
    ("cuda:0", "ieee", "tf32", "ieee"),
    ("cuda", "tf32", "none", "tf32"),
    ("cuda", None, "tf32", "tf32"),
    ("cpu", "tf32", "ieee", "ieee"),
])
def test_matmul_precision_is_scoped_even_on_failure(device, requested, initial, expected):
    previous = torch.backends.cuda.matmul.fp32_precision
    try:
        torch.backends.cuda.matmul.fp32_precision = initial
        with (
            pytest.raises(RuntimeError, match="training failed"),
            benchmarl_training._training_matmul_precision(device, requested),
        ):
            assert torch.backends.cuda.matmul.fp32_precision == expected
            raise RuntimeError("training failed")
        assert torch.backends.cuda.matmul.fp32_precision == initial
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous


@pytest.mark.parametrize("precision", [True, 32, "high", "bf16"])
def test_invalid_matmul_precision_is_rejected(precision):
    with pytest.raises(ValueError, match="matmul_precision"):
        load_algorithm("benchmarl.ippo", backend_params={"torch": {"matmul_precision": precision}})


@pytest.mark.parametrize("name", [name for name in list_available_algorithms() if name.startswith("presets.")])
def test_presets_build_from_portable_specs_with_partial_overrides(name):
    from benchmax.execution.specs import TrainingSpec
    from benchmax.integrations.benchmarl.training import _benchmarl_settings

    _, game = name.removeprefix("presets.").split("_", 1)
    spec = TrainingSpec.create(
        game=game, algorithm=name, seed=7, device="cpu", total_frames=32,
        algorithm_overrides={"params": {"experiment": {"lr": 0.000123}}},
    )
    restored = TrainingSpec.from_document(spec.to_document())
    assert restored.to_document() == spec.to_document()
    function = _benchmarl_settings(restored)
    assert function.total_frames == 32
    assert function.experiment.lr == 0.000123
    assert function.model.num_cells == restored.algorithm.resolved["params"]["model"]["num_cells"]
