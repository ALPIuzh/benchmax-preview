from dataclasses import FrozenInstanceError
from functools import partial
from unittest.mock import Mock

import pytest

from benchmax import Algorithm, PolicyProfile, load_algorithm, load_game, training
from benchmax.training import list_available_algorithms, train
from benchmax.training.algorithm import _backend_options
from tests.process_helpers import assert_python_succeeds


def test_bundled_algorithms_and_presets_are_listed() -> None:
    algorithms = list_available_algorithms()

    assert [name for name in algorithms if not name.startswith("presets.")] == [
        "cfr", "cfr_plus", "ippo", "iql", "jax_ippo", "jax_mappo", "mappo",
    ]
    assert "presets.ippo_kuhn_poker" in algorithms
    assert "presets.iql_gridworld_3x3" in algorithms
    assert not any(name.startswith("_") for name in algorithms)


def test_an_unknown_attribute_is_an_attribute_error() -> None:
    with pytest.raises(AttributeError, match="has no attribute 'nonexistent'"):
        _ = training.nonexistent


@pytest.mark.parametrize("alias,algorithm", [
    ("train_ippo", "ippo"), ("train_mappo", "mappo"), ("train_iql", "benchmarl.iql"),
])
def test_training_aliases_select_the_algorithm(alias, algorithm) -> None:
    job = getattr(training, alias)(load_game("kuhn_poker"), seed=7, device="cpu", total_frames=8, submit=True)
    document = job.to_document()
    assert document["algorithm"]["name"] == algorithm
    assert document["total_frames"] == 8 and document["device"] == "cpu" and document["seed"] == 7


@pytest.mark.parametrize("submit", [False, True])
def test_training_rejects_a_game_of_the_wrong_type(submit) -> None:
    with pytest.raises(TypeError, match="game must be a BenchMAX Game"):
        train("kuhn_poker", submit=submit)  # type: ignore[arg-type]


@pytest.mark.parametrize("algorithm", ["cfr", "cfr_plus"])
def test_cfr_trains_an_evaluable_kuhn_policy(algorithm: str) -> None:
    game = load_game("kuhn_poker")
    result = game.evaluate(train(game, algorithm=algorithm, iterations=1000))

    assert result["exploitability"] < 0.01


def test_cfr_handles_simultaneous_decisions() -> None:
    game = load_game("rock_paper_scissors")
    result = game.evaluate(train(game, algorithm="cfr", iterations=1))

    assert result["exploitability"] == pytest.approx(0.0)


def test_cfr_rejects_distinct_histories_its_observation_policy_cannot_represent() -> None:
    game = load_game("openspiel.connect_four", params={"rows": 2, "columns": 3, "x_in_row": 3}, evaluator="nash_conv")

    with pytest.raises(ValueError, match="observations and legal actions must distinguish information sets"):
        train(game, algorithm="cfr", iterations=1)


def test_cfr_rejects_information_states_that_forget_the_players_own_action() -> None:
    from benchmax.core import GameTreeNode
    class ForgetfulNode(GameTreeNode):
        def __init__(self, turn=0):
            self.turn = turn

        def returns(self):
            return {0: 0, 1: 0} if self.turn == 2 else None

        def chance_outcomes(self):
            return ()

        def players_to_act(self):
            return (0,)

        def observation(self, player):
            return (0.0,)

        def legal_actions(self, player):
            return (0, 1, 2)

        def chance_child(self, action):
            raise NotImplementedError

        def child(self, actions):
            return ForgetfulNode(self.turn + 1)

    game = load_game("rock_paper_scissors")
    game.new_tree = ForgetfulNode

    with pytest.raises(ValueError, match="imperfect recall"):
        train(game, algorithm="cfr", iterations=1)


def test_direct_training_calls_an_update_once_per_step() -> None:
    calls = []

    game = load_game("kuhn_poker")

    def update(configured_game, *, seed):
        calls.append((configured_game, seed))

    assert train(game, update, steps=3, seed=7) is None
    assert len(calls) == 3
    assert all(configured_game is game and seed == 7 for configured_game, seed in calls)


@pytest.mark.parametrize("update,steps,message", [
    (lambda game, *, seed: None, None, "steps is required for a plain update callable"),
    (lambda game: None, 1, "unexpected keyword argument 'seed'"),
    (None, 1, "algorithm must be a registered name"),
])
def test_invalid_update_inputs_are_rejected(update, steps, message):
    with pytest.raises((TypeError, ValueError), match=message):
        train(load_game("kuhn_poker"), update, steps=steps, seed=7)


def test_submitted_training_requires_a_registered_algorithm() -> None:
    with pytest.raises(ValueError, match="requires a registered algorithm"):
        train(load_game("kuhn_poker"), lambda game, *, seed: None, steps=1, seed=7, submit=True)


def test_update_must_return_none() -> None:
    with pytest.raises(TypeError, match="update must return None"):
        train(load_game("kuhn_poker"), lambda game, *, seed: object(), steps=1, seed=7)


@pytest.mark.parametrize("submit", [False, True])
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"algorithm": ""}, "algorithm must be a non-empty string"),
        ({"seed": -1}, r"seed must lie in \[0, 2\*\*31\)"),
        ({"seed": 2**31}, r"seed must lie in \[0, 2\*\*31\)"),
        ({"device": ""}, "device must be a non-empty string"),
        ({"total_frames": 0}, "total_frames must be a positive integer"),
        ({"verbose": "yes"}, "verbose must be a bool"),
        ({"steps": 0}, "steps must be a positive integer"),
    ],
)
def test_training_validates_portable_fields_at_the_public_boundary(submit, arguments, message) -> None:
    game = load_game("rock_paper_scissors")

    with pytest.raises((TypeError, ValueError), match=message):
        train(game, submit=submit, **({"algorithm": "cfr", "seed": 7} | arguments))


def test_training_runtimes_are_loaded_only_for_execution(tmp_path) -> None:
    assert_python_succeeds(
        f"""
        import builtins
        from pathlib import Path
        import pytest

        real_import, attempted = builtins.__import__, []
        def blocked(name, *args, **kwargs):
            if name.split(".")[0] in {{"benchmarl", "jax", "flax", "optax"}}:
                attempted.append(name)
                raise ModuleNotFoundError(f"blocked training runtime: {{name}}")
            return real_import(name, *args, **kwargs)
        builtins.__import__ = blocked

        from benchmax import load_algorithm, load_game
        from benchmax.execution.jobs.workload import execute_workload
        from benchmax.execution.specs import validate_workload_resolution
        from benchmax.training import list_available_algorithms, train

        assert "mappo" in list_available_algorithms()
        game = load_game("rock_paper_scissors")
        job = train(game, "mappo", seed=7, submit=True)
        spec = job._prepare()
        validate_workload_resolution(spec)
        assert job.config["algorithm"]["resolved"]["backend"] == "auto"
        assert load_algorithm("cfr").backend == "numpy"
        assert not attempted

        for name, extra in (("mappo", "training"), ("jax_ippo", "jax")):
            with pytest.raises(ModuleNotFoundError) as error:
                load_algorithm(name, game=game)
            assert f"install benchmax[{{extra}}]" in str(error.value)
        with pytest.raises(ModuleNotFoundError, match="submit=True"):
            train(game, "mappo", seed=7)
        with pytest.raises(ModuleNotFoundError, match="install benchmax"):
            execute_workload(spec, Path({str(tmp_path / 'result.json')!r}))
        """,
        timeout=10,
    )


@pytest.mark.parametrize("name", ["ippo", "mappo"])
def test_loading_an_automatic_backend_requires_a_game(name):
    with pytest.raises(ValueError, match="automatic backend selection requires game"):
        load_algorithm(name)


@pytest.mark.parametrize("name", [None, "", 7])
def test_loading_requires_an_algorithm_name(name):
    with pytest.raises(TypeError, match="algorithm must be a non-empty string"):
        load_algorithm(name)


@pytest.mark.parametrize("run", [False, True], ids=["load", "train"])
def test_invalid_provider_options_fail_before_training(run):
    call = partial(train, load_game("rock_paper_scissors"), seed=7) if run else load_algorithm
    with pytest.raises(ValueError, match="iterations must be a positive integer"):
        call("cfr", iterations=0)

    with pytest.raises(ValueError, match="PPO backend must be jax or torch"):
        call("ippo", backend="missing")

    with pytest.raises(ValueError, match="rollout size must be divisible by minibatch size"):
        call("jax_ippo", params={"envs": 4, "steps": 4, "minibatch": 7})


def test_loaded_configuration_is_detached_from_caller_mutations():
    pytest.importorskip("benchmarl")
    params = {"experiment": {"lr": 1e-4}}
    algorithm = load_algorithm("mappo", backend="torch", params=params)
    params["experiment"]["lr"] = 0.5
    algorithm.configuration["params"]["experiment"]["lr"] = 0.9
    assert algorithm.configuration["params"]["experiment"]["lr"] == 1e-4
    job = train(load_game("kuhn_poker"), algorithm, seed=7, submit=True)
    document = job.to_document()
    document["algorithm"]["resolved"]["params"]["experiment"]["lr"] = 0.9
    assert job.to_document()["algorithm"]["resolved"]["params"]["experiment"]["lr"] == 1e-4


@pytest.fixture
def counter_algorithm():
    instances = []

    class Counter(Algorithm):
        steps = 1

        def __init__(self, game, *, seed, increment=1, steps=None):
            super().__init__(game, seed=seed)
            self.count, self.closed, self.increment, self.constructor_steps = 0, False, increment, steps
            instances.append(self)

        def __call__(self):
            self.count += self.increment

        def policy_snapshot(self):
            return PolicyProfile(lambda *args: None)

        def close(self):
            self.closed = True

    return Counter, instances


def test_reusing_an_algorithm_starts_with_fresh_learner_state(monkeypatch, counter_algorithm):
    from benchmax.registry import _ALGORITHMS

    Counter, instances = counter_algorithm
    build = Mock(return_value=partial(Counter))
    monkeypatch.setattr(_ALGORITHMS, "load", build)
    algorithm = load_algorithm("cfr")
    build.assert_called_once()
    assert not instances
    game = load_game("rock_paper_scissors")
    for seed in (7, 19):
        train(game, algorithm, seed=seed)

    assert [(instance.seed, instance.count) for instance in instances] == [(7, 1), (19, 1)]
    build.assert_called_once()


@pytest.mark.parametrize("game_name,runtime,params", [
    ("kuhn_poker", "benchmarl", {"experiment": {"lr": 1e-4}}), ("pgx.kuhn_poker", "pgx", {"lr": 1e-4}),
])
def test_loaded_and_named_algorithms_produce_the_same_job(game_name, runtime, params):
    pytest.importorskip(runtime)
    game = load_game(game_name)
    settings = {"total_frames": 24, "device": "cpu", "params": params}
    named = train(game, "mappo", seed=7, submit=True, **settings)._prepare()
    loaded = train(game, load_algorithm("mappo", game=game, **settings), seed=7, submit=True)._prepare()
    assert named.to_document() == loaded.to_document()
    assert named.algorithm.overrides == {"params": params}
    assert named.algorithm.resolved["backend"] == "auto"


def test_a_loaded_algorithm_rejects_a_game_that_selects_another_backend():
    pytest.importorskip("pgx")
    algorithm = load_algorithm("ippo", game=load_game("pgx.kuhn_poker"))
    with pytest.raises(ValueError, match="resolves differently for this game"):
        train(load_game("kuhn_poker"), algorithm, seed=7, submit=True)


@pytest.mark.parametrize("steps", [None, 3])
def test_submitted_jobs_record_steps_only_when_requested(steps):
    game = load_game("kuhn_poker")
    named = train(game, "cfr", seed=7, steps=steps, submit=True)._prepare()
    loaded = train(game, load_algorithm("cfr"), seed=7, steps=steps, submit=True)._prepare()
    assert named.steps == loaded.steps == steps
    assert ("steps" in named.to_document()) is (steps is not None)
    assert named.to_document() == loaded.to_document()


def test_loaded_algorithm_settings_cannot_be_reassigned():
    algorithm = load_algorithm("cfr")
    with pytest.raises(FrozenInstanceError):
        algorithm.total_frames = 8


@pytest.mark.parametrize("submit", [False, True])
def test_loaded_algorithm_rejects_conflicting_settings(submit):
    with pytest.raises(ValueError, match="bind settings with load_algorithm"):
        train(load_game("kuhn_poker"), load_algorithm("cfr"), seed=7, submit=submit, iterations=20)


def test_custom_algorithm_constructor_receives_game_seed_and_options(counter_algorithm):
    Counter, instances = counter_algorithm
    game = load_game("kuhn_poker")
    for seed in (7, 19):
        assert isinstance(train(game, Counter, steps=3, seed=seed, params={"increment": 2, "steps": 99}), PolicyProfile)

    assert len(instances) == 2 and instances[0] is not instances[1]
    assert [instance.seed for instance in instances] == [7, 19]
    assert all(instance.game is game and instance.count == 6 and instance.closed for instance in instances)
    assert all(instance.name == "Counter" and instance.constructor_steps == 99 for instance in instances)


def test_custom_algorithm_instances_are_rejected():
    game = load_game("kuhn_poker")
    with pytest.raises(TypeError, match="pass the Algorithm class, not an instance"):
        train(game, Algorithm(game, seed=7), steps=1)


def test_monitoring_requires_snapshot_support_before_any_updates(tmp_path):
    calls = []
    with pytest.raises(ValueError, match="policy_snapshot"):
        training.train(load_game("kuhn_poker"), lambda game, *, seed: calls.append(1), steps=3, evaluate_every=1,
                       checkpoint_directory=tmp_path)
    assert calls == []


def test_update_failure_closes_algorithm():
    class Broken(Algorithm):
        steps = 2

        def __call__(self):
            raise RuntimeError("update failed")

        def close(self):
            closed.append(self)

    closed = []
    with pytest.raises(RuntimeError, match="update failed"):
        train(load_game("kuhn_poker"), Broken, seed=7)
    assert len(closed) == 1


@pytest.mark.parametrize("submit", [True, False])
def test_custom_algorithm_cannot_impersonate_registration(submit):
    class Custom(Algorithm):
        _origin = object()

        def __call__(self):
            pass

    if submit:
        with pytest.raises(ValueError, match="custom Algorithm classes.*submit=False"):
            train(load_game("kuhn_poker"), Custom, steps=1, submit=True)
    else:
        assert train(load_game("kuhn_poker"), Custom, steps=1) is None


@pytest.mark.parametrize("options, message", [
    ({"increment": 2}, "options must be passed in params"),
    ({"params": 2}, "params must be a mapping"),
])
def test_custom_constructor_params_reject_invalid_inputs(options, message):
    with pytest.raises(TypeError, match=message):
        train(load_game("kuhn_poker"), Algorithm, steps=1, **options)


@pytest.mark.parametrize("settings,error", [
    ({"torch": False}, TypeError), ({3: {}}, TypeError),
    ({"jax": {"cuda_graphs": True}}, ValueError), ({"torhc": {}}, ValueError),
])
def test_loading_rejects_invalid_backend_params_before_importing_jax(settings, error):
    with pytest.raises(error, match="backend_params|JAX backend params"):
        load_algorithm("jax_ippo", backend_params=settings)


def test_cfr_accepts_cpu_and_rejects_a_frame_budget():
    game = load_game("kuhn_poker")
    assert train(game, "cfr", iterations=2, seed=7, device="cpu") is not None
    with pytest.raises(ValueError, match="iterations, not total_frames"):
        train(game, "cfr", total_frames=2, seed=7)


def test_backend_options_support_algorithm_defined_backends():
    settings = {"custom": {"threads": 2}, "other": {"threads": 3}}
    assert _backend_options(settings, "custom", supported_backends=("custom", "other")) == {"threads": 2}
