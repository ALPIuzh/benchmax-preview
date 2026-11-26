"""Configuration identity and workload input boundaries."""

from dataclasses import replace

import pytest

from benchmax import load_game
from benchmax.config import FixedParameterError
from benchmax.execution.specs import EntrySpec, SpecError, TrainingSpec
from benchmax.registry import _GAMES


@pytest.mark.parametrize("name", ["abrupt_dark_hex_3x3", "liars_dice_2d5f", "gridworld_3x3"])
def test_null_params_cannot_remove_fixed_parameters(name):
    with pytest.raises(FixedParameterError):
        load_game(name, params=None)


@pytest.mark.parametrize("name", ["/tmp/config", "../config", "openspiel/kuhn_poker", "_matrix", "_aliases"])
def test_only_registered_entry_names_can_be_loaded(name):
    with pytest.raises(ValueError):
        load_game(name)


def test_absolute_yaml_cannot_be_loaded_as_a_registered_name(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text('_target_: builtins.dict\n')
    with pytest.raises(ValueError, match="configuration name"):
        load_game(str(path.with_suffix("")))


def test_evaluator_options_keep_the_default_evaluator():
    original = _GAMES.resolve("gridworld_3x3").configuration["evaluator"]
    configured = _GAMES.resolve("gridworld_3x3", evaluator={"tolerance": 1e-8}).configuration["evaluator"]
    assert configured["_target_"] == original["_target_"]
    assert configured["tolerance"] == 1e-8
    game = load_game("gridworld_3x3", evaluator={"tolerance": 1e-8, "method": "policy_iteration"})
    assert game.evaluator.tolerance == 1e-8
    assert game.evaluator.method == "policy_iteration"


@pytest.mark.parametrize("name,params", [("dark_hex_3x3", {"gameversion": "adh"}),
                                          ("liars_dice_2d5f", {"bidding_rule": "reset-face"})])
def test_named_game_rules_are_fixed(name, params):
    with pytest.raises(FixedParameterError):
        load_game(name, params=params)


def monitoring(game):
    return {"checkpoint_every": 1, "evaluate_every": None, "keep_checkpoints": 1,
            "evaluator": None, "evaluation_game": game.to_document()}


def test_monitoring_is_detached_hashable_and_preserved_by_replace():
    game = EntrySpec.create("game", "kuhn_poker")
    config = monitoring(game)
    spec = TrainingSpec.create(game=game, algorithm="cfr", seed=7, monitoring=config)
    digest, identity = spec.digest, hash(spec)
    config["checkpoint_every"] = 5
    spec.monitoring["evaluation_game"]["name"] = "rock_paper_scissors"
    assert spec.monitoring["checkpoint_every"] == 1
    assert (spec.digest, hash(spec)) == (digest, identity)
    assert replace(spec, steps=3).monitoring == spec.monitoring


def test_monitoring_cannot_replace_the_training_game():
    with pytest.raises(SpecError, match="evaluation game differs"):
        TrainingSpec.create(game="rock_paper_scissors", algorithm="cfr", seed=7,
                            monitoring=monitoring(EntrySpec.create("game", "kuhn_poker")))


@pytest.mark.parametrize("version", [True, 1.0])
def test_workload_schema_version_is_an_integer(version):
    document = TrainingSpec.create(game="kuhn_poker", algorithm="cfr", seed=7).to_document()
    document["schema_version"] = version
    with pytest.raises(SpecError):
        TrainingSpec.from_document(document)


@pytest.mark.parametrize("overrides", [{"_target_": "builtins.dict"},
                                       {"evaluator": {"_target_": "builtins.dict"}}])
def test_caller_overrides_cannot_supply_constructor_targets(overrides):
    with pytest.raises(ValueError, match="loader control"):
        load_game("kuhn_poker", **overrides)
