import json
import shutil

import pytest
from omegaconf import OmegaConf

from benchmax import config, load_algorithm, load_game
from benchmax.execution.audit.resources import AuditReport
from benchmax.execution.jobs.submission import training_spec
from benchmax.execution.specs import (
    EntrySpec,
    EvaluationSpec,
    SpecError,
    TrainingSpec,
    _ArtifactMetadata,
    load_workload,
    validate_workload_resolution,
)
from benchmax.seeding import SEED_SCHEME
from benchmax.utils.json import write_document


def _audit_report(
    workload: TrainingSpec | EvaluationSpec, *, target: str, memory_bytes: int | None = None
) -> AuditReport:
    return AuditReport(
        workload=workload, target=target, budget_seconds=45.0, duration_seconds=0.1,
        requirements={"host_memory": memory_bytes}, estimates={}, machine={"accelerators": []}, findings=()
    )


def test_training_specs_resolve_the_seed_before_their_identity_is_computed() -> None:
    first = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    same = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    other = TrainingSpec.create(game="rock_paper_scissors", seed=8)

    assert first.seed == 7
    assert first.digest == same.digest
    assert first.digest != other.digest


def test_evaluator_is_not_part_of_a_training_workload() -> None:
    configured = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    unevaluated = TrainingSpec.create(game="rock_paper_scissors", game_overrides={"evaluator": None}, seed=7)

    assert configured.game.to_document() == unevaluated.game.to_document()
    assert configured.game.overrides["evaluator"] is None
    assert configured.game.resolved is not None
    assert configured.game.resolved["evaluator"] is None
    assert configured.digest == unevaluated.digest


def test_evaluator_drift_does_not_block_a_training_workload() -> None:
    document = TrainingSpec.create(game="rock_paper_scissors", seed=7).to_document()
    document["game"]["resolved"]["evaluator"] = {"_target_": "removed.Backend"}
    workload = TrainingSpec.from_document(document)

    validate_workload_resolution(workload)


def test_unresolved_training_specs_still_have_an_auditable_identity() -> None:
    configured = TrainingSpec(game=EntrySpec("optional.game", {"evaluator": "old_backend"}), seed=7)
    unevaluated = TrainingSpec(game=EntrySpec("optional.game", {"evaluator": None}), seed=7)

    assert configured.digest == unevaluated.digest


@pytest.mark.parametrize("overrides", [{}, {"backend": "auto"}])
def test_automatic_backend_is_preserved_until_execution(overrides):
    spec = TrainingSpec.create(game="rock_paper_scissors", algorithm="ippo", algorithm_overrides=overrides, seed=7)
    assert spec.algorithm.overrides == overrides
    assert spec.algorithm.resolved["backend"] == "auto"
    validate_workload_resolution(spec)


def test_recorded_backend_can_resolve_auto_but_cannot_change_an_explicit_request():
    resolved = EntrySpec.create("algorithm", "ippo", {"backend": "jax"}).resolved
    EntrySpec("ippo", {"backend": "auto"}, resolved).validate_resolution("algorithm")
    with pytest.raises(SpecError, match="differs from the workload"):
        EntrySpec("ippo", {"backend": "torch"}, resolved).validate_resolution("algorithm")


def test_generated_training_seeds_are_structural_values() -> None:
    spec = TrainingSpec.create(game="rock_paper_scissors")

    assert 0 <= spec.seed < 2**31
    assert spec.to_document()["seed"] == spec.seed
    assert spec.to_document()["seed_scheme"] == SEED_SCHEME


def test_training_seed_scheme_survives_a_document_round_trip() -> None:
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)

    assert TrainingSpec.from_document(spec.to_document()) == spec


def test_training_documents_require_an_explicit_seed_scheme() -> None:
    document = TrainingSpec.create(game="rock_paper_scissors", seed=7).to_document()
    del document["seed_scheme"]

    with pytest.raises(SpecError, match="missing training fields: seed_scheme"):
        TrainingSpec.from_document(document)


def test_unknown_seed_schemes_are_rejected() -> None:
    document = TrainingSpec.create(game="rock_paper_scissors", seed=7).to_document()
    document["seed_scheme"] = "future-v99"

    with pytest.raises(SpecError, match="unsupported seed scheme"):
        TrainingSpec.from_document(document)


def test_audit_evidence_does_not_change_the_workload_identity(tmp_path) -> None:
    workload = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    first = _audit_report(workload, target="laptop", memory_bytes=1)
    second = _audit_report(workload, target="cluster", memory_bytes=2)
    path = tmp_path / "audited.json"

    write_document(first, path)

    assert first.workload.digest == second.workload.digest == workload.digest
    assert load_workload(path, expected_kind="training") == workload


def test_input_kind_is_checked_after_an_audit_envelope_is_unwrapped(tmp_path) -> None:
    workload = EvaluationSpec(game=EntrySpec("rock_paper_scissors"), policy=_ArtifactMetadata("policy.json", "0" * 64))
    path = tmp_path / "evaluation.json"
    write_document(_audit_report(workload, target="local"), path)

    with pytest.raises(SpecError, match="contains an evaluation workload"):
        load_workload(path, expected_kind="training")


def test_specs_reject_unknown_fields_instead_of_silently_ignoring_them(tmp_path) -> None:
    path = tmp_path / "training.json"
    document = TrainingSpec.create(game="rock_paper_scissors", seed=7).to_document()
    document["mystery"] = True
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(SpecError, match="unknown training fields: mystery"):
        load_workload(path)


def test_training_budget_has_only_one_canonical_location() -> None:
    with pytest.raises(SpecError, match="training workload field"):
        TrainingSpec.create(game="rock_paper_scissors", seed=7, algorithm_overrides={"total_frames": 8})


@pytest.mark.parametrize(
    "overrides",
    [
        {"_target_": "malicious.Code"},
        {"params": {"nested": {"_target_": "malicious.Code"}}},
        {"evaluator": {"_use_": "malicious"}},
    ],
)
def test_workload_overrides_cannot_supply_hydra_loader_controls(overrides) -> None:
    with pytest.raises(SpecError, match="reserved configuration key"):
        EntrySpec("rock_paper_scissors", overrides)


@pytest.mark.parametrize("group", ["game", "algorithm"])
def test_execution_detects_configuration_drift_in_an_input_document(tmp_path, group) -> None:
    document = TrainingSpec.create(game="rock_paper_scissors", seed=7).to_document()
    document[group]["resolved"]["changed"] = True
    path = tmp_path / "drifted.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    workload = load_workload(path)

    with pytest.raises(SpecError, match=f"resolved {group} .* differs from the workload"):
        validate_workload_resolution(workload)


def test_execution_detects_configuration_file_changes_in_the_same_process(tmp_path, monkeypatch) -> None:
    directory = config._group_directory
    shutil.copytree(directory("game"), tmp_path / "game")
    monkeypatch.setattr(config, "_group_directory",
                        lambda group: tmp_path / "game" if group == "game" else directory(group))
    workload = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    path = tmp_path / "game" / "rock_paper_scissors.yaml"
    path.write_text(path.read_text().replace("max_episode_steps: 1", "max_episode_steps: 2"))

    with pytest.raises(SpecError, match="resolved game .* differs from the workload"):
        validate_workload_resolution(workload)


def test_nested_spec_values_and_returned_documents_are_detached() -> None:
    overrides = {"params": {"model": {"num_cells": [8]}}}
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7, algorithm_overrides=overrides)
    digest = spec.digest

    overrides["params"]["model"]["num_cells"][0] = 1024
    document = spec.to_document()
    document["algorithm"]["overrides"]["params"]["model"]["num_cells"][0] = 2048

    assert spec.algorithm.overrides["params"]["model"]["num_cells"] == [8]
    assert spec.digest == digest


def test_effective_entry_views_preserve_provenance_and_resolution() -> None:
    settings = {"params": {"size": 3}, "evaluator": "matrix"}
    implicit = EntrySpec("demo", resolved=settings)
    explicit = EntrySpec("demo", {"params": {"size": 3}}, settings)
    assert implicit != explicit
    assert implicit.to_document() != explicit.to_document()
    assert implicit.to_document(effective=True) == explicit.to_document(effective=True)

    view = explicit.to_document(effective=True, exclude_settings=("evaluator",))
    assert view == {"name": "demo", "resolved": {"params": {"size": 3}}}
    unresolved = EntrySpec("demo", {"params": {"size": 3}})
    assert unresolved.to_document(effective=True) != view
    view["resolved"]["params"]["size"] = 9
    assert explicit.resolved == settings


def test_evaluation_creation_pins_the_policy_document(tmp_path) -> None:
    policy = tmp_path / "training-result.json"
    policy.write_text('{"kind":"training-result"}', encoding="utf-8")

    spec = EvaluationSpec.create(game="rock_paper_scissors", policy=str(policy))
    digest = spec.digest
    policy.write_text('{"kind":"changed"}', encoding="utf-8")

    assert spec.policy.digest is not None
    assert spec.digest == digest


def test_policy_location_does_not_change_evaluation_identity() -> None:
    first = EvaluationSpec(
        game=EntrySpec("rock_paper_scissors"), policy=_ArtifactMetadata("/submitter/policy.json", "0" * 64)
    )
    staged = EvaluationSpec(
        game=EntrySpec("rock_paper_scissors"), policy=_ArtifactMetadata("/target/cache/policy.json", "0" * 64)
    )

    assert first.digest == staged.digest


def test_loaded_recipes_reconstruct_the_submitted_workload():
    from benchmax.execution.jobs.submission import game_entry

    overrides = {"params": {"players": 2}}
    game = load_game("openspiel.kuhn_poker", **overrides)
    algorithm = load_algorithm("cfr", iterations=17)
    submitted = training_spec(game, algorithm, seed=9)
    restored = TrainingSpec.from_document(submitted.to_document())
    restored.game.validate_resolution("game")
    restored.algorithm.validate_resolution("algorithm")
    rebuilt_game = load_game(restored.game.name, **restored.game.overrides)
    rebuilt_algorithm = load_algorithm(restored.algorithm.name, **restored.algorithm.overrides,
                                       device=restored.device, total_frames=restored.total_frames)
    assert training_spec(rebuilt_game, rebuilt_algorithm, seed=restored.seed) == submitted
    assert game_entry(game).overrides == overrides
    assert restored.game.overrides == {**overrides, "evaluator": None}
    assert restored.algorithm.overrides == {"iterations": 17}
    assert rebuilt_algorithm == algorithm


@pytest.mark.parametrize("loaded", [False, True])
def test_saved_algorithm_pins_provider_before_alias_changes(monkeypatch, loaded):
    aliases = config._aliases

    def former_aliases(group):
        values = aliases(group)
        if group == "algorithm":
            values["former_ippo"] = OmegaConf.create({"_extends_": "benchmarl.ippo"})
        return values

    monkeypatch.setattr(config, "_aliases", former_aliases)
    overrides = {"backend_params": {"torch": {"cuda_graphs": False, "torch_threads": 1}}}
    if loaded:
        pytest.importorskip("benchmarl")
        game = load_game("rock_paper_scissors")
        algorithm = load_algorithm("former_ippo", game=game, total_frames=8, **overrides)
        spec = training_spec(game, algorithm, seed=7)
    else:
        spec = TrainingSpec.create(game="rock_paper_scissors", algorithm="former_ippo",
                                   algorithm_overrides=overrides, total_frames=8, seed=7)

    document = spec.to_document()
    assert document["algorithm"]["name"] == "benchmarl.ippo"
    assert document["algorithm"]["overrides"] == overrides
    monkeypatch.setattr(config, "_aliases", aliases)
    restored = TrainingSpec.from_document(document)
    restored.algorithm.validate_resolution("algorithm")
    assert restored.to_document() == document


def test_provider_pinning_preserves_preset_settings(monkeypatch):
    aliases = config._aliases

    def tuned_aliases(group):
        values = aliases(group)
        if group == "algorithm":
            values["tuned_ippo"] = OmegaConf.create(
                {"_extends_": "benchmarl.ippo", "params": {"experiment": {"lr": 0.123}}})
        return values

    monkeypatch.setattr(config, "_aliases", tuned_aliases)
    entry = EntrySpec.create("algorithm", "tuned_ippo")
    assert entry.name == "tuned_ippo"
    assert entry.resolved["params"]["experiment"]["lr"] == 0.123
    entry.validate_resolution("algorithm")
