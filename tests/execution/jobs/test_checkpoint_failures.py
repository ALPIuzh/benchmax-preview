"""Checkpoint failures preserve published policies and allow retries."""

import json

import pytest

from benchmax import Reference, load_game
from benchmax.execution import Job, LocalTarget
from benchmax.execution.artifacts.policies import _PolicySource
from benchmax.execution.jobs import checkpoints
from benchmax.execution.jobs.submission import game_entry
from benchmax.execution.specs import TrainingSpec
from benchmax.training import train
from benchmax.utils.json import write_document


@pytest.fixture
def checkpoint(tmp_path):
    game = load_game("kuhn_poker")
    policy = train(game, "cfr", seed=7, iterations=2)
    source = _PolicySource(game_entry(game))

    def publish(step=1):
        with checkpoints.publish_training_record(tmp_path, policy, source, {}, {"step": step}, 1) as reference:
            return reference

    return game, policy, publish


def test_listing_checkpoints_does_not_create_storage(tmp_path):
    directory = tmp_path / "missing"
    assert checkpoints.checkpoint_request(directory, "list") == {"records": []}
    assert not directory.exists()
    assert checkpoints.checkpoint_request(tmp_path, "list") == {"records": []}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("consumer", ["reference", "evaluation_job"])
def test_loaded_checkpoint_can_be_prepared_for_use_after_eviction(tmp_path, checkpoint, consumer):
    from benchmax.execution.jobs.workload import execute_workload

    game, policy, publish = checkpoint
    reference = publish()
    loaded = reference.result()
    output = tmp_path / "evaluation.json"
    if consumer == "reference":
        durable = Reference.from_policy(loaded, directory=tmp_path / "durable")
    else:
        prepared = game.evaluate(loaded, submit=True, output=output)._prepare()

    publish(step=2)
    with pytest.raises(checkpoints.CheckpointExpiredError):
        reference.result()
    expected = game.evaluate(policy)
    if consumer == "reference":
        assert game.evaluate(durable) == expected
    else:
        assert execute_workload(prepared, output).kind == "evaluation-result"


@pytest.mark.parametrize("legacy", [False, True])
def test_checkpoint_records_survive_output_reuse(local_service, tmp_path, legacy):
    spec = TrainingSpec.create(game="kuhn_poker", algorithm="cfr", seed=7)
    output = tmp_path / "policy.json"
    target = LocalTarget(runs=str(local_service._runs))
    first = local_service.submit(spec, output=output)
    directory = checkpoints.checkpoint_directory(output)
    if legacy:
        record_path = first.run_directory / "job.json"
        record = json.loads(record_path.read_text(encoding="utf-8"))
        record.pop("checkpoint_layout", None)
        write_document(record, record_path)
    else:
        directory /= first.id
    metrics = {"values": {(0, 1): (.5, 2)}}
    metadata = {"step": 1}
    with checkpoints.publish_training_record(directory, None, None, metrics, metadata, 0):
        pass

    first.cancel()
    second = local_service.submit(spec, output=output)
    assert Job.open(second.id, target=target).training_records() == []
    assert Job.open(first.id, target=target).training_records()[0]["evaluation_results"] == metrics
    assert metadata == {"step": 1}


@pytest.mark.parametrize("failure", ["event", "retention"])
def test_failed_checkpoint_publication_preserves_state_and_allows_retry(tmp_path, monkeypatch, checkpoint, failure):
    game, policy, publish_checkpoint = checkpoint
    first = publish_checkpoint()
    retention = tmp_path / "retention.json"
    before = retention.read_bytes()
    existing = set(tmp_path.iterdir())
    write = checkpoints.write_document

    def fail_write(document, path, **kwargs):
        if ((failure == "event" and path.parent.name == "events")
                or (failure == "retention" and path.name == "retention.json")):
            raise OSError("disk full")
        return write(document, path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "write_document", fail_write)
        with pytest.raises(OSError, match="disk full"):
            publish_checkpoint(step=2)

    assert retention.read_bytes() == before
    assert set(tmp_path.iterdir()) == existing
    assert game.evaluate(first) == game.evaluate(policy)

    publish_checkpoint(step=2)
    records = checkpoints.checkpoint_request(tmp_path, "list")["records"]
    assert [record["id"] for record in records] == [1, 2]
    assert [record["available"] for record in records] == [False, True]


def test_error_after_retention_publication_keeps_referenced_policy(tmp_path, monkeypatch, checkpoint):
    game, policy, publish_checkpoint = checkpoint
    write = checkpoints.write_document

    def fail_after_write(document, path, **kwargs):
        result = write(document, path, **kwargs)
        if path.name == "retention.json":
            raise OSError("directory flush failed")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(checkpoints, "write_document", fail_after_write)
        with pytest.raises(OSError, match="directory flush failed"):
            publish_checkpoint()

    reference = checkpoints.checkpoint_reference(1, directory=tmp_path)
    assert game.evaluate(reference) == game.evaluate(policy)


@pytest.mark.parametrize("retained", [True, False])
def test_expired_lease_can_only_be_renewed_while_checkpoint_is_retained(tmp_path, monkeypatch, checkpoint, retained):
    _, _, publish_checkpoint = checkpoint
    publish_checkpoint()
    claim = checkpoints.checkpoint_request(tmp_path, "claim", checkpoint=1)
    if not retained:
        checkpoints.checkpoint_request(tmp_path, "release", checkpoint=1)

    now = checkpoints.time.time()
    monkeypatch.setattr(checkpoints.time, "time", lambda: now + checkpoints.LEASE_SECONDS + 1)
    with checkpoints.publish_training_record(tmp_path, None, None, {}, {"step": 2}, 1):
        pass

    if retained:
        checkpoints.checkpoint_request(tmp_path, "renew", checkpoint=1, token=claim["token"])
        checkpoints.checkpoint_request(tmp_path, "download", checkpoint=1, token=claim["token"], limit=1024**2)
    else:
        with pytest.raises(checkpoints.CheckpointExpiredError):
            checkpoints.checkpoint_request(tmp_path, "renew", checkpoint=1, token=claim["token"])
