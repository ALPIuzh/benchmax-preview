from __future__ import annotations

import json
import shutil
import threading
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmax.execution.artifacts.results import WorkloadResult
from benchmax.execution.jobs import workload as workload_module
from benchmax.execution.specs import TrainingSpec
from benchmax.execution.targets import service as durable
from benchmax.execution.targets.local import LocalJobService
from benchmax.execution.targets.local import service as execution_local
from benchmax.execution.targets.local.attempt import run_local_attempt
from benchmax.execution.targets.service import JobError, JobFailedError
from benchmax.execution.targets.slurm import bridge
from benchmax.utils.hashing import _sha256_file
from benchmax.utils.json import write_document
from tests.execution.jobs._helpers import _execute, _result, evaluation


def test_invalid_persisted_spec_releases_its_output_reservation(local_service, tmp_path: Path) -> None:
    service = local_service
    output = tmp_path / "result.json"
    job = service.submit(TrainingSpec.create(game="rock_paper_scissors", seed=7), output=output)
    spec_path = job.run_directory / "spec.json"
    document = json.loads(spec_path.read_text())
    document["seed"] = 8
    spec_path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(JobFailedError, match="does not match"):
        _execute(service, job.id, executor=lambda *args: {})

    assert not any((tmp_path / "runs" / ".output-reservations").iterdir())


def test_launcher_failure_is_terminal_and_releases_the_output(tmp_path: Path) -> None:
    def fail_launch(*args: object) -> None:
        raise OSError("process table full")

    service = LocalJobService(tmp_path / "runs", launcher=fail_launch)
    output = tmp_path / "result.json"

    with pytest.raises(OSError, match="process table full"):
        service.submit(TrainingSpec.create(game="rock_paper_scissors", seed=7), output=output)

    states = list((tmp_path / "runs").glob("*/state.json"))
    assert len(states) == 1
    state = json.loads(states[0].read_text())
    assert state["state"] == "failed"
    assert "process table full" in state["error"]
    assert not any((tmp_path / "runs" / ".output-reservations").iterdir())


def test_two_pending_jobs_cannot_claim_the_same_output(local_service, tmp_path: Path) -> None:
    service = local_service
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"

    service.submit(spec, output=output)

    with pytest.raises(JobError, match="already reserved"):
        service.submit(spec, output=output)


def test_terminal_owner_reservation_is_reclaimed_after_a_crash(local_service, tmp_path: Path) -> None:
    service = local_service
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    abandoned = service.submit(spec, output=output)
    state_path = abandoned.run_directory / "state.json"
    state = json.loads(state_path.read_text())
    state.update({"state": "failed", "error": "simulated crash after state write"})
    state_path.write_text(json.dumps(state), encoding="utf-8")

    replacement = service.submit(spec, output=output)

    assert replacement.id != abandoned.id


def test_dead_owner_is_reconciled_before_reusing_its_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = LocalJobService(tmp_path / "runs", launcher=lambda *args: 4242)
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    abandoned = service.submit(spec, output=output)
    monkeypatch.setattr(execution_local, "_process_alive", lambda pid, identity=None: False)

    replacement = service.submit(spec, output=output)

    assert abandoned.state == "failed"
    assert replacement.id != abandoned.id


def test_crashed_submitter_is_reconciled_before_the_attempt_launches(
    local_service, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = local_service
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    abandoned = service.submit(spec, output=output)
    (abandoned.run_directory / "launcher.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "status": "launching",
                "pid": None,
                "owner_pid": 4242,
                "owner_process_identity": "birth:4242",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(execution_local, "_process_alive", lambda pid, identity=None: False)

    replacement = service.submit(spec, output=output)

    assert abandoned.state == "failed"
    assert replacement.id != abandoned.id


def test_unreadable_owner_state_never_authorizes_reservation_takeover(local_service, tmp_path: Path) -> None:
    service = local_service
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    owner = service.submit(spec, output=output)
    (owner.run_directory / "state.json").write_text("not JSON", encoding="utf-8")

    with pytest.raises(JobError, match="already reserved"):
        service.submit(spec, output=output)


def test_concurrent_submission_cannot_steal_an_initializing_claim(tmp_path: Path) -> None:
    launching = threading.Event()
    finish_launch = threading.Event()

    def launch(*args: object) -> None:
        launching.set()
        assert finish_launch.wait(timeout=2)

    service = LocalJobService(tmp_path / "runs", launcher=launch)
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    failures: list[BaseException] = []

    def submit_first() -> None:
        try:
            service.submit(spec, output=output)
        except (JobError, OSError, AssertionError) as error:
            failures.append(error)

    thread = threading.Thread(target=submit_first)
    thread.start()
    assert launching.wait(timeout=2)

    try:
        with pytest.raises(JobError, match="already reserved"):
            service.submit(spec, output=output)
    finally:
        finish_launch.set()
        thread.join(timeout=2)

    assert not thread.is_alive()
    assert not failures


def test_attempt_never_overwrites_an_output_created_while_it_ran(local_service, tmp_path: Path) -> None:
    service = local_service
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    job = service.submit(spec, output=output)
    output.write_text("owned by another process", encoding="utf-8")

    with pytest.raises(JobError, match="created while the job ran"):
        _execute(service, job.id, executor=lambda workload, destination: _result(workload))

    assert output.read_text(encoding="utf-8") == "owned by another process"
    assert job.state == "failed"
    assert not any((tmp_path / "runs" / ".output-reservations").iterdir())


def test_success_publishes_once_and_releases_its_reservation(local_service, tmp_path: Path) -> None:
    service = local_service
    output = tmp_path / "result.json"
    job = service.submit(TrainingSpec.create(game="rock_paper_scissors", seed=7), output=output)

    _execute(service, job.id, executor=lambda workload, destination: _result(workload))

    assert json.loads(output.read_text())["kind"] == "training-result"
    assert not any((tmp_path / "runs" / ".output-reservations").iterdir())


@pytest.fixture(params=["local", "slurm"])
def attempt(request, tmp_path, monkeypatch):
    local = request.param == "local"
    remote = None if local else request.getfixturevalue("scheduler")
    service = LocalJobService(tmp_path / "local", launcher=lambda *args: None) if local else remote.service
    spec = evaluation()
    output = tmp_path / "published.json"
    handle = service.submit(spec, output=str(output))
    run = handle.run_directory if local else Path(remote.target.runs) / handle.id
    execute = partial(run_local_attempt, handle.id, runs=run.parent) if local else partial(bridge.run_attempt, run)
    result = WorkloadResult.evaluation(spec.digest, {"score": 1.0})
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(workload_module, "execute_workload", lambda *args, **kwargs: result)
    return SimpleNamespace(run=run, output=output, execute=execute, result=result)


def test_cleanup_failure_preserves_published_success(attempt, monkeypatch, caplog):
    def fail(*args):
        raise OSError("reservation filesystem unavailable")

    monkeypatch.setattr(durable, "_release_output_reservation", fail)
    attempt.execute()
    state = json.loads((attempt.run / "state.json").read_text())
    assert state["state"] == "succeeded"
    assert state["result_sha256"] == _sha256_file(attempt.output) == _sha256_file(attempt.run / "result.json")
    assert "reservation filesystem unavailable" in caplog.text


def test_cleanup_failure_does_not_replace_workload_error(attempt, monkeypatch, caplog):
    def fail_workload(*args, **kwargs):
        raise ValueError("invalid training input")

    def fail_cleanup(*args):
        raise OSError("reservation filesystem unavailable")

    monkeypatch.setattr(workload_module, "execute_workload", fail_workload)
    monkeypatch.setattr(durable, "_release_output_reservation", fail_cleanup)
    with pytest.raises(ValueError, match="invalid training input"):
        attempt.execute()
    state = json.loads((attempt.run / "state.json").read_text())
    assert state["state"] == "failed" and state["error"] == "ValueError: invalid training input"
    assert not attempt.output.exists()
    assert "reservation filesystem unavailable" in caplog.text


@pytest.mark.parametrize("outcome", ["failed", "cancelled"])
def test_late_result_cannot_overwrite_a_terminal_decision(attempt, monkeypatch, outcome):
    def finish_before_returning(*args, **kwargs):
        with durable._state_lock(attempt.run):
            durable._write_state(attempt.run, outcome, error="externally observed outcome")
        return attempt.result

    monkeypatch.setattr(workload_module, "execute_workload", finish_before_returning)
    with pytest.raises(durable.JobFailedError, match="already finished"):
        attempt.execute()
    state = json.loads((attempt.run / "state.json").read_text())
    assert state["state"] == outcome and state["error"] == "externally observed outcome"
    assert not attempt.output.exists() and not (attempt.run / "result.json").exists()
    assert not any((attempt.run.parent / ".output-reservations").iterdir())


def test_deleted_owner_directory_does_not_reserve_output_forever(local_service, tmp_path):
    spec = TrainingSpec.create(game="rock_paper_scissors", seed=7)
    output = tmp_path / "result.json"
    first = local_service.submit(spec, output=output)
    shutil.rmtree(first.run_directory)
    second = local_service.submit(spec, output=output)
    assert second.id != first.id


def test_finished_attempt_preserves_start_time_and_process_identity(local_service):
    job = local_service.submit(evaluation())
    process = {"started_at": "2026-11-10T00:00:00+00:00", "pid": 123, "process_identity": "proc:42"}
    write_document({"schema_version": 1, "state": "running", **process}, job.run_directory / "state.json")
    record = json.loads((job.run_directory / "job.json").read_text())
    with durable._state_lock(job.run_directory):
        durable._finish_attempt(job.run_directory, record, "failed", error="test failure")
    state = json.loads((job.run_directory / "state.json").read_text())
    assert {key: state[key] for key in process} == process
