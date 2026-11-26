"""Host inventory and OS-observed process affinity have different scopes."""

import json

import pytest

from benchmax.execution.audit import resources
from benchmax.execution.specs import TrainingSpec


def test_four_cpu_affinity_does_not_replace_host_inventory(monkeypatch):
    monkeypatch.setattr(resources.os, "cpu_count", lambda: 128)
    monkeypatch.setattr(resources, "_memory_bytes", lambda: 512 * 1024**3)
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda pid: {7, 3, 5, 1}, raising=False)
    machine = resources._machine()

    assert machine["logical_cpus"] == 128
    assert machine["physical_memory_bytes"] == 512 * 1024**3
    assert machine["process_affinity"] == {
        "source": "os.sched_getaffinity(0)", "cpu_ids": [1, 3, 5, 7], "logical_cpus": 4,
    }
    assert json.loads(json.dumps(machine)) == machine


def test_missing_affinity_api_reports_unknown(monkeypatch):
    monkeypatch.delattr(resources.os, "sched_getaffinity", raising=False)
    machine = resources._machine()
    assert machine["process_affinity"]["cpu_ids"] is None
    assert machine["process_affinity"]["logical_cpus"] is None


@pytest.mark.parametrize("error", [OSError("unavailable"), NotImplementedError()])
def test_affinity_failure_does_not_break_audit(monkeypatch, error):
    def unavailable(pid):
        raise error

    monkeypatch.setattr(resources.os, "sched_getaffinity", unavailable, raising=False)
    assert resources._machine()["process_affinity"]["cpu_ids"] is None


def test_audit_document_keeps_affinity_evidence_outside_workload_identity(monkeypatch):
    monkeypatch.setattr(resources, "_probe_configurations", lambda spec: ((), ()))
    monkeypatch.setattr(resources, "execution_evidence", lambda spec: ())
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda pid: {0, 1}, raising=False)
    workload = TrainingSpec.create(game="rock_paper_scissors", algorithm="cfr", seed=7)
    before = resources.audit_workload(workload).to_document()
    monkeypatch.setattr(resources.os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False)
    after = resources.audit_workload(workload).to_document()
    assert before["workload"] == after["workload"]
    assert before["evidence"]["workload_digest"] == after["evidence"]["workload_digest"]
    assert after["evidence"]["machine"]["process_affinity"]["logical_cpus"] == 4
