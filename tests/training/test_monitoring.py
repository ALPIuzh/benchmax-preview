import asyncio
import math
import random
from contextlib import nullcontext

import numpy as np
import pytest

from benchmax import Reference, load_game
from benchmax.execution import LocalTarget
from benchmax.execution.jobs.checkpoints import CheckpointExpiredError, checkpoint_reference, checkpoint_request
from benchmax.execution.targets.local import LocalJobService
from benchmax.execution.targets.local.attempt import run_local_attempt
from benchmax.storage import LocalStore
from benchmax.training import train
from benchmax.training.monitoring import _isolated_randomness


@pytest.mark.parametrize("location", ["load_game", "train"])
def test_local_monitoring_accepts_evaluator_instances(tmp_path, location):
    class CustomEvaluator:
        def evaluate(self, received_game, policy):
            assert received_game is game
            return {"custom_metric": 3}

    evaluator = CustomEvaluator()
    game = load_game("kuhn_poker", evaluator=evaluator if location == "load_game" else None)
    options = {"evaluator": evaluator} if location == "train" else {}
    results = []
    train(game, "cfr", iterations=1, seed=7, evaluate_every=[0, 1], checkpoint_directory=tmp_path,
          training_callback=lambda _, metrics, info: results.append((info["step"], metrics)), **options)

    assert results == [(0, {"custom_metric": 3}), (1, {"custom_metric": 3})]
    assert game.evaluator is (evaluator if location == "load_game" else None)


@pytest.mark.parametrize("keep,remaining", [(None, 0), (0, 0), (1, 1), (2, 2), (5, 3), (math.inf, 3)])
def test_sync_schedules_and_retention(tmp_path, keep, remaining):
    game = load_game("kuhn_poker")
    records = []

    def callback(reference, evals, metadata):
        reference.result()
        records.append((reference, evals, metadata))

    train(game, "cfr", iterations=6, seed=7, checkpoint_every=2, evaluate_every=4,
          checkpoint_directory=tmp_path, keep_checkpoints=keep, training_callback=callback)
    assert [item[2]["step"] for item in records] == [2, 4, 6]
    assert [bool(item[1]) for item in records] == [False, True, False]
    assert sum(r["available"] for r in checkpoint_request(tmp_path, "list")["records"]) == remaining
    for reference, _, _ in records[:len(records) - remaining]:
        with pytest.raises(CheckpointExpiredError):
            game.evaluate(reference)


def retained_reference(tmp_path):
    records = []
    game = load_game("kuhn_poker")
    train(game, "cfr", iterations=2, seed=7, checkpoint_every=2, keep_checkpoints=math.inf,
          checkpoint_directory=tmp_path, training_callback=lambda ref, *_: records.append(ref))
    return game, records[0]


@pytest.mark.parametrize("fail", [False, True])
def test_evaluation_holds_pin_until_return_or_failure(tmp_path, fail):
    game, reference = retained_reference(tmp_path)
    evaluator = game.evaluator

    class ReleasingEvaluator:
        def evaluate(self, received_game, profile):
            reference.release()
            assert checkpoint_request(tmp_path, "list")["records"][0]["available"]
            if fail:
                raise RuntimeError("evaluation failed")
            return evaluator.evaluate(received_game, profile)

    if fail:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            game.evaluate(reference, evaluator=ReleasingEvaluator())
    else:
        assert "exploitability" in game.evaluate(reference, evaluator=ReleasingEvaluator())
    with pytest.raises(CheckpointExpiredError):
        game.evaluate(reference)
    reference.release()


@pytest.mark.parametrize("schedule", ["checkpoint_every", "evaluate_every"])
def test_callback_failure_releases_temporary_policy(tmp_path, schedule):
    seen = []

    def fail(reference, *_):
        reference.result()
        seen.append(reference)
        raise RuntimeError("logger failed")

    with pytest.raises(RuntimeError, match="logger failed"):
        train(load_game("kuhn_poker"), "cfr", iterations=2, keep_checkpoints=0,
              checkpoint_directory=tmp_path, training_callback=fail, **{schedule: 2})
    with pytest.raises(FileNotFoundError):
        seen[0].result()
    assert not checkpoint_request(tmp_path, "list")["records"][0]["available"]


def test_evaluation_job_owns_input_before_submission(tmp_path):
    game, reference = retained_reference(tmp_path / "checkpoints")
    job = game.evaluate(reference, submit=True, output=tmp_path / "evaluation.json")
    reference.release()
    with pytest.raises(CheckpointExpiredError):
        reference.result()
    from benchmax.execution.jobs.workload import execute_workload

    result = execute_workload(job._prepare(), tmp_path / "evaluation.json")
    assert result.kind == "evaluation-result"


def test_explicit_checkpoint_schedule_includes_initial_state(tmp_path):
    steps = []
    train(load_game("kuhn_poker"), "cfr", iterations=5, checkpoint_every=[0, 1, 3],
          checkpoint_directory=tmp_path, training_callback=lambda ref, results, metadata: steps.append(metadata["step"]))
    assert steps == [0, 1, 3]


def test_callbacks_preserve_python_and_numpy_rng_state(tmp_path):
    random.seed(43)
    np.random.seed(43)
    expected = random.random(), np.random.random()
    random.seed(43)
    np.random.seed(43)

    def callback(reference, results, metadata):
        random.random()
        np.random.random()

    train(load_game("kuhn_poker"), "cfr", iterations=2, evaluate_every=1,
          checkpoint_directory=tmp_path, training_callback=callback)
    assert (random.random(), np.random.random()) == expected


@pytest.fixture
def local(tmp_path, monkeypatch):
    target = LocalTarget(runs=str(tmp_path / "runs"))
    service = LocalJobService(target.runs, launcher=lambda *args: None)
    monkeypatch.setattr(LocalTarget, "service", lambda self: service)
    return target


@pytest.mark.parametrize("asynchronous", [False, True])
def test_submitted_callbacks_and_acknowledgment(tmp_path, local, asynchronous):
    seen = []

    def callback(reference, results, metadata):
        reference.result()
        seen.append((results, metadata["step"]))
        reference.release()

    game = load_game("kuhn_poker")
    job = train(game, "cfr", iterations=6, seed=7, checkpoint_every=2, evaluate_every=4,
                keep_checkpoints=math.inf, training_callback=callback, submit=True).run(local)
    run_local_attempt(job.id, runs=local.runs)
    if asynchronous:
        asyncio.run(job.result_async(timeout=10))
    else:
        job.result(timeout=10)
    assert [step for _, step in seen] == [2, 4, 6]
    assert [bool(results) for results, _ in seen] == [False, True, False]
    assert all(not record["available"] for record in job.training_records())
    assert job.watch_training(callback, after=3, follow=False) == 3


@pytest.mark.parametrize("evaluate", [False, True])
def test_submitted_monitoring_ignores_unused_custom_default_evaluator(local, evaluate):
    game = load_game("kuhn_poker")

    class UnusedEvaluator:
        def evaluate(self, game, policy):
            raise AssertionError("the overridden default evaluator must not run")

    game.evaluator = UnusedEvaluator()
    options = {"evaluate_every": 1, "evaluator": "nash_conv"} if evaluate else {}
    job = train(game, "cfr", iterations=1, seed=7, checkpoint_every=1,
                submit=True, **options).run(local)
    run_local_attempt(job.id, runs=local.runs)
    job.result(timeout=10)
    records = job.training_records()
    assert len(records) == 1
    assert bool(records[0]["evaluation_results"]) == evaluate
    assert records[0]["available"]


@pytest.mark.parametrize("location", ["assignment", "load_game", "train"])
def test_submitted_monitoring_rejects_local_evaluator(location):
    from benchmax.execution.targets.service import JobError

    game = load_game("kuhn_poker")
    evaluator = type(game.evaluator)()
    if location == "assignment":
        game.evaluator = evaluator
    elif location == "load_game":
        game = load_game("kuhn_poker", evaluator=evaluator)
    options = {"evaluator": evaluator} if location == "train" else {}
    error = ValueError if location == "train" else JobError
    with pytest.raises(error, match="registered (evaluator )?name"):
        train(game, "cfr", iterations=1, seed=7, evaluate_every=1, submit=True, **options)


def test_pin_protects_eviction(tmp_path):
    game, reference = retained_reference(tmp_path)
    with reference.pin():
        train(game, "cfr", iterations=2, checkpoint_every=2, keep_checkpoints=1, checkpoint_directory=tmp_path)
        reference.result()
    with pytest.raises(CheckpointExpiredError):
        reference.result()


def test_unpublished_reference_rejected(tmp_path):
    reference = checkpoint_reference(1, directory=tmp_path)
    with pytest.raises(CheckpointExpiredError):
        load_game("kuhn_poker").evaluate(reference)


def test_evaluation_and_checkpoint_schedules_are_independent(tmp_path):
    seen = []
    train(load_game("kuhn_poker"), "cfr", iterations=6, seed=7,
          evaluate_every=1, checkpoint_every=3, keep_checkpoints=1, checkpoint_directory=tmp_path,
          training_callback=lambda ref, evals, metadata: seen.append((ref, evals, metadata)))
    assert [row[2]["step"] for row in seen] == list(range(1, 7))
    assert [row[2]["step"] for row in seen if row[0].kind == "checkpoint"] == [3, 6]
    assert all("exploitability" in row[1] for row in seen)
    assert len(list(tmp_path.glob("*/manifest.json"))) == 1
    for reference, _, _ in seen:
        if reference.kind == "memory":
            with pytest.raises(FileNotFoundError, match="expired"):
                reference.result()


@pytest.mark.parametrize("keep", [0, 1])
def test_delayed_consumer_receives_metrics_after_snapshot_eviction(local, keep):
    game = load_game("kuhn_poker")
    job = train(game, "cfr", iterations=6, seed=7, evaluate_every=1, checkpoint_every=3,
                keep_checkpoints=keep, submit=True).run(local)
    run_local_attempt(job.id, runs=local.runs)
    seen = []
    cursor = job.watch_training(lambda ref, evals, metadata: seen.append((ref, evals, metadata)), follow=False)
    assert cursor == 6
    assert [row[2]["step"] for row in seen] == list(range(1, 7))
    assert all("exploitability" in row[1] for row in seen)
    assert sum(row[0] is not None for row in seen) == keep


@pytest.mark.parametrize("expired_before_pin", [False, True])
def test_watcher_distinguishes_eviction_from_callback_failure(local, monkeypatch, expired_before_pin):
    from benchmax.execution.jobs.checkpoints import _CheckpointStorage

    job = train(load_game("kuhn_poker"), "cfr", iterations=1, checkpoint_every=1,
                keep_checkpoints=1, submit=True).run(local)
    run_local_attempt(job.id, runs=local.runs)
    request = _CheckpointStorage.request

    def evict_before_claim(storage, operation, **fields):
        if expired_before_pin and operation == "claim":
            request(storage, "release")
        return request(storage, operation, **fields)

    monkeypatch.setattr(_CheckpointStorage, "request", evict_before_claim)
    seen = []

    def consume(reference, results, metadata):
        seen.append(metadata["step"])
        if expired_before_pin:
            assert reference is None
        else:
            reference.release()
            reference.result()  # Release must wait for the callback's pin.
            raise CheckpointExpiredError("consumer failed")

    if expired_before_pin:
        assert job.watch_training(consume, follow=False) == 1
    else:
        with pytest.raises(CheckpointExpiredError, match="consumer failed"):
            job.watch_training(consume, follow=False)
    assert seen == [1]
    assert not job.training_records()[0]["available"]


def test_reading_training_records_does_not_rewrite_retention(tmp_path):
    retained_reference(tmp_path)
    path = tmp_path / "retention.json"
    before = path.stat().st_mtime_ns
    assert checkpoint_request(tmp_path, "list")["records"]
    assert checkpoint_request(tmp_path, "list", after=1)["records"] == []
    assert path.stat().st_mtime_ns == before


def test_nested_reference_operations_reuse_the_pin_and_producer_job(tmp_path, local, monkeypatch):
    from benchmax.execution.jobs.checkpoints import _CheckpointStorage

    game = load_game("kuhn_poker")
    job = train(game, "cfr", iterations=1, seed=7, checkpoint_every=1, submit=True).run(local)
    run_local_attempt(job.id, runs=local.runs)
    reference = checkpoint_reference(1, job=job)
    restored = Reference.from_document(reference.to_document())
    assert restored == reference
    request = _CheckpointStorage.request
    claims, opened = [], []
    original = Reference._open

    def open_job(self):
        opened.append(self.job_id)
        return original(self)

    def observe(self, operation, **fields):
        if operation == "claim":
            claims.append(self.identifier)
        return request(self, operation, **fields)

    monkeypatch.setattr(_CheckpointStorage, "request", observe)
    monkeypatch.setattr(Reference, "_open", open_job)
    with restored.pin():
        restored.release()
        restored.result()
        saved = restored.save(tmp_path / "independent-copy")
        assert game.evaluate(restored) == game.evaluate(saved)
    assert claims == [1]
    assert opened == [job.id]
    with pytest.raises(CheckpointExpiredError):
        restored.result()

    with saved.pin():
        saved.release()
        assert "exploitability" in game.evaluate(saved)


def test_memory_reference_matches_evaluation_and_can_be_saved_or_submitted(tmp_path):
    from benchmax.execution.jobs.workload import execute_workload

    game = load_game("kuhn_poker")
    seen = []

    def callback(reference, evals, metadata):
        assert reference.kind == "memory"
        assert game.evaluate(reference) == evals
        assert reference.result() is reference.result()
        saved = reference.save(tmp_path / "saved")
        queued = game.evaluate(reference, submit=True, output=tmp_path / "eval.json")
        with pytest.raises(ValueError, match="save the policy first"):
            Reference.from_document(reference.to_document())
        reference.release()
        assert game.evaluate(reference) == evals  # The callback still holds its pin.
        seen.append((reference, saved, queued, evals))

    train(game, "cfr", iterations=2, evaluate_every=2, checkpoint_directory=tmp_path / "monitoring",
          training_callback=callback)
    reference, saved, queued, evals = seen[0]
    with pytest.raises(FileNotFoundError, match="expired"):
        game.evaluate(reference)
    assert game.evaluate(saved) == evals
    result = execute_workload(queued._prepare(), tmp_path / "eval.json")
    assert result.metrics == evals
    assert not list((tmp_path / "monitoring").rglob("manifest.json"))


def test_concurrent_pin_keeps_memory_snapshot_after_callback(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    acquired, finished = Event(), Event()
    references, futures = [], []

    def consume(reference):
        with reference.pin():
            acquired.set()
            assert finished.wait(5)
            return reference.result()

    with ThreadPoolExecutor(max_workers=1) as pool:
        def callback(reference, *_):
            references.append(reference)
            futures.append(pool.submit(consume, reference))
            assert acquired.wait(5)

        try:
            train(load_game("kuhn_poker"), "cfr", iterations=2, evaluate_every=2,
                  checkpoint_directory=tmp_path, training_callback=callback)
            expected = references[0].result()
        finally:
            finished.set()
        assert futures[0].result() is expected
    with pytest.raises(FileNotFoundError, match="expired"):
        references[0].result()


def test_memory_callback_does_not_require_a_policy_codec(tmp_path):
    from benchmax import PolicyProfile
    from benchmax.training import Algorithm

    seen = []

    class Uniform(Algorithm):
        steps = 1

        def __call__(self):
            pass

        def policy_snapshot(self):
            def uniform(player, observations, actions, mask):
                return mask / mask.sum(axis=1, keepdims=True)

            return PolicyProfile(uniform)

    def callback(reference, evals, metadata):
        seen.append(reference.result())
        assert evals["exploitability"] == pytest.approx(0.0)

    final = train(load_game("rock_paper_scissors"), Uniform, seed=7, evaluate_every=1,
                  checkpoint_directory=tmp_path, training_callback=callback)
    assert len(seen) == 1
    game = load_game("rock_paper_scissors")
    assert game.evaluate(seen[0]) == game.evaluate(final)
    assert not list(tmp_path.rglob("manifest.json"))


@pytest.mark.parametrize("submitted", [False, True])
def test_default_retention_and_no_implicit_final_actions(tmp_path, local, submitted):
    game = load_game("kuhn_poker")
    seen = []
    options = {"submit": True} if submitted else {"checkpoint_directory": tmp_path / "checkpoints"}
    result = train(game, "cfr", iterations=5, seed=7, checkpoint_every=2, evaluate_every=3,
                   training_callback=lambda ref, evals, metadata: seen.append((ref, evals, metadata)), **options)
    if submitted:
        result.run(local)
        run_local_attempt(result.id, runs=local.runs)
        policy = result.result(timeout=10)
        records = result.training_records()
    else:
        policy = result
        records = checkpoint_request(tmp_path / "checkpoints", "list")["records"]
    assert [row[2]["step"] for row in seen] == [2, 3, 4]
    assert [bool(row[1]) for row in seen] == [False, True, False]
    assert [row["metadata"]["step"] for row in records if row["available"]] == [4]
    saved = policy.save(tmp_path / "final")
    assert game.evaluate(saved) == game.evaluate(policy)


@pytest.mark.parametrize("submitted", [False, True])
def test_explicit_update_budget_is_preserved_in_provenance(tmp_path, local, submitted):
    game = load_game("kuhn_poker")
    options = {"submit": True} if submitted else {"output": tmp_path / "trained.json"}
    result = train(game, "cfr", steps=3, seed=7, **options)
    if submitted:
        result.run(local)
        assert result.to_document()["steps"] == 3
        run_local_attempt(result.id, runs=local.runs)
        result = result.result(timeout=10)
    assert result._portable_training.steps == 3
    expected = train(game, "cfr", iterations=3, seed=7)
    assert game.evaluate(result) == game.evaluate(expected)


@pytest.mark.parametrize("frames_per_update, expected_frames", [(None, [None, None, None]), (32, [0, 64, 128])])
def test_schedules_count_updates_and_frames_are_optional(tmp_path, frames_per_update, expected_frames):
    from benchmax.training import Algorithm
    from benchmax.training.cfr import CFRTrainingFunction

    class Learner(Algorithm):
        def __init__(self, game, *, seed, frames_per_update=None):
            self.frames_per_update = frames_per_update
            self.cfr = CFRTrainingFunction(iterations=4)(game, seed=seed)
            self.frames = None if frames_per_update is None else 0

        def __call__(self):
            self.cfr()
            if self.frames is not None:
                self.frames += self.frames_per_update

        def policy_snapshot(self):
            return self.cfr.policy_snapshot()

    records = []
    train(load_game("kuhn_poker"), Learner, steps=4, seed=7, params={"frames_per_update": frames_per_update},
          evaluate_every=[0, 2, 4],
          checkpoint_directory=tmp_path, training_callback=lambda ref, evals, metadata: records.append(metadata))
    assert [record["step"] for record in records] == [0, 2, 4]
    assert [record.get("frames") for record in records] == expected_frames
    assert all(("frames" in record) == (frames_per_update is not None) for record in records)


def test_checkpoints_keep_the_training_producer_for_publication(tmp_path):
    store = LocalStore(tmp_path / "store")
    checkpoints = []

    def publish(reference, results, metadata):
        checkpoints.append(store.publish_policy(reference))

    final = train(load_game("kuhn_poker"), "cfr", iterations=2, seed=7, checkpoint_every=1,
                  checkpoint_directory=tmp_path / "checkpoints", training_callback=publish)
    final_reference = store.publish_policy(final)
    producer = store.read_document(final_reference.object)["manifest"]["producer"]
    assert "release" in producer and "provenance" in producer
    assert len(checkpoints) == 2
    for reference in checkpoints:
        assert store.read_document(reference.object)["manifest"]["producer"] == producer


@pytest.mark.parametrize("kwargs", [{"evaluator": "nash_conv"}, {"keep_checkpoints": 5},
                                    {"checkpoint_directory": "unused"}])
def test_monitoring_settings_need_a_schedule(kwargs):
    with pytest.raises(ValueError, match="schedule"):
        train(load_game("kuhn_poker"), "cfr", seed=7, iterations=2, **kwargs)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
@pytest.mark.parametrize("fail", [False, True])
def test_monitoring_restores_torch_randomness(device, fail):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")

    rng = torch if device == "cpu" else getattr(torch, device)
    torch.rand(4, device=device)
    before = rng.get_rng_state()
    with pytest.raises(RuntimeError, match="callback failed") if fail else nullcontext(), _isolated_randomness():
        torch.rand(4, device=device)
        if fail:
            raise RuntimeError("callback failed")
    assert torch.equal(rng.get_rng_state(), before)


@pytest.mark.parametrize('submit', [False, True])
@pytest.mark.parametrize('override', [False, True])
def test_named_evaluations_reach_training_callback(tmp_path, submit, override):
    selections = {'first': {'name': 'nash_conv'}, 'second': 'nash_conv'}
    game = load_game('kuhn_poker', evaluator='nash_conv' if override else selections)
    calls = []

    def callback(reference, metrics, labels):
        calls.append((metrics, labels))

    options = {'evaluators': selections} if override else {}
    result = train(game, 'cfr', iterations=2, seed=7, evaluate_every=1,
                   training_callback=callback, max_workers=2, submit=submit,
                   **({} if submit else {'checkpoint_directory': tmp_path / 'checkpoints'}), **options)
    if submit:
        result.run(LocalTarget(runs=str(tmp_path / 'runs'))).result(timeout=30)
    assert [labels['step'] for _, labels in calls] == [1, 2]
    for metrics, _ in calls:
        assert list(metrics) == ['first', 'second']
        assert metrics['first'] == metrics['second']
        assert 'exploitability' in metrics['first']
