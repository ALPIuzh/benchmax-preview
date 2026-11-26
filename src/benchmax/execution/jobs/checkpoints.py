"""Immutable training records and checkpoint retention using ordinary files."""

from __future__ import annotations

import contextlib
import json
import logging
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from benchmax.execution.artifacts.policies import load_policy, resolve_policy_artifact, write_policy
from benchmax.execution.artifacts.results import _metrics_document
from benchmax.execution.jobs.reference import Reference
from benchmax.execution.targets.service import JobError, _read_json
from benchmax.utils.files import _exclusive_file_lock
from benchmax.utils.json import canonical_json, write_document

LEASE_SECONDS = 120.0
_RECORD_PAGE_SIZE = 100


class CheckpointExpiredError(FileNotFoundError):
    """A checkpoint was released or evicted before it could be claimed."""


def checkpoint_directory(output):
    output = Path(output)
    return output.with_name(output.name + ".checkpoints")


def job_checkpoint_directory(run: Path) -> Path:
    """Resolve a durable job's checkpoint directory, including the legacy layout."""
    record = _read_json(run / "job.json")
    output = record.get("output")
    if not isinstance(output, str):
        raise JobError(f"job {run.name} has no valid output location")

    directory = checkpoint_directory(output)
    return directory / run.name if record.get("checkpoint_layout") == "job" else directory


@contextlib.contextmanager
def _retention(directory, *, write=True):
    directory = Path(directory)
    path = directory / "retention.json"
    if not write and not path.exists():
        yield {"next": 1, "checkpoints": {}}
        return

    directory.mkdir(parents=True, exist_ok=True)
    with _exclusive_file_lock(directory / "retention.lock"):
        state = json.loads(path.read_text()) if path.exists() else {"next": 1, "checkpoints": {}}
        yield state
        if not write:
            return

        expired = _prune(directory, state["checkpoints"])
        write_document(state, path)
        for artifact in expired:
            try:
                shutil.rmtree(artifact)
            except FileNotFoundError:
                pass
            except OSError:
                logging.getLogger(__name__).warning("checkpoint cleanup failed in %s", artifact, exc_info=True)


def _live(record):
    return record is not None and (record["retained"] or any(t > time.time() for t in record["leases"].values()))


def _prune(directory, checkpoints):
    expired = []
    for identifier, record in list(checkpoints.items()):
        record["leases"] = {token: expiry for token, expiry in record["leases"].items() if expiry > time.time()}
        if not _live(record):
            expired.append(directory / record["directory"])
            del checkpoints[identifier]
    return expired


def checkpoint_reference(identifier, *, directory=None, job=None) -> Reference:
    location = {"directory": str(Path(directory).resolve())} if job is None else {"job": job.reference().to_document()}
    return Reference.from_document({"schema_version": 1, "kind": "checkpoint", "output": "policy",
                                    "checkpoint": identifier, "location": location})


@contextlib.contextmanager
def publish_training_record(directory, profile, source, results, metadata, keep):
    """Record metrics, whether or not a policy snapshot is saved with them."""
    results = _metrics_document(results)
    metadata = json.loads(canonical_json(metadata))
    directory = Path(directory)
    name, token, artifact = uuid.uuid4().hex, uuid.uuid4().hex, None
    if profile is not None:
        artifact = write_policy(profile, source, directory / name)

    try:
        with _retention(directory) as state:
            identifier = state["next"]
            if artifact is not None:
                checkpoints = state["checkpoints"]
                checkpoints[str(identifier)] = {
                    "reference": Reference.from_path(artifact.uri).to_document(), "directory": name,
                    "retained": keep != 0, "leases": {token: time.time() + LEASE_SECONDS}}
                if keep != "all":
                    retained = sorted(int(key) for key, record in checkpoints.items() if record["retained"])
                    for expired in retained[:max(0, len(retained) - keep)]:
                        checkpoints[str(expired)]["retained"] = False
            record = {"id": identifier, "checkpoint": identifier if artifact is not None else None,
                      "evaluation_results": results, "metadata": metadata}
            write_document(record, directory / "events" / f"{identifier:020d}.json")
            state["next"] += 1
    except BaseException:
        if artifact is not None:
            # Atomic publication may succeed before a directory flush reports failure.
            with contextlib.suppress(OSError, ValueError), _retention(directory, write=False) as saved:
                if all(record["directory"] != name for record in saved["checkpoints"].values()):
                    shutil.rmtree(directory / name, ignore_errors=True)
        raise

    if artifact is None:
        yield None
    else:
        reference = checkpoint_reference(identifier, directory=directory)
        with reference._storage().pin(claim={"token": token, "reference": checkpoints[str(identifier)]["reference"]}):
            yield reference


def checkpoint_request(directory, operation, **fields):
    """Read the immutable metric records, or change which checkpoints are retained."""
    with _retention(directory, write=operation not in {"list", "download"}) as state:
        checkpoints = state["checkpoints"]
        if operation == "list":
            if type(fields.get("after", 0)) is not int or fields.get("after", 0) < 0:
                raise ValueError("after must be a nonnegative integer")
            records = []
            start = fields.get("after", 0) + 1
            for identifier in range(start, min(start + _RECORD_PAGE_SIZE, state["next"])):
                record = json.loads((Path(directory) / "events" / f"{identifier:020d}.json").read_text())
                record["available"] = _live(checkpoints.get(str(record["checkpoint"])))
                records.append(record)
            return {"records": records}

        identifier = fields["checkpoint"]
        record = checkpoints.get(str(identifier))
        if not _live(record):
            if operation in {"release", "unpin"}:
                return {}
            raise CheckpointExpiredError(f"checkpoint {identifier} is no longer retained")

        leases = record["leases"]
        if operation == "claim":
            resolve_policy_artifact(Reference.from_document(record["reference"])._artifact_metadata())
            token = uuid.uuid4().hex
            leases[token] = time.time() + LEASE_SECONDS
            return {"token": token, "reference": record["reference"]}
        if (operation in {"renew", "download"} and leases.get(fields["token"], 0) <= time.time()
                and not (operation == "renew" and record["retained"])):
            raise CheckpointExpiredError("checkpoint lease has expired")
        if operation == "renew":
            leases[fields["token"]] = time.time() + LEASE_SECONDS
        elif operation == "unpin":
            leases.pop(fields["token"], None)
        elif operation == "release":
            record["retained"] = False
        elif operation == "download":
            from benchmax.execution.targets.slurm.transfer import pack_policy

            return pack_policy(Reference.from_document(record["reference"])._artifact_metadata(), limit=fields["limit"])
        else:
            raise ValueError(f"unknown checkpoint operation {operation!r}")
        return {}


_ACTIVE_PINS = threading.local()


class _CheckpointStorage:
    """Storage behind checkpoint references. Users only ever see the ordinary ``Reference`` type."""

    def __init__(self, reference):
        document = reference.to_document()
        self.identifier, self.location = document["checkpoint"], document["location"]
        self.key = reference._document_json
        self.handle = None
        self.target = None
        if "job" in self.location:
            from benchmax.execution.targets.registry import target_from_document

            producer = Reference.from_document(self.location["job"])
            self.handle, _ = producer._open()
            self.target = target_from_document(producer.target)

    @property
    def is_local(self):
        return self.target is None or self.target.to_document()["kind"] == "local"

    def request(self, operation, **fields):
        if self.handle is not None:
            return self.handle.checkpoints(operation, checkpoint=self.identifier, **fields)
        return checkpoint_request(self.location["directory"], operation, checkpoint=self.identifier, **fields)

    @contextlib.contextmanager
    def pin(self, *, claim=None):
        active = getattr(_ACTIVE_PINS, "claims", None)
        if active is None:
            active = _ACTIVE_PINS.claims = {}
        if self.key in active:
            yield active[self.key]
            return
        claim = self.request("claim") if claim is None else claim
        active[self.key] = claim
        token, stop, errors = claim["token"], threading.Event(), []

        def renew():
            while not stop.wait(LEASE_SECONDS / 4):
                try:
                    self.request("renew", token=token)
                except Exception as error:  # noqa: BLE001 - propagate background lease failures
                    errors.append(error)
                    return

        heartbeat = threading.Thread(target=renew, daemon=True)
        heartbeat.start()
        try:
            yield claim
            if errors:
                raise RuntimeError("checkpoint lease renewal failed") from errors[0]
        finally:
            del active[self.key]
            stop.set()
            heartbeat.join()
            self.request("unpin", token=token)

    def release(self):
        self.request("release")

    def _save_reference(self, reference, path):
        with self.pin() as claim:
            if self.is_local:
                return Reference.from_document(claim["reference"]).save(path)
            from benchmax.execution.targets.slurm.transfer import unpack_policy

            bundle = self.request("download", token=claim["token"])
            artifact = unpack_policy(
                bundle, Path(path), digest=bundle["digest"], limit=self.target.transfer_limit_bytes)
            return Reference.from_path(artifact.uri)

    def _load_reference(self, reference, *, expected_game=None):
        with contextlib.ExitStack() as resources:
            claim = resources.enter_context(self.pin())
            local = Reference.from_document(claim["reference"])
            if not self.is_local:
                directory = resources.enter_context(tempfile.TemporaryDirectory(prefix="benchmax-checkpoint-"))
                local = self._save_reference(reference, Path(directory) / "policy")
            artifact = local._artifact_metadata()
            if expected_game is None:
                _, _, source = resolve_policy_artifact(artifact)
                expected_game = source.game
            return load_policy(artifact, expected_game=expected_game, retain_source=False)
