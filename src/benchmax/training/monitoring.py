"""Step-based evaluation, checkpoint publication and callback delivery."""

from __future__ import annotations

import contextlib
import random
import sys
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np

from benchmax.execution.artifacts.policies import _PolicySource
from benchmax.execution.jobs.checkpoints import publish_training_record
from benchmax.execution.jobs.reference import Reference
from benchmax.execution.jobs.submission import game_entry
from benchmax.policy import PolicyProfile
from benchmax.training.algorithm import Algorithm, RegisteredAlgorithm


@contextlib.contextmanager
def _isolated_randomness():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch = sys.modules.get("torch")
    torch_state = torch.random.get_rng_state() if torch is not None else None
    cuda_state = torch.cuda.get_rng_state_all() if torch is not None and torch.cuda.is_initialized() else None
    mps_state = torch.mps.get_rng_state() if torch is not None and torch.backends.mps.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        if torch_state is not None:
            torch.random.set_rng_state(torch_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)
        if mps_state is not None:
            torch.mps.set_rng_state(mps_state)


class TrainingMonitor:
    def __init__(self, game, config, directory, *, callback=None, source=None):
        self.game, self.config, self.callback, self.source = game, config, callback, source
        if (config["evaluate_every"] is not None and config["evaluator"] is None
                and config.get("evaluators") is None and game.evaluator is None):
            raise ValueError("checkpoint evaluation requested but this game has no evaluator")
        self.directory = Path(directory)
        self.started, self.monitoring_seconds = time.perf_counter(), 0.0

    @classmethod
    def create(cls, game, algorithm, config, *, callback=None, directory=None, source=None) -> TrainingMonitor | None:
        if config is None:
            return None

        supports_snapshots = isinstance(algorithm, RegisteredAlgorithm) or (
            isinstance(algorithm, type) and issubclass(algorithm, Algorithm)
            and algorithm._supports_snapshots())
        if not supports_snapshots:
            raise ValueError("evaluation and checkpointing require an Algorithm class implementing policy_snapshot()")

        if directory is None:
            directory = Path.cwd() / "runs" / "checkpoints" / uuid.uuid4().hex

        if source is None and config["checkpoint_every"] is not None:
            source = _PolicySource(game_entry(game))

        return cls(game, config, directory, callback=callback, source=source)

    def _due(self, name, step):
        schedule = self.config[name]
        if schedule is None:
            return False
        if isinstance(schedule, int):
            return step > 0 and step % schedule == 0
        return step in schedule

    def report(
        self, step: int, snapshot: Callable[[], PolicyProfile], *, frames: int | None = None, final: bool = False
    ) -> None:
        save = self._due("checkpoint_every", step)
        evaluate = self._due("evaluate_every", step)
        if not save and not evaluate:
            return

        monitoring_started = time.perf_counter()
        try:
            with _isolated_randomness():
                profile = snapshot()
                results = {}
                evaluation_seconds = 0.0
                if evaluate:
                    started = time.perf_counter()
                    results = self.game.evaluate(profile, evaluator=self.config["evaluator"],
                                                 evaluators=self.config.get("evaluators"),
                                                 max_workers=self.config.get("max_workers", 1))
                    evaluation_seconds = time.perf_counter() - started

                labels = {"step": step, "final": final, "evaluation_seconds": evaluation_seconds,
                          "training_seconds": monitoring_started - self.started - self.monitoring_seconds}
                if frames is not None:
                    labels["frames"] = frames

                publication = publish_training_record(self.directory, profile if save else None, self.source,
                                                      results, labels, self.config["keep_checkpoints"])
                with contextlib.ExitStack() as resources:
                    reference = resources.enter_context(publication)  # Publication already pins saved checkpoints.
                    if self.callback is not None:
                        if reference is None:
                            reference = Reference._from_memory(profile, game=self.game, source=self.source)
                            resources.callback(reference.release)
                            resources.enter_context(reference.pin())
                        self.callback(reference, results, labels)
        finally:
            self.monitoring_seconds += time.perf_counter() - monitoring_started
