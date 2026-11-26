"""Process-local policy ownership for references passed to immediate callbacks."""

from contextlib import contextmanager
from threading import RLock

from benchmax.execution.artifacts.policies import write_policy
from benchmax.execution.jobs.reference import Reference
from benchmax.execution.jobs.submission import game_entry
from benchmax.execution.specs import _policy_game_document


class _MemoryPolicy:
    def __init__(self, profile, game, source):
        self.profile, self.game, self.source = profile, game, source
        self.retained, self.pins = True, 0
        self.lock = RLock()

    def _collect(self):
        if not self.retained and self.pins == 0:
            self.profile = self.game = self.source = None

    @contextmanager
    def pin(self):
        with self.lock:
            if self.profile is None:
                raise FileNotFoundError("in-memory policy reference has expired")
            self.pins += 1
            profile = self.profile
        try:
            yield profile
        finally:
            with self.lock:
                self.pins -= 1
                self._collect()

    def release(self):
        with self.lock:
            self.retained = False
            self._collect()

    def _load_reference(self, reference, *, expected_game=None):
        with self.pin() as profile:
            if (expected_game is not None
                    and _policy_game_document(game_entry(self.game)) != _policy_game_document(expected_game)):
                raise ValueError("game differs from the in-memory policy's game")

            return profile

    def _save_reference(self, reference, path):
        with self.pin() as profile:
            if self.source is None:
                return profile.save(path, game=self.game)

            return Reference.from_path(write_policy(profile, self.source, path).uri)
