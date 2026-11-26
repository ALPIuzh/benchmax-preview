"""VMAS rollout adapter that isolates random state per row and separates time limits from terminations."""

from contextlib import contextmanager

from vmas.simulator.environment.environment import Environment

from benchmax.integrations.benchmarl.rollout import _RolloutRow


class _VmasRolloutRow(_RolloutRow):
    def __init__(self, factory):
        self._rng = Environment.vmas_random_state.copy()
        with self._use_rng():
            super().__init__(factory)

    @contextmanager
    def _use_rng(self):
        # VMAS keeps one RNG state on the class. Swap in this row's state.
        shared = Environment.vmas_random_state
        previous = shared.copy()
        shared[:] = self._rng
        try:
            yield
        finally:
            self._rng = shared.copy()
            shared[:] = previous

    def reset(self, seed):
        with self._use_rng():
            return self._restore_done_flags(super().reset(seed))

    def step(self, actions):
        with self._use_rng():
            return self._restore_done_flags(super().step(actions))

    def _restore_done_flags(self, step):
        # TorchRL presents VMAS time limits as terminations in the merged flag.
        terminated = step["terminated"]
        if terminated.item():
            step["terminated"] = self.env.scenario.done().reshape_as(terminated)
            if self.env.max_steps is not None:
                step["truncated"] = (self.env.steps >= self.env.max_steps).reshape_as(terminated)
        return step
