"""Run native BenchMARL tasks as batched BenchMAX environments, one TorchRL environment per row."""

from __future__ import annotations

import numpy as np

from benchmax.core import GameInstance, TimeStep
from benchmax.seeding import numpy_streams


class _RolloutRow:
    def __init__(self, factory):
        self.env = factory()

    def reset(self, seed):
        self.env.set_seed(seed)
        return self.env.reset()

    def step(self, actions):
        return self.env.step(actions)["next"]


class _TaskGameInstance(GameInstance):
    def __init__(self, game, batch_size, make_row):
        super().__init__(game, batch_size)
        if not game.is_simultaneous:
            raise ValueError("native task rollouts require simultaneous actions")

        self._streams = [None] * batch_size
        self._steps = [None] * batch_size
        self._terminated = np.zeros(batch_size, dtype=bool)
        self._truncated = np.zeros(batch_size, dtype=bool)
        self._rows = []
        try:
            for _ in range(batch_size):
                self._rows.append(make_row())
            groups = game.benchmarl_task.group_map(self._rows[0].env)
            slots = {agent: (group, index) for group, agents in groups.items() for index, agent in enumerate(agents)}
            self._slots = {player: slots[name] for player, name in game.benchmarl_agents.items()}
            self._columns = {player: {action: i for i, action in enumerate(game.action_spaces[player])}
                             for player in game.players}
        except BaseException:
            self.close()
            raise

    def _record(self, row, step):
        self._steps[row] = step
        self._terminated[row] = step["terminated"].item()
        truncated = step.get("truncated", None)
        self._truncated[row] = truncated is not None and truncated.item()

    def reset(self, seed=None, *, mask=None):
        rows = np.flatnonzero(self._row_mask(mask))
        if seed is not None:
            streams = numpy_streams(seed, "benchmarl-rollout", self.batch_size)
            for row in rows:
                self._streams[row] = streams[row]
        if any(self._streams[row] is None for row in rows):
            raise RuntimeError("the first reset of each row requires a seed")

        for row in rows:
            seed = int(self._streams[row].integers(2**31))
            self._record(row, self._rows[row].reset(seed))
        return self._snapshot(self._zero_rewards())

    def step(self, actions, *, mask=None):
        rows = np.flatnonzero(self._row_mask(mask))
        actions = self._action_batches(actions)
        rewards = self._zero_rewards()
        inputs = {}
        for row in rows:
            if self._steps[row] is None or self._terminated[row] or self._truncated[row]:
                raise RuntimeError("reset the selected rows before stepping")
            td = self._rows[row].env.full_action_spec.zero()
            for player, (group, index) in self._slots.items():
                legal = self._legal(self._steps[row], player)
                if legal.any():
                    column = self._columns[player].get(actions[player][row], -1)
                    if column < 0 or not legal[column]:
                        raise ValueError(f"illegal action for player {player} in row {row}")
                    td[group, "action"].reshape(-1)[index] = column
            inputs[row] = td

        for row, td in inputs.items():
            step = self._rows[row].step(td)
            self._record(row, step)
            for player, (group, index) in self._slots.items():
                rewards[player][row] = step[group, "reward"].reshape(-1)[index].item()
        return self._snapshot(rewards)

    def _legal(self, step, player):
        group, index = self._slots[player]
        count = len(self.game.action_spaces[player])
        present = step.get((group, "mask"), None)
        if present is not None and not present.reshape(-1)[index].item():
            return np.zeros(count, dtype=bool)
        mask = step.get((group, "action_mask"), None)
        return np.ones(count, dtype=bool) if mask is None else mask.reshape(-1, count)[index].numpy()

    def _snapshot(self, rewards):
        observations = {p: np.zeros((self.batch_size, *shape), dtype=np.float32)
                        for p, shape in self.game.observation_spaces.items()}
        legal = {p: np.zeros((self.batch_size, len(actions)), dtype=bool)
                 for p, actions in self.game.action_spaces.items()}
        for row, step in enumerate(self._steps):
            if step is None or self._terminated[row]:
                continue
            for player, (group, index) in self._slots.items():
                legal[player][row] = self._legal(step, player)
                if legal[player][row].any():
                    shape = self.game.observation_spaces[player]
                    observations[player][row] = step[group, "observation"].reshape(-1, *shape)[index].numpy()
        return TimeStep(observations, rewards, {p: rows.any(-1) for p, rows in legal.items()},
                        legal, self._terminated.copy(), self._truncated.copy(), {})

    def close(self):
        for row in self._rows:
            row.env.close(raise_if_closed=False)
