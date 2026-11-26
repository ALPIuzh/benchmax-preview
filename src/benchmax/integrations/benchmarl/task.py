"""Use a native BenchMARL task with BenchMAX training and evaluation."""

from __future__ import annotations

from functools import cache, partial
from typing import TYPE_CHECKING

from hydra.utils import get_class

from benchmax.config import _group_directory, _read
from benchmax.core import Game

if TYPE_CHECKING:
    from collections.abc import Mapping

    from benchmarl.environments import TaskClass

    from benchmax.core import Player


def _group_spaces(observations, actions, size):
    from torchrl.data import Categorical

    shape = observations["observation"].shape if "observation" in observations else ()
    if (set(observations.keys(True, True)) != {"observation"} or len(shape) != 2 or shape[0] != size
            or not isinstance(actions, Categorical) or actions.shape != (size,)):
        raise ValueError("native BenchMARL tasks require flat observations and one categorical action per agent")
    return tuple(shape[1:]), tuple(range(actions.space.n))


@cache
def _rollout_adapters():
    return _read(_group_directory("benchmarl").joinpath("rollout_adapters.yaml"), "benchmarl/rollout_adapters")


def _rollout_row_factory(task):
    from benchmax.integrations.benchmarl.rollout import _RolloutRow

    path = _rollout_adapters().get(task.env_name())
    row = _RolloutRow if path is None else get_class(path)
    if not issubclass(row, _RolloutRow):
        raise TypeError(f"BenchMARL rollout adapter {path!r} must subclass _RolloutRow")
    factory = task.get_env_fun(num_envs=1, continuous_actions=False, seed=0, device="cpu")
    return partial(row, factory)


class BenchMARLTaskGame(Game):
    """A game that trains and rolls out through a native BenchMARL task.

    ``agents`` maps BenchMAX player IDs to the task's agent names. Observation
    and action spaces must match the task's specs.
    """

    provenance = "benchmarl"

    def __init__(self, *, task: TaskClass, agents: Mapping[Player, str], **kwargs) -> None:
        super().__init__(**kwargs)
        if (set(agents) != set(self.players) or any(not isinstance(agent, str) or not agent for agent in agents.values())
                or len(set(agents.values())) != len(agents)):
            raise ValueError("agents must give each player a distinct BenchMARL agent name")
        self.benchmarl_task = task
        self.benchmarl_agents = dict(agents)

    @classmethod
    def from_task(cls, task: TaskClass, *, name: str | None = None, evaluator=None,
                  is_fully_observable: bool = False, is_simultaneous: bool = True, description: str = ""):
        """Build a game from ``task``, numbering players in its group and agent order."""
        if not task.supports_discrete_actions():
            raise ValueError("BenchMAX policy profiles require categorical actions")
        env = _rollout_row_factory(task)().env
        try:
            observations, actions = task.observation_spec(env), task.action_spec(env)
            agents, observation_spaces, action_spaces = {}, {}, {}
            for group, names in task.group_map(env).items():
                shape, choices = _group_spaces(observations[group], actions[group, "action"], len(names))
                for agent in names:
                    player = len(agents)
                    agents[player] = agent
                    observation_spaces[player], action_spaces[player] = shape, choices
            return cls(task=task, agents=agents, name=name or task.name.lower(), players=tuple(agents),
                       observation_spaces=observation_spaces, action_spaces=action_spaces,
                       is_fully_observable=is_fully_observable, is_simultaneous=is_simultaneous,
                       max_episode_steps=task.max_steps(env), evaluator=evaluator, description=description)
        finally:
            env.close()

    def new_env(self, batch_size: int = 1):
        from benchmax.integrations.benchmarl.rollout import _TaskGameInstance

        return _TaskGameInstance(self, batch_size, _rollout_row_factory(self.benchmarl_task))
