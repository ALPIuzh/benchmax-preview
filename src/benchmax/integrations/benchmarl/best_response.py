"""Returns and response training for trained BenchMARL experiments, such as VMAS and PettingZoo tasks."""

from __future__ import annotations

import contextlib
import copy
import os
import tempfile
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from benchmarl.environments.common import TaskClass
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.callback import Callback
from tensordict import TensorDictBase
from tensordict.nn import TensorDictModuleBase, TensorDictSequential
from torchrl.data import Composite
from torchrl.envs import Compose, EnvBase, SerialEnv, Transform, TransformedEnv
from torchrl.envs.utils import ExplorationType, set_exploration_type

from benchmax.integrations.benchmarl.training import _apply, _training_output
from benchmax.seeding import derive_seed

if TYPE_CHECKING:
    from benchmax.evaluation.approximate import ApproximateExploitabilityEvaluator

_STREAM = "approximate-exploitability"
_PARAMETER_GROUPS = {"experiment", "algorithm", "model"}


class _FixedExploration(TensorDictModuleBase):
    """Run a policy under one exploration type; collectors otherwise request ``RANDOM``."""

    def __init__(self, module: TensorDictModuleBase, exploration_type: ExplorationType):
        super().__init__()
        self.module = module
        self.exploration_type = exploration_type
        self.in_keys = list(module.in_keys)
        self.out_keys = list(module.out_keys)

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        with set_exploration_type(self.exploration_type):
            return self.module(tensordict)


class _FrozenGroups(Transform):
    """Choose the frozen groups' actions inside the environment and hide them from the learner."""

    def __init__(self, policies: Mapping[str, TensorDictModuleBase]):
        super().__init__()
        self.groups = tuple(policies)
        self.policy = TensorDictSequential(*policies.values())

    @torch.no_grad()
    def _inv_call(self, tensordict: TensorDictBase) -> TensorDictBase:
        return self.policy(tensordict)

    def transform_input_spec(self, input_spec: Composite) -> Composite:
        for group in self.groups:
            del input_spec["full_action_spec", group]
        return input_spec


class _ResponseTask(TaskClass):
    """A task in which only ``learner`` acts; every other group follows a fixed policy inside the environment."""

    def __init__(self, task: TaskClass, learner: str, frozen: Mapping[str, TensorDictModuleBase]):
        super().__init__(name=task.name, config=task.config)
        self._task, self._learner, self._frozen = task, learner, dict(frozen)

    def __getstate__(self):
        # BenchMARL pickles its config; the frozen policies belong only to this run.
        return {**self.__dict__, "_frozen": None}

    def _learner_spec(self, spec: Composite | None) -> Composite | None:
        if spec is None:
            return None
        spec = spec.clone()
        for group in self._frozen.keys() & spec.keys():
            del spec[group]
        return spec

    def get_env_fun(self, num_envs, continuous_actions, seed, device):
        return self._task.get_env_fun(num_envs, continuous_actions, seed, device)

    def get_env_transforms(self, env):
        return [*self._task.get_env_transforms(env), _FrozenGroups(self._frozen)]

    def get_reward_sum_transform(self, env):
        return self._task.get_reward_sum_transform(env)

    def get_replay_buffer_transforms(self, env, group):
        return self._task.get_replay_buffer_transforms(env, group)

    def supports_continuous_actions(self):
        return self._task.supports_continuous_actions()

    def supports_discrete_actions(self):
        return self._task.supports_discrete_actions()

    def max_steps(self, env):
        return self._task.max_steps(env)

    def has_render(self, env):
        return self._task.has_render(env)

    def group_map(self, env):
        return {self._learner: self._task.group_map(env)[self._learner]}

    def observation_spec(self, env):
        return self._learner_spec(self._task.observation_spec(env))

    def info_spec(self, env):
        return self._learner_spec(self._task.info_spec(env))

    def state_spec(self, env):
        return self._task.state_spec(env)

    def action_spec(self, env):
        return self._learner_spec(self._task.action_spec(env))

    def action_mask_spec(self, env):
        return self._learner_spec(self._task.action_mask_spec(env))

    def env_name(self):
        return self._task.env_name()


class _Checkpoints(Callback):
    """Hand frozen copies of the learner's policy to ``select`` at frame thresholds."""

    def __init__(self, group: str, frames: tuple[int, ...], select: Callable[[TensorDictModuleBase, int], None]):
        super().__init__()
        self.group, self.frames, self.select = group, frames, select
        self.next_checkpoint = 0

    def __getstate__(self):
        # BenchMARL pickles its config; the closure holds live policies and environments.
        return {**self.__dict__, "experiment": None, "select": None}

    def on_train_end(self, training_td, group):
        if group == self.group:
            self._capture()

    def _capture(self):
        frames = self.experiment.total_frames
        if self.next_checkpoint == len(self.frames) or frames < self.frames[self.next_checkpoint]:
            return
        while self.next_checkpoint < len(self.frames) and frames >= self.frames[self.next_checkpoint]:
            self.next_checkpoint += 1
        policy = self.experiment.algorithm.get_policy_for_loss(self.group)
        self.select(_frozen_copy(policy, self.experiment.config.sampling_device), frames)


def _frozen_copy(module: TensorDictModuleBase, device: str) -> TensorDictModuleBase:
    module = copy.deepcopy(module).to(device).eval()
    module.requires_grad_(False)
    return module


def _network_weights(state: Mapping[str, Any]) -> dict[str, Any]:
    """Select a TorchRL loss state's networks, including targets, but not its coefficients."""
    return {key: value for key, value in state.items() if key.split(".", 1)[0].endswith("_params")}


def _group_values(rollout: TensorDictBase, group: str, group_value: str) -> float:
    """Return one group's undiscounted return over the first episode of a single-trajectory rollout."""
    done = rollout.get(("next", "done")).reshape(rollout.shape[0], -1).any(-1)
    ends = done.nonzero()
    length = int(ends[0, 0]) + 1 if len(ends) else rollout.shape[0]
    reward = rollout.get(("next", group, "reward"), None)
    if reward is None:
        # BenchMARL broadcasts a shared reward to every agent of a group.
        reward = rollout.get(("next", "reward")).expand(rollout.get(group).shape).unsqueeze(-1)
    per_agent = reward[:length].sum(0)
    return float(per_agent.sum() if group_value == "sum" else per_agent.mean())


class _TaskBackend:
    """Returns and response training for the groups of one trained experiment."""

    def __init__(
        self, reference: Experiment, evaluator: ApproximateExploitabilityEvaluator, output_dir: str,
    ) -> None:
        if reference.algorithm.has_rnn:
            raise ValueError("approximate best responses do not support recurrent models")
        params = dict(evaluator.params or {})
        unknown = sorted(set(params) - _PARAMETER_GROUPS)
        if unknown:
            raise ValueError(f"unknown response parameter groups: {unknown}; expected {sorted(_PARAMETER_GROUPS)}")

        self._reference, self._evaluator = reference, evaluator
        self.groups = tuple(reference.group_map)
        self.group_sizes = {group: len(agents) for group, agents in reference.group_map.items()}
        self.algorithm = reference.algorithm_name
        self._mode = ExplorationType.DETERMINISTIC if evaluator.deterministic_reference else ExplorationType.RANDOM
        self._config = self._response_config(reference.config, params.get("experiment"), output_dir)
        self._algorithm_config = _apply(copy.deepcopy(reference.algorithm_config), params.get("algorithm"))
        if evaluator.warm_start or "model" not in params:
            self._model_config = copy.deepcopy(reference.model_config)
            self._critic_model_config = copy.deepcopy(reference.critic_model_config)
        else:
            self._model_config = _apply(copy.deepcopy(reference.model_config), params["model"])
            self._critic_model_config = None
        device, mode = self._config.sampling_device, self._mode
        self._policies = {
            group: _FixedExploration(_frozen_copy(reference.algorithm.get_policy_for_loss(group), device), mode)
            for group in self.groups
        }
        self._env = self._environment()

    @classmethod
    @contextlib.contextmanager
    def open(
        cls, reference: Experiment | str | os.PathLike[str], evaluator: ApproximateExploitabilityEvaluator,
    ) -> Iterator[_TaskBackend]:
        with tempfile.TemporaryDirectory(prefix="benchmax-best-response-") as output_dir, \
                _training_output(evaluator.verbose), contextlib.ExitStack() as stack:
            if not isinstance(reference, Experiment):
                reference = Experiment.reload_from_file(str(reference), experiment_patch={
                    "save_folder": output_dir, "loggers": [], "create_json": False, "evaluation": False,
                    "checkpoint_interval": 0, "checkpoint_at_end": False,
                })
                stack.callback(reference.close)
            backend = cls(reference, evaluator, output_dir)
            try:
                yield backend
            finally:
                backend._env.close()

    @staticmethod
    def _response_config(
        reference: ExperimentConfig, overrides: Mapping[str, Any] | None, output_dir: str,
    ) -> ExperimentConfig:
        config = _apply(copy.deepcopy(reference), overrides)
        config.max_n_iters = None
        config.evaluation = False
        config.render = False
        config.loggers = []
        config.create_json = False
        config.checkpoint_interval = 0
        config.checkpoint_at_end = False
        config.restore_file = None
        config.save_folder = output_dir
        return config

    def _environment(self) -> EnvBase:
        """Build an evaluation environment the way BenchMARL builds its test environment."""
        task, device = self._reference.task, self._config.sampling_device
        env_fun = task.get_env_fun(
            num_envs=self._evaluator.batch_size, continuous_actions=self._reference.continuous_actions,
            seed=self._evaluator.seed, device=device,
        )
        env = env_fun()
        if env.batch_size == ():
            # Unbatched tasks such as PettingZoo's are batched the way BenchMARL batches them for training.
            env.close()
            env = SerialEnv(self._evaluator.batch_size, env_fun)
        env = TransformedEnv(env, Compose(*task.get_env_transforms(env))).to(device)
        env = self._reference.algorithm.process_env_fun(lambda: env)()
        if len(env.batch_size) > 1:
            env.close()
            raise ValueError(f"expected at most one environment batch dimension, got {tuple(env.batch_size)}")
        return env

    def candidates(self, response: TensorDictModuleBase) -> dict[str, TensorDictModuleBase]:
        candidates = {"stochastic": _FixedExploration(response, ExplorationType.RANDOM)}
        if self._evaluator.greedy:
            candidates["greedy"] = _FixedExploration(response, ExplorationType.DETERMINISTIC)
        return candidates

    @torch.no_grad()
    def returns(
        self, deviation: tuple[str, TensorDictModuleBase] | None, episodes: int, *stream: str | int,
    ) -> np.ndarray:
        """Sample group values with one group optionally replaced, without touching global RNG state."""
        policy = TensorDictSequential(*(
            deviation[1] if deviation is not None and group == deviation[0] else self._policies[group]
            for group in self.groups
        ))
        seed = derive_seed(self._evaluator.seed, _STREAM, *stream)
        env, max_steps = self._env, self._reference.max_steps
        device = torch.device(env.device) if env.device is not None else torch.device("cpu")
        values: list[list[float]] = []
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(seed)
            with contextlib.suppress(NotImplementedError):
                env.set_seed(seed)
            while len(values) < episodes:
                rollouts = env.rollout(
                    max_steps=max_steps, policy=policy, auto_cast_to_device=True, break_when_any_done=False,
                ).unbind(0)
                values.extend(
                    [_group_values(rollout, group, self._evaluator.group_value) for group in self.groups]
                    for rollout in rollouts
                )
        return np.asarray(values[:episodes])

    def train(
        self, group: str, *, seed: int, checkpoint_frames: tuple[int, ...],
        on_checkpoint: Callable[[TensorDictModuleBase, int], None],
    ) -> None:
        config = copy.deepcopy(self._config)
        config.max_n_frames = self._evaluator.total_frames
        checkpoints = _Checkpoints(group, checkpoint_frames, on_checkpoint)
        frozen = {member: policy for member, policy in self._policies.items() if member != group}
        experiment = Experiment(
            task=_ResponseTask(self._reference.task, group, frozen),
            algorithm_config=copy.deepcopy(self._algorithm_config), model_config=copy.deepcopy(self._model_config),
            critic_model_config=copy.deepcopy(self._critic_model_config), seed=seed, config=config,
            callbacks=[checkpoints],
        )
        try:
            if self._evaluator.warm_start:
                self._load_reference_networks(experiment, group)
        except BaseException:
            experiment.close()
            raise

        experiment.run()
        checkpoints._capture()  # A final batch may skip the optimizer hook.

    def _load_reference_networks(self, experiment: Experiment, group: str) -> None:
        weights = _network_weights(self._reference.losses[group].state_dict())
        expected = _network_weights(experiment.losses[group].state_dict())
        if weights.keys() != expected.keys():
            raise ValueError(f"group {group!r}: reference networks do not match the response algorithm")
        experiment.losses[group].load_state_dict(weights, strict=False)
        if not experiment.config.collect_with_grad:
            experiment.collector.update_policy_weights_()
