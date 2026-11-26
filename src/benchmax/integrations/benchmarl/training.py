"""BenchMARL settings, learner construction and training for BenchMAX games."""

from __future__ import annotations

import contextlib
import copy
import io
import logging
import tempfile
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING, Any, Literal

from omegaconf import OmegaConf
from omegaconf.errors import ValidationError

from benchmax.core import Game
from benchmax.integrations.benchmarl.provider import algorithm_config_class
from benchmax.integrations.benchmarl.task import BenchMARLTaskGame
from benchmax.policy import PolicyProfile
from benchmax.providers import require_provider
from benchmax.registry import load_game
from benchmax.seeding import derive_seed, seed_process
from benchmax.training.algorithm import (
    _backend_options,
    _FrameBudgetAlgorithm,
    _validate_training_controls,
    load_algorithm,
)
from benchmax.types import Player

if TYPE_CHECKING:
    from benchmarl.algorithms.common import AlgorithmConfig
    from benchmarl.experiment import Experiment, ExperimentConfig
    from benchmarl.experiment.callback import Callback
    from benchmarl.models import MlpConfig

    from benchmax.execution.specs import TrainingSpec


def _apply(defaults: Any, overrides: Mapping[str, Any] | None) -> Any:
    """Merge validated overrides onto one BenchMARL dataclass."""

    if not overrides:
        return defaults

    known = {field.name for field in fields(defaults)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise ValueError(f"unknown {type(defaults).__name__} settings: {unknown}; available settings: {sorted(known)}")

    try:
        structured = OmegaConf.structured(defaults)
    except ValidationError:
        for key, value in overrides.items():
            setattr(defaults, key, value)

        return defaults

    return OmegaConf.to_object(OmegaConf.merge(structured, dict(overrides)))


@dataclass(frozen=True)
class _BenchMARLSettings:
    """Validated data shared by training, policy reloading, and resource auditing."""

    algorithm: AlgorithmConfig
    experiment: ExperimentConfig
    model: MlpConfig
    total_frames: int
    device: str = "auto"
    verbose: bool = True
    cuda_graphs: bool = True
    torch_threads: int | Literal["auto"] | None = "auto"
    matmul_precision: str | None = None
    sampling_device: str = "cpu"


def _prepare_experiment(
    game: Game, settings: _BenchMARLSettings, *, seed: int, resources: contextlib.ExitStack,
    response_player=None, opponents=None, callbacks=None, initial_policy=None, initial_critic=None, reset_horizon=None
) -> Experiment:
    """Create and seed an experiment within the caller's resource scope, optionally starting a response's networks."""
    import torch

    experiment_seed = derive_seed(seed, "training", "experiment")
    seed_process(experiment_seed)
    torch.manual_seed(experiment_seed)
    device = _resolve_device(settings.device)
    resources.enter_context(_training_threads(device, settings.torch_threads))
    resources.enter_context(_training_matmul_precision(device, settings.matmul_precision))
    output_dir = resources.enter_context(tempfile.TemporaryDirectory(prefix="benchmax-training-"))
    resources.enter_context(_training_output(settings.verbose))
    experiment = _create_experiment(game, settings, seed=experiment_seed, device=device, output_dir=output_dir,
                                    response_player=response_player, opponents=opponents, callbacks=callbacks,
                                    reset_horizon=reset_horizon)
    try:
        if initial_policy is not None:
            _load_initial_actor(experiment, initial_policy, response_player)
        if initial_critic is not None:
            _load_initial_critic(experiment, initial_critic, response_player)
        experiment.collector.set_seed(derive_seed(seed, "training", "collector"))
    except BaseException:
        experiment.close()
        raise

    return experiment


def _build_settings(
    *, name: str, provider: str = "benchmarl", total_frames: int = 100_000, device: str = "auto", verbose: bool = True,
    cuda_graphs: bool = True, torch_threads: int | Literal["auto"] | None = "auto", matmul_precision: str | None = None,
    params: Mapping[str, Any] | None = None, sampling_device: str = "cpu"
) -> _BenchMARLSettings:
    """Resolve BenchMARL defaults and overrides without allocating a learner."""

    require_provider(provider)

    if provider != "benchmarl":
        raise ValueError(f"the {provider!r} provider does not supply training algorithms")

    if total_frames is None:
        raise ValueError("total_frames must be a positive integer")

    _validate_training_controls(total_frames=total_frames, device=device, verbose=verbose)
    _validate_training_controls(total_frames=None, device=sampling_device, verbose=True)

    if not isinstance(cuda_graphs, bool):
        raise TypeError("cuda_graphs must be a bool")

    if torch_threads not in (None, "auto") and (
        not isinstance(torch_threads, int) or isinstance(torch_threads, bool) or torch_threads <= 0
    ):
        raise ValueError("torch_threads must be a positive integer, 'auto', or None")

    if matmul_precision not in (None, "ieee", "tf32"):
        raise ValueError("matmul_precision must be 'ieee', 'tf32', or None")

    try:
        from benchmarl.experiment import ExperimentConfig
        from benchmarl.models import MlpConfig
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError("BenchMARL training is unavailable; install benchmax[training]") from error

    settings = dict(params or {})
    algorithm = settings.get("algorithm")
    experiment = settings.get("experiment")
    model = settings.get("model")
    unknown = sorted(set(settings) - {"algorithm", "experiment", "model"})
    if unknown:
        raise ValueError(f"unknown BenchMARL parameter groups: {unknown}; expected algorithm, experiment, or model")

    algorithm_class = algorithm_config_class(name)
    return _BenchMARLSettings(
        algorithm=_apply(algorithm_class.get_from_yaml(), algorithm),
        experiment=_apply(ExperimentConfig.get_from_yaml(), experiment), model=_apply(MlpConfig.get_from_yaml(), model),
        total_frames=total_frames, device=device, verbose=verbose, cuda_graphs=cuda_graphs, torch_threads=torch_threads,
        matmul_precision=matmul_precision, sampling_device=sampling_device,
    )


# Keep the entry point recorded in existing specifications and policy artifacts.
def build_training_function(
    *, name, provider="benchmarl", total_frames=100_000, device="auto", verbose=True, params=None, backend_params=None
):
    """Validate settings and return the constructor for a fresh learner."""
    options = _backend_options(backend_params, "torch", supported_backends=("torch",))
    settings = _build_settings(name=name, provider=provider, total_frames=total_frames, device=device, verbose=verbose,
                               params=params, **options)
    return partial(_BenchMARLAlgorithm, settings=settings)


def _benchmarl_settings(spec: TrainingSpec, *, game: Game | None = None) -> _BenchMARLSettings:
    """Resolve one registered algorithm and require the BenchMARL implementation."""

    if game is None:
        game = load_game(spec.game.name, **spec.game.overrides)

    overrides = spec.algorithm.overrides
    backend = (spec.algorithm.resolved or {}).get("backend")
    if backend not in (None, "auto"):
        overrides["backend"] = backend

    algorithm = load_algorithm(spec.algorithm.name, game=game, total_frames=spec.total_frames, **overrides)
    if algorithm._implementation.func is not _BenchMARLAlgorithm:
        raise TypeError(f"algorithm {spec.algorithm.name!r} is not backed by BenchMARL")

    return algorithm._implementation.keywords["settings"]


def _resolve_device(device: str) -> str:
    """Pick a concrete Torch device, honouring an explicit choice."""

    if device != "auto":
        return device

    import torch

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


@contextlib.contextmanager
def _training_output(verbose: bool):
    """Hide BenchMARL's progress output and known upstream deprecation noise."""
    logger = logging.getLogger("torchrl")
    level = logger.level
    logger.setLevel(logging.WARNING)
    try:
        with warnings.catch_warnings(), contextlib.ExitStack() as capture:
            if not verbose:
                capture.enter_context(contextlib.redirect_stdout(io.StringIO()))
                capture.enter_context(contextlib.redirect_stderr(io.StringIO()))
            warnings.filterwarnings("ignore", message="SyncDataCollector has been deprecated", category=DeprecationWarning)
            warnings.filterwarnings("ignore", message="size_average and reduce args will be deprecated", category=UserWarning)
            yield
    finally:
        logger.setLevel(level)


@contextlib.contextmanager
def _training_threads(device: str, threads: int | Literal["auto"] | None):
    """Scope Torch threads for small rollout and training networks on CPU or CUDA."""
    import torch

    device_type = torch.device(device).type
    # Leave CPU threading unchanged by default and use one thread for CUDA.
    if threads == "auto":
        threads = 1 if device_type == "cuda" else None

    previous = torch.get_num_threads()
    change = device_type in ("cpu", "cuda") and threads is not None and threads != previous
    if change:
        torch.set_num_threads(threads)

    try:
        yield
    finally:
        if change:
            torch.set_num_threads(previous)


@contextlib.contextmanager
def _training_matmul_precision(device: str, precision: str | None):
    """Opt into TF32 for CUDA matrix products, restoring the caller's setting."""
    import torch

    if torch.device(device).type != "cuda" or precision is None:
        yield
        return

    previous = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = precision

    try:
        yield
    finally:
        torch.backends.cuda.matmul.fp32_precision = previous


def _create_experiment(
    game: Game, settings: _BenchMARLSettings, *, seed: int, device: str, output_dir: str,
    response_player: Player | None = None, opponents: PolicyProfile | None = None,
    callbacks: list[Callback] | None = None, reset_horizon: int | None = None,
) -> Experiment:
    """Construct a fresh experiment; ``reset_horizon`` truncates training episodes of a continuing game."""

    from benchmarl.algorithms import IqlConfig
    from benchmarl.experiment import Experiment

    from benchmax.integrations.benchmarl.env import _BenchmaxTask
    from benchmax.integrations.benchmarl.ppo import (
        _BufferedPPOExperiment,
        _can_use_buffered_collector,
        _can_use_cuda_graphs,
        _PPOExperiment,
    )

    algorithm, experiment_config, model = copy.deepcopy((settings.algorithm, settings.experiment, settings.model))
    native = isinstance(game, BenchMARLTaskGame)
    sampling_device = device if settings.sampling_device == "auto" else settings.sampling_device
    if not native and sampling_device != "cpu":
        raise ValueError("non-CPU collection requires a native BenchMARL task")
    if native and response_player is not None:
        raise ValueError("native BenchMARL tasks do not support training against fixed opponents")
    experiment_config.sampling_device = sampling_device
    experiment_config.train_device = device
    experiment_config.buffer_device = device
    experiment_config.prefer_continuous_actions = False
    experiment_config.max_n_frames = settings.total_frames
    experiment_config.max_n_iters = None
    if not algorithm.on_policy():
        batch_frames = experiment_config.off_policy_collected_frames_per_batch
        num_envs = experiment_config.off_policy_n_envs_per_worker
        batch_frames = -(-batch_frames // num_envs) * num_envs
        collected_frames = -(-settings.total_frames // batch_frames) * batch_frames
        experiment_config.off_policy_memory_size = min(experiment_config.off_policy_memory_size, collected_frames)
    experiment_config.evaluation = False
    experiment_config.render = False
    experiment_config.loggers = []
    experiment_config.create_json = False
    experiment_config.checkpoint_interval = 0
    experiment_config.checkpoint_at_end = False
    experiment_config.save_folder = output_dir

    if response_player is not None:
        # Response training must optimize the same return as evaluation. Each
        # collector step remains one original game step, including opponent turns.
        experiment_config.gamma = 1.0 if game.discount is None else game.discount

    task = copy.deepcopy(game.benchmarl_task) if native else _BenchmaxTask(
        game, max_episode_steps=reset_horizon or game.max_episode_steps, use_state=algorithm.has_centralized_critic(),
        response_player=response_player, opponents=opponents,
    )
    if native and (not task.supports_discrete_actions() or not algorithm.supports_discrete_actions()):
        raise ValueError("native task and algorithm must both support categorical actions")
    experiment_class = Experiment

    if not native and type(algorithm) is IqlConfig:
        from benchmax.integrations.benchmarl.iql import _IqlConfig, _IQLExperiment

        algorithm = _IqlConfig(delay_value=algorithm.delay_value, loss_function=algorithm.loss_function)
        experiment_class = _IQLExperiment
    elif not native and settings.cuda_graphs and _can_use_cuda_graphs(algorithm, experiment_config, model):
        experiment_class = _PPOExperiment
    elif not native and _can_use_buffered_collector(algorithm, model):
        experiment_class = _BufferedPPOExperiment

    return experiment_class(
        task=task, algorithm_config=algorithm, model_config=model, seed=seed, config=experiment_config,
        callbacks=callbacks,
    )


def _load_state(module, state: Mapping[str, Any], description: str) -> None:
    """Copy matching weights in place; TensorDict parameters would otherwise broadcast mismatched shapes."""

    import torch

    expected = module.state_dict()
    mismatched = sorted(
        name for name, value in expected.items()
        if name not in state or isinstance(value, torch.Tensor) and state[name].shape != value.shape
    )
    if mismatched:
        raise ValueError(f"{description} does not match the response model: {mismatched}")

    module.load_state_dict({name: state[name] for name in expected})


def _load_initial_actor(experiment: Experiment, policy: PolicyProfile, player: Player) -> None:
    """Copy one player's trained actor weights into a fresh experiment."""

    from benchmax.integrations.benchmarl.env import _BenchMARLPolicyProfile, _group_name

    source = policy._batched_policy_profile
    if not isinstance(source, _BenchMARLPolicyProfile) or player not in source._slots:
        raise ValueError(f"the initial policy must be a trained BenchMARL policy for player {player}")

    # Trained profiles hold collection policies. Copy only the entries of the
    # loss policy, so exploration state such as an annealed epsilon starts fresh.
    target = experiment.algorithm.get_policy_for_loss(_group_name(player))
    group, _, _ = source._slots[player]
    _load_state(target, source._policies[group].state_dict(), f"player {player}: the initial policy")
    if not experiment.config.collect_with_grad:
        experiment.collector.update_policy_weights_()


def _load_initial_critic(experiment: Experiment, state: Mapping[str, Any], player: Player) -> None:
    """Copy a critic state dictionary into one player's PPO loss."""

    from benchmax.integrations.benchmarl.env import _group_name

    loss = experiment.losses[_group_name(player)]
    if not hasattr(loss, "critic_network"):
        raise ValueError(f"player {player}: {type(loss).__name__} has no PPO critic to initialize")

    with loss.critic_network_params.to_module(loss.critic_network):
        _load_state(loss.critic_network, state, f"player {player}: the initial critic")


def _policy_from_experiment(experiment: Experiment, game: Game) -> PolicyProfile:
    from benchmax.integrations.benchmarl.env import _BenchMARLPolicyProfile

    return PolicyProfile(_BenchMARLPolicyProfile(experiment, game))


class _BenchMARLAlgorithm(_FrameBudgetAlgorithm):
    """One collector batch and its optimizer updates, without restarting the experiment."""

    @classmethod
    def best_response(
        cls, game: Game, opponents: PolicyProfile, player: Player, *, seed: int,
        checkpoint_frames: tuple[int, ...] = (), settings,
        on_checkpoint: Callable[[PolicyProfile, int], None] | None = None,
        initial_policy: PolicyProfile | None = None, initial_critic: Mapping[str, Any] | None = None,
        reset_horizon: int | None = None,
    ) -> PolicyProfile:
        """Train one player, optionally observing frozen policies after completed updates.

        ``initial_policy`` supplies the player's starting actor and ``initial_critic``
        a PPO critic state dictionary; other state starts fresh. ``reset_horizon``
        truncates training episodes of a discounted continuing game.
        """
        return cls._train(
            game, settings=settings, seed=seed, response_player=player, opponents=opponents,
            checkpoint_frames=checkpoint_frames, on_checkpoint=on_checkpoint,
            initial_policy=initial_policy, initial_critic=initial_critic, reset_horizon=reset_horizon,
        )

    @staticmethod
    def _train(
        game: Game, *, settings, seed: int, response_player: Player | None = None, opponents: PolicyProfile | None = None,
        checkpoint_frames: tuple[int, ...] = (),
        on_checkpoint: Callable[[PolicyProfile, int], None] | None = None, **initialization,
    ) -> PolicyProfile:
        checkpoints = None
        if on_checkpoint is not None:
            from benchmax.integrations.benchmarl.env import _ResponseCheckpoints

            checkpoints = _ResponseCheckpoints(game, response_player, checkpoint_frames or (settings.total_frames,),
                                              on_checkpoint)

        with contextlib.ExitStack() as resources:
            experiment = _prepare_experiment(game, settings, seed=seed, resources=resources,
                                             response_player=response_player, opponents=opponents,
                                             callbacks=[checkpoints] if checkpoints is not None else None,
                                             **initialization)
            experiment.run()  # BenchMARL's runner owns experiment cleanup.
            if checkpoints is not None:
                # A final batch may have no completed transitions and therefore no optimizer hook.
                checkpoints._capture()

            if response_player is None:
                return _policy_from_experiment(experiment, game)

            if checkpoints is not None and checkpoints.latest is not None:
                return checkpoints.latest

            from benchmax.integrations.benchmarl.env import _BenchMARLPolicyProfile

            return PolicyProfile(_BenchMARLPolicyProfile(experiment, game, players=(response_player,)))

    def __init__(self, game: Game, *, seed: int, settings):
        import torch
        from benchmarl.utils import seed_everything

        super().__init__(game, seed=seed)
        with contextlib.ExitStack() as resources:
            self.experiment = experiment = _prepare_experiment(game, settings, seed=seed, resources=resources)
            resources.callback(experiment.close)
            seed_everything(derive_seed(seed, "training", "experiment"))
            torch.cuda.empty_cache()
            self.steps = experiment.config.get_max_n_iters(experiment.on_policy)
            batch = experiment.config.collected_frames_per_batch(experiment.on_policy)
            envs = experiment.config.n_envs_per_worker(experiment.on_policy)
            self.frames_per_update = -(-batch // envs) * envs
            if experiment.config.collect_with_grad:
                self.reset_batch = experiment.rollout_env.reset()
            else:
                self.iterator = iter(experiment.collector)
            self.resources = resources.pop_all()

    @property
    def frames(self) -> int:
        return self.experiment.total_frames

    def __call__(self):
        import torch
        from tensordict.nn import TensorDictSequential
        from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp

        experiment = self.experiment
        config = experiment.config
        if config.collect_with_grad:
            with set_exploration_type(ExplorationType.RANDOM):
                batch = experiment.rollout_env.rollout(
                    max_steps=self.frames_per_update // experiment.rollout_env.batch_size.numel(), policy=experiment.policy,
                    auto_cast_to_device=True, break_when_any_done=False, auto_reset=False, tensordict=self.reset_batch)
                self.reset_batch = step_mdp(batch[..., -1], reward_keys=experiment.rollout_env.reward_keys,
                                            action_keys=experiment.rollout_env.action_keys,
                                            done_keys=experiment.rollout_env.done_keys)
        else:
            batch = next(self.iterator)
        frames = batch.numel()
        experiment.total_frames += frames
        experiment.mean_return = experiment.logger.log_collection(
            batch, total_frames=experiment.total_frames, task=experiment.task, step=experiment.n_iters_performed)
        experiment._on_batch_collected(batch)
        batch = batch.detach()
        for group in experiment.train_group_map:
            group_batch = batch.exclude(*experiment._get_excluded_keys(group)).to(config.train_device)
            group_batch = experiment.algorithm.process_batch(group, group_batch)
            if not experiment.algorithm.has_rnn:
                group_batch = group_batch.reshape(-1)
            buffer = experiment.replay_buffers[group]
            buffer.extend(group_batch.to(buffer.storage.device))
            updates = []
            for _ in range(config.n_optimizer_steps(experiment.on_policy)):
                minibatches = -(-config.train_batch_size(experiment.on_policy) //
                                config.train_minibatch_size(experiment.on_policy))
                for _ in range(minibatches):
                    updates.append(experiment._optimizer_loop(group))
            training = torch.stack(updates)
            experiment.logger.log_training(group, training, step=experiment.n_iters_performed)
            experiment._on_train_end(training, group)
            policy = experiment.group_policies[group]
            exploration = policy[-1] if isinstance(policy, TensorDictSequential) else policy
            if hasattr(exploration, "step"):
                exploration.step(frames)
        if not config.collect_with_grad:
            experiment.collector.update_policy_weights_()
        experiment.n_iters_performed += 1
        experiment.logger.commit()

    def policy_snapshot(self):
        return _policy_from_experiment(self.experiment, self.game)

    def close(self):
        self.resources.close()
