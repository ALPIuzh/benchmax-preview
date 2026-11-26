"""PPO settings and clipped objective shared by the JAX and Torch implementations."""

import importlib.util
import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

from array_api_compat import array_namespace

from benchmax.arrays import masked_log_probs
from benchmax.training.algorithm import _backend_options, _validate_training_controls


@dataclass(frozen=True)
class PPOConfig:
    """Settings shared by the JAX and Torch PPO implementations."""

    envs: int = 256
    steps: int = 32
    width: int = 128
    minibatch: int = 2048
    epochs: int = 2
    lr: float = 3e-4
    gamma: float = .99
    lmbda: float = .95
    clip: float = .2
    entropy: float = .01
    critic: float = .5
    max_grad_norm: float = .5
    adam_eps: float = 1e-5

    def __post_init__(self):
        for name in ("envs", "steps", "width", "minibatch", "epochs"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("lr", "gamma", "lmbda", "clip", "entropy", "critic", "max_grad_norm", "adam_eps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite nonnegative number")
        if self.gamma > 1 or self.lmbda > 1 or self.clip >= 1:
            raise ValueError("gamma and lmbda must be at most one, and clip must be less than one")
        if min(self.lr, self.max_grad_norm, self.adam_eps) <= 0:
            raise ValueError("lr, max_grad_norm, and adam_eps must be positive")
        if self.envs * self.steps % self.minibatch:
            raise ValueError("rollout size must be divisible by minibatch size")


def ppo_actor_loss(logits, mask, action, old_log_prob, advantage, clip, entropy):
    """Clipped actor loss with entropy regularization for NumPy, Torch or JAX arrays."""
    xp = array_namespace(logits, mask, action, old_log_prob, advantage)
    logp = masked_log_probs(logits, mask)
    taken = xp.take_along_axis(logp, action[..., None], axis=-1)[..., 0]
    ratio = xp.exp(taken - old_log_prob)
    clipped = xp.clip(ratio, 1 - clip, 1 + clip)
    gain, clipped_gain = ratio * advantage, clipped * advantage
    # On ties, use the unclipped term, as TorchRL and the fused kernel do.
    objective = -xp.mean(xp.where(gain <= clipped_gain, gain, clipped_gain))
    entropy_value = -xp.mean(xp.sum(xp.exp(logp) * logp, axis=-1))
    entropy_loss = -entropy * entropy_value
    return objective + entropy_loss


def availability_error(config: Mapping[str, object]) -> str | None:
    """Check PPO's selectable backends without importing their runtimes."""
    requirements = {"jax": ("jax", "flax", "optax"), "torch": ("torch", "torchrl", "benchmarl")}
    backend = config.get("backend", "auto")
    candidates = tuple(requirements) if backend == "auto" else (backend,)
    if any(candidate not in requirements for candidate in candidates):
        return f"Unknown PPO backend: {backend!r}"

    if any(all(importlib.util.find_spec(module) is not None for module in requirements[candidate])
           for candidate in candidates):
        return None

    extras = " or ".join(f"benchmax[{'training' if item == 'torch' else item}]" for item in candidates)
    return f"No installed {backend} PPO backend; install {extras}."


def _load_ppo(
    *, centralized_critic=False, backend="auto", params=None, total_frames=1048576, device="auto", verbose=True,
    backend_params=None
):
    """Validate PPO options and bind them to the selected learner constructor."""
    if backend not in {"jax", "torch"}:
        raise ValueError("PPO backend must be jax or torch; use load_algorithm(..., game=...) to resolve auto")

    if not isinstance(centralized_critic, bool):
        raise TypeError("centralized_critic must be a boolean")

    _validate_training_controls(total_frames=total_frames, device=device, verbose=verbose)
    if total_frames is None:
        raise ValueError("total_frames must be a positive integer")

    options = _backend_options(backend_params, backend, supported_backends=("jax", "torch"))
    params = {} if params is None else params
    config = None if {"experiment", "algorithm", "model"} & params.keys() else PPOConfig(**params)
    if backend == "torch":
        from benchmax.integrations.benchmarl.training import build_training_function

        return build_training_function(
            name="mappo" if centralized_critic else "ippo", total_frames=total_frames,
            device=device, verbose=verbose, backend_params={"torch": options},
            params=params if config is None else {
                "experiment": {"lr": config.lr, "adam_eps": config.adam_eps, "gamma": config.gamma,
                               "clip_grad_norm": True, "clip_grad_val": config.max_grad_norm,
                               "on_policy_n_envs_per_worker": config.envs,
                               "on_policy_collected_frames_per_batch": config.envs * config.steps,
                               "on_policy_minibatch_size": config.minibatch, "on_policy_n_minibatch_iters": config.epochs},
                "algorithm": {"clip_epsilon": config.clip, "entropy_coef": config.entropy,
                              "critic_coef": config.critic, "lmbda": config.lmbda},
                "model": {"num_cells": [config.width, config.width]},
            })

    if config is None:
        raise ValueError("JAX PPO requires shared PPO settings, not nested BenchMARL parameter groups")

    if options:
        raise ValueError(f"unknown JAX backend params: {sorted(options)}")

    try:
        from benchmax.training.ppo_jax import _JAXPPOAlgorithm
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError("JAX PPO is unavailable; install benchmax[jax]") from error

    return partial(_JAXPPOAlgorithm, config=config, centralized_critic=centralized_critic,
                   total_frames=total_frames, device=device, verbose=verbose)


# Preserve the target recorded in existing training specifications and policy artifacts.
PPOTrainingFunction = _load_ppo
