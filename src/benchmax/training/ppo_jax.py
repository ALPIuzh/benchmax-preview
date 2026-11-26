"""JAX PPO with compiled learning and either native compiled or host environment collection."""

import math
from contextlib import ExitStack, closing
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from benchmax.arrays import masked_log_probs as log_probs
from benchmax.arrays import sample_categorical
from benchmax.core import Game
from benchmax.execution.artifacts.interface import _PolicyInterface
from benchmax.policy_jax import MLP, JAXPolicy
from benchmax.training._inputs import _encode_actor_inputs
from benchmax.training.algorithm import _FrameBudgetAlgorithm
from benchmax.training.ppo import PPOConfig, ppo_actor_loss
from benchmax.utils.backends.jax import select_rows


def inputs(step, players):
    """Stack actor inputs by player, with the same active flag as BenchMARL."""
    return _encode_actor_inputs(jnp.stack([step.observations[p] for p in players]),
                                jnp.stack([step.players_to_act[p] for p in players]),
                                jnp.stack([step.legal_action_masks[p] for p in players]))


def advantages(rewards, values, terminated, bootstrap, gamma, lmbda, *, next_values=None, done=None):
    """Compute GAE. Truncated rows bootstrap from the state before the reset, and the trace stops at every reset."""
    next_values = jnp.concatenate((values[1:], bootstrap[None])) if next_values is None else next_values
    done = terminated if done is None else done

    def backward(gae, transition):
        reward, value, next_value, terminal, boundary = transition
        delta = reward + gamma * (1 - terminal[None]) * next_value - value
        gae = delta + gamma * lmbda * (1 - boundary[None]) * gae
        return gae, gae

    _, result = jax.lax.scan(backward, jnp.zeros_like(bootstrap),
                             (rewards, values, next_values, terminated, done), reverse=True)
    return result, result + values


class PPO:
    """PPO with separate collection and learning stages; host games step outside JIT."""

    def __init__(self, config, game, *, centralized_critic=False, response_player=None, deterministic_opponents=False):
        config = PPOConfig() if config is None else config
        self.config = config
        self.game = game
        self.centralized_critic = centralized_critic
        if response_player is not None and response_player not in game.players:
            raise ValueError("response_player must be a game player")

        self.response_index = None if response_player is None else game.players.index(response_player)
        self.deterministic_opponents = deterministic_opponents
        shapes = {tuple(shape) for shape in game.observation_spaces.values()}
        action_counts = {len(actions) for actions in game.action_spaces.values()}
        if len(shapes) != 1 or len(action_counts) != 1:
            raise ValueError("JAX PPO requires equal observation shapes and action counts across players")
        self.players = len(game.players)
        self.actor = MLP(config.width, action_counts.pop())
        self.critic = MLP(config.width, 1)
        self.optimizer = optax.chain(optax.clip_by_global_norm(config.max_grad_norm), optax.adam(config.lr, eps=config.adam_eps))
        self.native = type(game).reset_native is not Game.reset_native
        self._env = None
        self.act = jax.jit(self._act)
        self.transition = jax.jit(self._transition)
        self.collect = jax.jit(self._collect) if self.native else self._collect_host
        self.prepare = jax.jit(self._prepare)
        self.learn = jax.jit(self._learn)
        self.update = jax.jit(self._update) if self.native else self._update

    def _initial_states(self, key):
        return self.game.reset_native(jax.random.split(key, self.config.envs))

    def _inputs(self, state):
        _, step = state
        return inputs(step, self.game.players)

    def _critic_inputs(self, state):
        if not self.centralized_critic:
            return self._inputs(state)[0]
        values = self.game.state_native(state[0]) if self.native else state[0]
        values = jnp.asarray(values, dtype=jnp.float32)
        values = values.reshape(self.config.envs, -1)
        return jnp.broadcast_to(values, (self.players, *values.shape))

    def initialize(self, seed):
        key, env_key, actor_key, critic_key = jax.random.split(jax.random.key(seed), 4)
        if self.native:
            state = self._initial_states(env_key)
        else:
            self.close()
            self._env = self.game.new_env(self.config.envs)
            self._elapsed = np.zeros(self.config.envs, dtype=int)
            state = self._host_state(self._env.reset(seed=seed))
        observation, _ = self._inputs(state)
        actor = jax.vmap(self.actor.init)(jax.random.split(actor_key, self.players), observation)
        critic = jax.vmap(self.critic.init)(jax.random.split(critic_key, self.players), self._critic_inputs(state))
        params = {"actor": actor, "critic": critic}
        optimizer = {name: jax.vmap(self.optimizer.init)(value) for name, value in params.items()}
        return params, optimizer, state, key

    def close(self):
        if self._env is not None:
            env, self._env = self._env, None
            env.close()

    def _act(self, params, state, key):
        observation, mask = self._inputs(state)
        critic_observation = self._critic_inputs(state)
        with jax.named_scope("policy_inference"):
            logp = log_probs(jax.vmap(self.actor.apply)(params["actor"], observation), mask)
            probabilities = jnp.exp(logp)
            actions = sample_categorical(probabilities, jax.random.uniform(key, logp.shape[:-1])).astype(jnp.int32)
            if self.deterministic_opponents and self.response_index is not None:
                greedy_actions = jnp.argmax(probabilities, axis=-1).astype(actions.dtype)
                actions = greedy_actions.at[self.response_index].set(actions[self.response_index])
            values = jax.vmap(self.critic.apply)(params["critic"], critic_observation)[..., 0]
        transition = {"observation": observation, "mask": mask, "action": actions, "value": values,
                      "log_prob": jnp.take_along_axis(logp, actions[..., None], -1)[..., 0]}
        if self.centralized_critic:
            transition["critic_observation"] = critic_observation
        return transition

    def _transition(self, params, transition, following):
        step = following[1]
        # Value truncated observations before resetting; never bootstrap a terminal state.
        truncated_value = jax.lax.cond(jnp.any(step.truncated),
            lambda: jax.vmap(self.critic.apply)(params["critic"], self._critic_inputs(following))[..., 0],
            lambda: jnp.zeros_like(transition["value"]))
        return transition | {"reward": jnp.stack([step.rewards[p] for p in self.game.players]),
                             "terminated": step.terminated, "done": step.terminated | step.truncated,
                             "truncated": step.truncated, "truncated_value": truncated_value}

    def _collect(self, params, state, key):
        def ply(carry, _):
            state, key = carry
            key, sample, chance, reset = jax.random.split(key, 4)
            transition = self._act(params, state, sample)
            with jax.named_scope("environment_step"):
                following = self.game.step_native(state[0], dict(zip(self.game.players, transition["action"])),
                                                  jax.random.split(chance, self.config.envs),
                                                  jnp.ones(self.config.envs, dtype=bool))
            transition = self._transition(params, transition, following)
            state = select_rows(transition["done"], self._initial_states(reset), following)
            return (state, key), transition

        with jax.named_scope("rollout"):
            (state, key), batch = jax.lax.scan(ply, (state, key), None, length=self.config.steps)
        return state, key, batch

    def _host_state(self, step):
        # Only numerical snapshots cross into JIT; the mutable environment stays on the host.
        step = jax.tree.map(jnp.asarray, replace(step, info={}))
        state = jnp.asarray(self._env.state(), dtype=jnp.float32) if self.centralized_critic else None
        return state, step

    def _collect_host(self, params, state, key):
        # This path is not compiled end to end: observations go to JAX and actions return to the CPU each step.
        batch = []
        for _ in range(self.config.steps):
            key, sample, _, _ = jax.random.split(key, 4)
            transition = self.act(params, state, sample)
            indices = np.asarray(jax.device_get(transition["action"]))
            actions = {p: np.asarray(self.game.action_spaces[p])[indices[i]] for i, p in enumerate(self.game.players)}
            step = self._env.step(actions)
            self._elapsed += 1
            if self.game.max_episode_steps is not None:
                step = replace(step, truncated=step.truncated | (
                    (self._elapsed >= self.game.max_episode_steps) & ~step.terminated))
            following = self._host_state(step)
            batch.append(self.transition(params, transition, following))
            done = step.terminated | step.truncated
            if done.any():
                self._elapsed[done] = 0
                state = self._host_state(self._env.reset(mask=done))
            else:
                state = following
        return state, key, jax.tree.map(lambda *rows: jnp.stack(rows), *batch)

    def _prepare(self, params, state, batch):
        config = self.config
        critic_observation = self._critic_inputs(state)
        bootstrap = jax.vmap(self.critic.apply)(params["critic"], critic_observation)[..., 0]
        with jax.named_scope("advantages"):
            next_values = jnp.concatenate((batch["value"][1:], bootstrap[None]))
            next_values = jnp.where(batch["truncated"][:, None], batch["truncated_value"], next_values)
            advantage, target = advantages(batch["reward"], batch["value"], batch["terminated"], bootstrap,
                                            config.gamma, config.lmbda, next_values=next_values, done=batch["done"])
        data = {k: batch[k] for k in ("observation", "mask", "action", "log_prob")}
        if self.centralized_critic:
            data["critic_observation"] = batch["critic_observation"]
        data.update(advantage=advantage, target=target)
        return jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1).reshape(self.players, -1, *x.shape[3:]), data)

    def _learn(self, params, optimizer, data, key):
        config = self.config

        def losses(params, batch):
            actor = ppo_actor_loss(self.actor.apply(params["actor"], batch["observation"]), batch["mask"], batch["action"],
                               batch["log_prob"], batch["advantage"], config.clip, config.entropy)
            critic = config.critic * jnp.mean((self.critic.apply(params["critic"], batch.get("critic_observation", batch["observation"]))[..., 0]
                                         - batch["target"]) ** 2)
            return actor + critic

        def minibatch(carry, indices):
            params, optimizer = carry
            batch = jax.tree.map(lambda x: x[:, indices], data)
            loss, grads = jax.vmap(jax.value_and_grad(losses))(params, batch)
            for name in params:
                updates, optimizer[name] = jax.vmap(self.optimizer.update)(grads[name], optimizer[name], params[name])
                params[name] = optax.apply_updates(params[name], updates)
            return (params, optimizer), loss

        def epoch(carry, key):
            indices = jax.random.permutation(key, config.envs * config.steps).reshape(-1, config.minibatch)
            return jax.lax.scan(minibatch, carry, indices)

        with jax.named_scope("optimization"):
            (params, optimizer), losses = jax.lax.scan(epoch, (params, optimizer), jax.random.split(key, config.epochs))
        return params, optimizer, losses.mean()

    def _update(self, runner):
        params, optimizer, state, key = runner
        state, key, batch = self.collect(params, state, key)
        data = self.prepare(params, state, batch)
        key, update_key = jax.random.split(key)
        original_params, original_optimizer = params, optimizer
        params, optimizer, loss = self.learn(params, optimizer, data, update_key)
        if self.response_index is not None:
            # Keep the opponent's parameters and optimizer state, and update only the responding player.
            def responding_rows(before, after):
                return before.at[self.response_index].set(after[self.response_index])

            params = jax.tree.map(responding_rows, original_params, params)
            optimizer = jax.tree.map(responding_rows, original_optimizer, optimizer)

        return (params, optimizer, state, key), loss


class _JAXPPOAlgorithm(_FrameBudgetAlgorithm):
    """PPO self-play or training of one player from the reference actors."""

    @classmethod
    def best_response(cls, game, opponents, player, *, seed, checkpoint_frames=(), on_checkpoint=None, **options):
        """Train one player against the reference actors, starting from ``initial_policy``'s actor or fresh weights."""
        pending = sorted(set(checkpoint_frames))
        learner = cls(game, seed=seed, opponents=opponents, response_player=player, **options)
        with closing(learner), jax.default_device(learner.device):
            for _ in range(learner.steps):
                learner()
                due = bool(pending and learner.frames >= pending[0])
                if on_checkpoint is not None and (due or learner.completed == learner.steps):
                    on_checkpoint(learner.policy_snapshot(), learner.frames)
                    pending = [threshold for threshold in pending if threshold > learner.frames]

            return learner.policy_snapshot()

    def __init__(self, game: Game, *, seed: int, config, centralized_critic, total_frames, device, verbose,
                 opponents=None, response_player=None, initial_policy=None, deterministic_opponents=False):
        super().__init__(game, seed=seed)
        self.verbose = verbose
        if response_player is not None:
            if not isinstance(opponents, JAXPolicy):
                raise TypeError("JAX response training requires a JAXPolicy reference; "
                                "otherwise supply response_profiles")
            if opponents.interface != _PolicyInterface.from_game(game):
                raise ValueError("reference policy interface does not match the response game")
            if initial_policy is not None and not (
                isinstance(initial_policy, JAXPolicy) and initial_policy.interface == opponents.interface
                and initial_policy.model.width == opponents.model.width
            ):
                raise ValueError("the initial policy must be a JAXPolicy with the reference's interface and width")

            config = replace(config, width=opponents.model.width, gamma=1.0 if game.discount is None else game.discount)

        platform, separator, index = device.replace("cuda", "gpu").partition(":")
        if platform not in {"auto", "cpu", "gpu", "tpu"} or (separator and not index.isdecimal()):
            raise ValueError("JAX device must be auto, cpu, cuda/gpu, or tpu, optionally followed by :INDEX")
        try:
            devices = jax.devices() if platform == "auto" else jax.devices(platform)
        except RuntimeError as error:
            raise ValueError(f"JAX device {device!r} is unavailable") from error
        selected = int(index) if index else 0
        if selected >= len(devices):
            raise ValueError(f"JAX device {device!r} is unavailable; found {len(devices)} {platform} devices")
        self.device = devices[selected]
        self.frames_per_update = config.envs * config.steps
        self.steps = math.ceil(total_frames / self.frames_per_update)
        self.completed, self.loss = 0, None

        with jax.default_device(self.device), ExitStack() as setup:
            self.ppo = PPO(config, game, centralized_critic=centralized_critic,
                           response_player=response_player, deterministic_opponents=deterministic_opponents)
            setup.callback(self.ppo.close)
            self.runner = self.ppo.initialize(seed)
            if response_player is not None:
                # Opponents act from their reference rows; only the response row is trained.
                params, optimizer, state, key = self.runner
                start = params["actor"] if initial_policy is None else initial_policy.params
                row = self.ppo.response_index
                actor = jax.tree.map(lambda reference, first: jnp.array(reference).at[row].set(first[row]),
                                     opponents.params, start)
                params = params | {"actor": actor}
                optimizer = optimizer | {"actor": jax.vmap(self.ppo.optimizer.init)(params["actor"])}
                self.runner = params, optimizer, state, key
            setup.pop_all()

    @property
    def frames(self) -> int:
        return self.completed * self.frames_per_update

    def __call__(self):
        with jax.default_device(self.device):
            self.runner, self.loss = self.ppo.update(self.runner)
        self.completed += 1
        if self.verbose:
            print(f"JAX PPO {self.completed}/{self.steps}: frames={self.completed * self.frames_per_update}, "
                  f"loss={float(self.loss):.6g}")

    def policy_snapshot(self):
        jax.block_until_ready(self.runner[0])
        if self.loss is not None and not math.isfinite(float(self.loss)):
            raise FloatingPointError("JAX PPO produced a non-finite loss")

        return JAXPolicy(self.runner[0]["actor"], _PolicyInterface.from_game(self.game), self.ppo.config.width)

    def close(self):
        self.ppo.close()
