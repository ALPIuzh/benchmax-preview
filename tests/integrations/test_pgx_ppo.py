"""Compare JAX PPO numerics with PyTorch/TorchRL, then time the compiled version."""

import numpy as np
import pytest

pytest.importorskip("pgx")
pytest.importorskip("flax")
pytest.importorskip("optax")
import jax
import jax.numpy as jnp

from benchmax import load_game
from benchmax.training.ppo import PPOConfig
from benchmax.training.ppo import ppo_actor_loss as actor_loss
from benchmax.training.ppo_jax import PPO, advantages


def test_masked_ppo_loss_and_gradients_match_torch():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    logits = rng.normal(size=(8, 7)).astype(np.float32)
    mask = rng.random((8, 7)) > .4
    mask[:, 0] = True
    mask[0, 1:] = False  # inactive seat's dummy action
    actions = np.array([np.flatnonzero(m)[-1] for m in mask], dtype=np.int32)
    old = rng.uniform(-3, 0, 8).astype(np.float32)
    adv = rng.normal(size=8).astype(np.float32)
    value, grad = jax.value_and_grad(actor_loss)(jnp.array(logits), jnp.array(mask), jnp.array(actions),
                                               jnp.array(old), jnp.array(adv), .2, .01)
    x = torch.tensor(logits, requires_grad=True)
    dist = torch.distributions.Categorical(logits=x.masked_fill(~torch.tensor(mask), -1e9))
    ratio = (dist.log_prob(torch.tensor(actions)) - torch.tensor(old)).exp()
    loss = -torch.minimum(ratio * torch.tensor(adv), ratio.clamp(.8, 1.2) * torch.tensor(adv)).mean()
    loss -= .01 * dist.entropy().mean()
    loss.backward()
    np.testing.assert_allclose(value, loss.detach(), atol=1e-6)
    np.testing.assert_allclose(grad, x.grad, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(grad)[0], 0)


def test_gae_matches_torchrl_including_terminal_and_rollout_boundaries():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    from torchrl.objectives.value.functional import generalized_advantage_estimate

    rng = np.random.default_rng(1)
    reward, value = [rng.normal(size=(7, 2, 3)).astype(np.float32) for _ in range(2)]
    bootstrap = rng.normal(size=(2, 3)).astype(np.float32)
    done = np.zeros((7, 3), dtype=bool)
    done[2, 0] = done[6, 1] = True
    actual, target = advantages(reward, value, done, bootstrap, .99, .95)
    def tensor(a):
        return torch.tensor(a.transpose(1, 2, 0)[..., None].copy())
    next_value = np.concatenate((value[1:], bootstrap[None]))
    terminal = np.broadcast_to(done[:, None], value.shape)
    expected, expected_target = generalized_advantage_estimate(
        .99, .95, tensor(value), tensor(next_value), tensor(reward), tensor(terminal), terminated=tensor(terminal))
    np.testing.assert_allclose(tensor(np.asarray(actual)), expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(tensor(np.asarray(target)), expected_target, rtol=1e-5, atol=1e-6)


def test_full_and_decomposed_updates_match_and_change_parameters():
    learner = PPO(PPOConfig(envs=8, steps=8, width=8, minibatch=32), load_game("pgx.connect_four"))
    runner = learner.initialize(7)
    whole, loss = learner.update(runner)
    params, optimizer, state, key = runner
    state, key, batch = learner.collect(params, state, key)
    data = learner.prepare(params, state, batch)
    key, update_key = jax.random.split(key)
    params, optimizer, decomposed_loss = learner.learn(params, optimizer, data, update_key)
    for actual, expected in zip(jax.tree.leaves(whole[:2]), jax.tree.leaves((params, optimizer)), strict=True):
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
        assert np.isfinite(actual).all()
    np.testing.assert_allclose(loss, decomposed_loss, atol=1e-6)
    assert any(not np.array_equal(x, y) for x, y in zip(jax.tree.leaves(runner[0]), jax.tree.leaves(params), strict=True))
