"""Tests for registered JAX training, policy serialization and host transfers."""

import json
from contextlib import nullcontext
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("pgx")
pytest.importorskip("flax")
pytest.importorskip("optax")
import jax
import jax.numpy as jnp

from benchmax import Reference, load_game
from benchmax.execution.artifacts.policies import ArtifactError, validate_policy_artifact
from benchmax.games.matrix.game import _MatrixGameInstance
from benchmax.training import load_algorithm, train
from benchmax.training.ppo import PPOConfig
from benchmax.training.ppo_jax import PPO, advantages

PARAMS = {"envs": 4, "steps": 8, "width": 8, "minibatch": 16, "epochs": 1}


@pytest.fixture(scope="module", params=["ippo", "mappo"])
def trained(request, tmp_path_factory):
    game = load_game("pgx.kuhn_poker", max_episode_steps=8, evaluator=None)
    output = tmp_path_factory.mktemp(request.param) / "result.json"
    with pytest.warns(UserWarning, match="no evaluator"):
        policy = train(game, request.param, seed=7, total_frames=32, verbose=False, device="cpu",
                       params=PARAMS, output=output, backend_params={"torch": {"cuda_graphs": False}})
    return game, policy, request.param, output


def test_registered_training_policy_compiles_and_roundtrips(trained):
    game, policy, algorithm, output = trained
    automatic = load_algorithm(algorithm, game=game, params=PARAMS)
    explicit = load_algorithm(f"jax_{algorithm}", params=PARAMS)
    assert policy.backend == explicit.backend == "jax"
    assert automatic.backend == "jax"
    with pytest.warns(UserWarning, match="no evaluator"):
        job = train(game, automatic, seed=7, submit=True)
    recorded = job._prepare().algorithm
    assert "backend" not in recorded.overrides and recorded.resolved["backend"] == "auto"
    step = game.new_env(4).reset(seed=7)
    reference = Reference.from_path(output)
    validate_policy_artifact(str(reference.path))
    restored = Reference.from_path(reference.path).result()
    for player in game.players:
        rows = step.players_to_act[player]
        if not rows.any():
            continue
        obs = jnp.asarray(step.observations[player][rows])
        mask = jnp.asarray(step.legal_action_masks[player][rows])
        compiled = jax.jit(lambda o, m, p=player: policy.probabilities(p, o, game.action_spaces[p], m))
        compiled(obs, mask).block_until_ready()
        with jax.transfer_guard("disallow"):
            actual = compiled(obs, mask)
            actual.block_until_ready()
        expected = restored(player, obs, game.action_spaces[player], mask)
        assert isinstance(expected, jax.Array)
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        np.testing.assert_allclose(np.asarray(actual).sum(-1), 1, atol=1e-6)
    manifest = json.loads(reference.path.read_text())
    manifest["width"] += 1
    reference.path.write_text(json.dumps(manifest))
    with pytest.raises(ArtifactError, match="shape or dtype"):
        validate_policy_artifact(str(reference.path))


def test_compiled_update_keeps_arrays_native_and_respects_time_limits():
    game = load_game("pgx.tic_tac_toe", max_episode_steps=2)
    learner = PPO(PPOConfig(**PARAMS), game)
    runner = learner.initialize(31)
    learner.update(runner)[1].block_until_ready()
    with jax.transfer_guard("disallow"):
        updated, loss = learner.update(runner)
        jax.block_until_ready((updated, loss))
    _, _, batch = learner.collect(runner[0], runner[2], runner[3])
    assert np.asarray(batch["truncated"])[1::2].all()
    assert not np.asarray(batch["terminated"]).any()
    assert np.isfinite(float(loss))
    assert any(not np.array_equal(a, b) for a, b in zip(jax.tree.leaves(runner[0]), jax.tree.leaves(updated[0])))


def test_gae_bootstraps_truncation_and_never_crosses_reset():
    reward = jnp.array([[[1.]], [[100.]]])
    values = jnp.array([[[2.]], [[50.]]])
    terminal = jnp.array([[False], [True]])
    done = jnp.array([[True], [True]])
    advantage, target = advantages(reward, values, terminal, jnp.zeros((1, 1)), .9, .95,
                                    next_values=jnp.array([[[3.]], [[0.]]]), done=done)
    np.testing.assert_allclose(advantage[:, 0, 0], [1.7, 50.], atol=1e-6)
    np.testing.assert_allclose(target[:, 0, 0], [3.7, 100.], atol=1e-6)


@pytest.mark.parametrize("reset_fails", [False, True])
def test_jax_host_training_closes_environments(track_environments, monkeypatch, reset_fails):
    game = load_game("rock_paper_scissors")
    opened = track_environments(game)
    if reset_fails:
        monkeypatch.setattr(_MatrixGameInstance, "reset", Mock(side_effect=RuntimeError("reset failed")))

    outcome = pytest.raises(RuntimeError, match="reset failed") if reset_fails else nullcontext()
    with outcome:
        train(game, "jax_ippo", seed=7, device="cpu", verbose=False, total_frames=32, params=PARAMS)
    assert [env.close.call_count for env in opened] == [1]


def test_native_training_supports_single_player_image_observations():
    game = load_game("pgx.minatar-breakout")
    learner = PPO(PPOConfig(envs=2, steps=2, width=8, minibatch=4, epochs=1), game)
    _, loss = learner.update(learner.initialize(7))
    assert np.isfinite(float(loss))


@pytest.mark.parametrize("centralized", [False, True])
def test_host_rollout_matches_seeded_environment_and_bootstraps_before_reset(centralized):
    from benchmax.training.ppo_jax import inputs

    game = load_game("kuhn_poker", max_episode_steps=2)
    game.action_spaces = {p: (1, 0) for p in game.players}
    config = PPOConfig(**(PARAMS | {"steps": 4}))
    learner = PPO(config, game, centralized_critic=centralized)
    runner = learner.initialize(7)
    _, _, batch = learner.collect(runner[0], runner[2], runner[3])
    reference = game.new_env(config.envs)
    reference.reset(seed=7)
    elapsed = np.zeros(config.envs, dtype=int)
    for t in range(config.steps):
        actions = {p: np.asarray(game.action_spaces[p])[np.asarray(batch["action"][t, i])]
                   for i, p in enumerate(game.players)}
        step = reference.step(actions)
        elapsed += 1
        truncated = (elapsed == 2) & ~step.terminated
        done = truncated | step.terminated
        np.testing.assert_array_equal(batch["reward"][t], np.stack([step.rewards[p] for p in game.players]))
        np.testing.assert_array_equal(batch["terminated"][t], step.terminated)
        np.testing.assert_array_equal(batch["truncated"][t], truncated)
        if truncated.any():
            critic_input = inputs(step, game.players)[0]
            if centralized:
                critic_input = jnp.broadcast_to(jnp.asarray(reference.state(), dtype=jnp.float32),
                                                (len(game.players), *reference.state().shape))
            values = jax.vmap(learner.critic.apply)(runner[0]["critic"], critic_input)[..., 0]
            np.testing.assert_allclose(batch["truncated_value"][t][:, truncated], values[:, truncated], atol=1e-6)
        if done.any():
            elapsed[done] = 0
            reference.reset(mask=done)
    assert np.asarray(batch["terminated"]).any() and np.asarray(batch["truncated"]).any()


def test_callable_policy_compiles_without_host_transfers():
    from benchmax import PolicyProfile

    def probabilities(player, observations, action_space, legal_mask):
        weights = jnp.asarray(legal_mask, dtype=jnp.float32)
        return weights / weights.sum(axis=-1, keepdims=True)

    policy = PolicyProfile(probabilities)
    compiled = jax.jit(policy.probabilities, static_argnums=(0, 2))
    observations = jnp.zeros((2, 1))
    mask = jnp.array([[True, True, True], [True, False, True]])
    compiled(0, observations, (0, 1, 2), mask).block_until_ready()
    with jax.transfer_guard("disallow"):
        actual = compiled(0, observations, (0, 1, 2), mask)
        actual.block_until_ready()
    np.testing.assert_allclose(actual, [[1 / 3, 1 / 3, 1 / 3], [.5, 0, .5]], atol=1e-6)


def test_jax_policy_accepts_an_empty_batch(trained):
    game, policy, _, _ = trained
    observations = jnp.zeros((0, *game.observation_spaces[0]))
    mask = jnp.zeros((0, len(game.action_spaces[0])), dtype=bool)
    actual = policy(0, observations, game.action_spaces[0], mask)
    assert isinstance(actual, jax.Array) and actual.shape == mask.shape


def test_cli_filters_native_jax_algorithm_without_a_jax_provider(capsys):
    from benchmax import cli
    from benchmax.providers import PROVIDERS

    assert "jax" not in PROVIDERS
    assert cli.main(["algorithms", "--all", "--backend", "jax"]) == 0
    output = capsys.readouterr().out
    assert "jax_ippo" in output and "jax_mappo" in output and "benchmarl.mappo" not in output and "cfr" not in output


@pytest.mark.parametrize("name,backend,algorithm", [
    ("pgx.kuhn_poker", "torch", "ippo"), ("kuhn_poker", "auto", "ippo"),
    ("kuhn_poker", "jax", "mappo"), ("rock_paper_scissors", "jax", "ippo"),
])
def test_ppo_host_training_roundtrips(name, backend, algorithm, tmp_path):
    if backend != "jax":
        pytest.importorskip("torch")
        pytest.importorskip("benchmarl")
    game = load_game(name, evaluator=None)
    with pytest.warns(UserWarning, match="no evaluator"):
        policy = train(game, algorithm, backend=backend, seed=7, total_frames=64, verbose=False,
                       device="cpu", params=PARAMS)
    reference = policy.save(tmp_path / "policy")
    validate_policy_artifact(str(reference.path))
    restored = reference.result()
    step = game.new_env(4).reset(seed=7)
    for player in game.players:
        rows = step.players_to_act[player]
        if not rows.any():
            continue
        mask = step.legal_action_masks[player][rows]
        values = policy(player, step.observations[player][rows], game.action_spaces[player], mask)
        expected = restored(player, step.observations[player][rows], game.action_spaces[player], mask)
        np.testing.assert_allclose(values, expected, atol=1e-6)
        np.testing.assert_allclose(values.sum(-1), 1, atol=1e-6)
        assert not values[~mask].any()


@pytest.mark.parametrize("device", ["invalid", "cpu:", "cpu:-1", "cpu:999999"])
def test_training_rejects_invalid_or_unavailable_jax_devices(device):
    game = load_game("pgx.kuhn_poker", max_episode_steps=8)
    with pytest.raises(ValueError, match="JAX device"):
        train(game, "jax_ippo", seed=7, total_frames=32, verbose=False, device=device, params=PARAMS)
