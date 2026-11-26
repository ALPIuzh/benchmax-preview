# Evaluation

`game.evaluate(policy, evaluator={"name": "discounted_nash_gap", "method": "policy_iteration"})`
selects one configured evaluator and returns its metrics. For several evaluations, pass a dict of labels to
configurations using `evaluators=`; results are grouped by those labels. Each evaluator computes all its metrics
once. For example, save these options as JSON and pass them with `game.evaluate(policy, **options)`:

```json
{
  "evaluators": {
    "value_iteration": {"name": "discounted_nash_gap"},
    "policy_iteration": {"name": "discounted_nash_gap", "method": "policy_iteration"}
  },
  "max_workers": 1
}
```

Names and configurations also work for saved results and submitted jobs. With `submit=False`, mix these selections
with evaluator instances. For `game.evaluate()`, omit `output` when using instances.
`max_workers > 1` opts into concurrent threads; the game, policy and evaluators must support concurrent calls and
independent randomness. It does not allocate separate GPUs. Omit both selection arguments to use the game's default.
Set the game's default with `load_game("gridworld_3x3", evaluator=options["evaluators"])`. The same mapping can
contain evaluator instances for direct evaluation and training.
With `train(..., evaluate_every=100, training_callback=callback)`, the callback receives `(reference, metrics, labels)`:
`metrics` is flat for one evaluator or grouped by name for several. Training also accepts `evaluators=` and
`max_workers=` overrides; all selected evaluations run on the same `evaluate_every` schedule.

## Approximate best responses

`approximate_exploitability` trains one response per player against the other players' frozen policies
and measures each player's gain on shared test episodes. Every game reports `approximate_nash_conv`.
Two-player zero-sum games also report `approximate_exploitability`, and add `approximate_nash_gap` only with
`per_player_metrics=True`. Other games always report `approximate_nash_gap`. A small value
does not certify an equilibrium, because response training can miss exploitable behavior.

Responses start from random weights unless you choose a starting point:

```python
from benchmax import load_expert, load_game
from benchmax.evaluation import ApproximateExploitabilityEvaluator

game = load_game("kuhn_poker")
evaluator = ApproximateExploitabilityEvaluator(warm_start=True)  # start from the evaluated actors
result = game.evaluate(load_expert("kuhn_poker"), evaluator=evaluator)
```

`initial_policy=other` starts from another trained policy's actors, and `initial_critics={player: state}`
also restores BenchMARL PPO critics. A BenchMARL starting policy with a training record, from `train` or a
saved artifact, trains with that record's algorithm and settings instead of `algorithm` and `params`.
Optimizers start fresh, and `response_initialization` records `random`, `reference` or `initial_policy`.

Matrix games are scored from their payoffs and tabular games by their solver. `training_reset_horizon`
truncates training episodes of continuing tabular games, and `approximate_exploitability_br` is a larger
preset with 262,144 frames per player. `evaluate_experiment` evaluates a trained BenchMARL task such as VMAS
or PettingZoo, with one player per group.

## PGX evaluation

PGX games are evaluated with their own observations, actions and seat assignments, without
converting policies to OpenSpiel:

| Game type | Default evaluator | Metric |
| --- | --- | --- |
| Two-player zero-sum | `jax_approximate_exploitability` | `approximate_exploitability` |
| Single-player (2048 and MinAtar) | None | None |
| Sparrow Mahjong | None | None. Configure an evaluator yourself. |

For two-player games, JAX PPO trains a response for one player at a time while the other
player's actor stays fixed. Each restart starts from a fresh actor, or from the evaluated
policy's actor with `warm_start=True`, with a fresh critic and optimizer. Validation episodes pick the best checkpoint, or the evaluated policy
itself, and separate test episodes estimate its return. The approximate exploitability is the
average of the two response returns. Its standard error covers sampling only, not how far the
responses are from best responses, so a value of zero does not prove an equilibrium. No exact
`exploitability` metric is reported.

The JAX evaluator needs a {py:class}`JAXPolicy <benchmax.policy_jax.JAXPolicy>`. For other policies, pass `response_profiles` or choose
a response trainer that supports them. The `approximate_exploitability` evaluator trains
responses with BenchMARL and takes differently structured parameters. To lower the response
budget for a quick check:

```python
from benchmax import load_game
from benchmax.training import train
from benchmax.evaluation import ApproximateExploitabilityEvaluator

game = load_game("pgx.kuhn_poker")
policy = train(game, "ippo", total_frames=32768, seed=7, device="cpu")
evaluator = ApproximateExploitabilityEvaluator(
    algorithm="jax_ippo", total_frames=4096, episodes=128, validation_episodes=64,
)
metrics = game.evaluate(policy, evaluator=evaluator)
```

Single-player games have no exploitability evaluator. You can still train them, with the usual
warning that no evaluator is configured, and `game.evaluate(policy)` raises unless you pass an
evaluator. To look at returns, run a rollout:

```python
game = load_game("pgx.minatar-breakout")
policy = train(game, "ippo", total_frames=32768, seed=7, device="cpu")
returns, _ = game.rollout(policy, episodes=32, seed=17)
print(returns[:, 0].mean())
```

Rollouts stop at the game's time limit, so their returns can be partial. Approximate
exploitability needs complete episodes within `max_episode_steps` and raises an error on
truncation, so raise the game's limit if needed. Loading a game with `evaluator=None` gives the
same training warning. Exact exploitability needs an exact game model, because a simulator
cannot enumerate chance outcomes or give their probabilities.

```{eval-rst}
.. automodule:: benchmax.evaluation
   :members:
   :imported-members:
   :show-inheritance:
```
