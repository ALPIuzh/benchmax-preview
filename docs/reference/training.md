# Training

```{eval-rst}
.. automodule:: benchmax.training
   :members:
   :imported-members:
   :show-inheritance:

.. autofunction:: benchmax.training.train
```

`train_ippo`, `train_mappo` and `train_iql` are `train` with the algorithm already chosen.

## BenchMARL tasks

`load_game("benchmarl.vmas.navigation")` loads a task from BenchMARL's registry with its default configuration,
and `params={...}` overrides it. These games need `benchmax[training]` and the task's simulator.
`conf/game/benchmarl.yaml` names that dependency for known tasks so a missing install fails with a clear message.

To train on a `TaskClass` you built yourself, wrap it with `BenchMARLTaskGame.from_task`. It reads the task's
spaces and numbers players in group and agent order. Training then uses the task's own environments and collector,
including agents that share an actor.

```python
from benchmax.integrations.benchmarl import BenchMARLTaskGame
from benchmax.training import train_ippo

game = BenchMARLTaskGame.from_task(task)
policy = train_ippo(game, seed=7, device="cuda", backend_params={"torch": {"sampling_device": "auto"}})
```

Collection runs on CPU by default. `sampling_device="auto"` follows the training device, so use it only when the
task can simulate on that device. Tasks need flat observations and categorical actions, and each actor must act from
its own agent's observation. Training against fixed opponents is not supported.

`game.rollout(policy, episodes=8, seed=7)` steps one CPU environment per batch row and requires simultaneous moves.
An evaluator can use it, or the native simulator, to report task metrics through `training_callback`. The rollout
adapter for each environment family is set in `conf/benchmarl/rollout_adapters.yaml`. VMAS uses one that keeps a
separate random state per row and reports time limits as truncations. Other families use the plain TorchRL adapter.

## Torch execution settings

By default, CPU training preserves Torch's existing thread count and CUDA training uses one CPU thread.
To set the count explicitly, pass for example `backend_params={"torch": {"torch_threads": 4}}`.
The default `torch_threads="auto"` chooses this behavior after the training device is resolved.
Set `torch_threads` to `None` to leave the process setting unchanged on either device.
When training closes, Torch returns to the thread count it had before.

## Monitoring during training

The [Monitor training](../notebooks/training_monitoring.ipynb) notebook walks through these features. Pass
`training_callback` to `train` to receive evaluation results and policy snapshots while training runs. The
callback gets a `Reference[PolicyProfile]` (or `None` when a delayed consumer cannot access the policy), a dictionary of evaluation results
(`{}` when no evaluation was due), and a dictionary of progress metadata. Logging happens in the callback, so `train`
takes no logger settings.

```python
from benchmax import load_game
from benchmax.training import train

rows = []

def training_callback(policy_reference, evals, metadata):
    rows.append({**metadata, **evals})
    # or: wandb_run.log(evals, step=metadata["step"])

policy = train(
    load_game("kuhn_poker"), "cfr", iterations=100, seed=7,
    checkpoint_every=50, evaluate_every=10, keep_checkpoints=1,
    training_callback=training_callback,
)
```

All schedules count update steps: one call to the algorithm. An interval of 10 fires after updates 10, 20, and so on;
you can also pass explicit step positions, including 0. Callback metadata always includes `step`. Rollout algorithms
also report cumulative `frames`, independently of the scheduling.

The callback runs whenever either schedule is due, and only once when both are due at the same step. Evaluation runs
in memory and does not save a checkpoint. Immediate callbacks receive an in-memory reference to the same frozen policy
used by evaluation. It stays alive through the callback and any additional active pins, then expires automatically.
`reference.result()` returns the policy without serialization; `reference.save(path)` makes an independent saved copy.
The in-memory identity is process-local and cannot be restored from `to_document()`; save it before transferring it.
Submitted callbacks consume records outside the training process: an evaluation-only record has no transferable policy,
so its reference is `None`. A saved checkpoint also becomes unavailable after retention deletes it. An older checkpoint is never passed in place
of the current policy. Only the requested schedules trigger evaluation or checkpoint saving; there is no extra
end-of-training action. Include the final step explicitly in a schedule, or evaluate/save the returned policy yourself:

```python
metrics = game.evaluate(policy)
reference = policy.save("./final-policy")
```

Evaluation uses the same `game.evaluate` as after training, and `training_seconds` does not include monitoring time.
Pass an evaluator instance to `load_game()` to set the game's default. With `submit=False`, `train()` also accepts
an instance to override that default. To monitor several evaluations, pass a mapping of labels to evaluator instances
or registered selections as `evaluator=` in `load_game()` or `evaluators=` in `train()`. Checkpoint callbacks receive
metrics grouped by label. Submitted monitoring uses registered selections so workers can reconstruct the evaluators.

By default, `keep_checkpoints=1` retains the latest scheduled checkpoint. Retention only deletes intermediate policy
files; the final policy returned by training is unaffected. Metric records are always kept.

| `keep_checkpoints` | Behavior |
| --- | --- |
| `0` or `None` | Can be deleted once the callback returns |
| Positive integer N | Keep the last N snapshots, plus any that are pinned |
| `math.inf` | Keep each snapshot until `policy_reference.release()` is called |

With finite retention, you never need to call `release()`. `reference.save(path)` makes a permanent copy.
`game.evaluate(reference)` pins the reference for the whole evaluation and rejects one that was already deleted. A
submitted evaluation copies its input when the job is created, so the input stays valid while the job is queued. Pins
only coordinate BenchMAX's own cleanup and cannot stop other programs from deleting files. Remote pins are renewed
leases, so if a consumer disappears, its lease expires and the next retention pass can clean up.

### Submitted training

The callback runs in the process that submitted the job and reads checkpoint records from the target. It is not sent
with the training workload. To make sure every snapshot reaches the callback, use `keep_checkpoints=math.inf` and
release each snapshot after handling it:

```python
import math

from benchmax.execution import Job

def consume(policy_reference, evals, metadata):
    training_callback(policy_reference, evals, metadata)
    if policy_reference is not None:
        policy_reference.release()

job: Job = train(
    load_game("kuhn_poker"), "cfr", iterations=100, seed=7,
    checkpoint_every=50, evaluate_every=10, keep_checkpoints=math.inf,
    training_callback=consume, submit=True,
)
job.run("local")
policy = await job.result_async()
```

Every record reaches the callback, even after its snapshot was deleted, in which case the reference is `None`. Use
`math.inf` only when every saved snapshot must survive until it is handled. `job.training_records(after=cursor)` also
returns the metric records. A reopened job can resume delivery with `job.watch_training(callback, after=cursor)` or
`watch_training_async`. Logging and release are not atomic, so after an interruption a record may be delivered again.

`job.progress()` only reports the job's lifecycle and scheduler status. It does not yet report iteration or frame
counts while training runs.

### Custom algorithms and update callables

`train()` owns the loop. Each call performs one update and returns `None`: `learner()` for the constructed `Algorithm`,
or `update(game, seed=seed)` for a plain callable.
A custom algorithm subclasses `Algorithm`; no config object, registry entry, or build method is required.
Pass the class, not an instance. Its name defaults to its class name. Supply constructor keywords through
`params={...}`; `train()` unpacks that mapping into the constructor. Registered algorithms keep their existing
interpretation of `params` and other configuration overrides.

```python
from benchmax.training import Algorithm, train

class AdaptiveFTRL(Algorithm):
    def __init__(self, game, *, seed, eta=1.0):
        # Set up the learner, averaging and RNG from game, seed and eta.
        ...

    def __call__(self):
        # Sample one episode and update the learner and averaging.
        ...

    def policy_snapshot(self):
        # Return a frozen PolicyProfile, copying mutable arrays when needed.
        return self.policies.profile(self.learner, self.average)

policy = train(
    game, AdaptiveFTRL, steps=10_000, seed=7, params={"eta": 0.5},
    evaluate_every=100, checkpoint_every=1_000,
    training_callback=training_callback,
)
```

`train()` constructs a fresh learner once per run. `policy_snapshot()` supplies scheduled evaluation/checkpoint snapshots and the final returned policy.
After successful construction, optional `close()` runs on completion or failure. Constructors that acquire resources
must clean them up if construction fails. The default base constructor sets `self.game` and `self.seed`;
overrides can call `super().__init__(game, seed=seed)`. There is no separate initialization hook.

Plain update callables receive the configured game and resolved run seed:

```python
updates = []

def update(game, *, seed):
    updates.append(len(updates))  # Replace with one update of your own state.

result = train(game, update, steps=100, seed=7)
assert result is None
```

The same game and run seed are passed on every update. Plain callables own their initialization and persistent random
generators; the seed should not be used to reset the generator on every step. An algorithm without snapshots also returns `None`.
The previous full-run callable contract `(game, seed) -> policy` is replaced by this one-update contract.

`steps` counts algorithm updates. Named algorithms retain their existing default budgets (`iterations` for CFR,
`total_frames` for PPO); passing `steps` overrides the update count within a configured rollout budget. A PPO update
includes a rollout batch and optimizer work. Custom algorithms may expose a `frames` count;
no progress unit or step-size declaration is required.

Submitted jobs still need a registered algorithm so the target can reconstruct it. Registration is internal to
named built-ins and is optional for local custom algorithms.

Monitoring requires a class implementing `policy_snapshot()`. Saving snapshots needs a registered game and a supported
policy codec; evaluation-only callbacks can use an in-memory policy without a codec.
