---
hide-toc: true
---

# BenchMAX

```{container} benchmax-subtitle
Exploitability benchmark for multi-agent reinforcement learning.
```

```{container} benchmax-preview
**Early Preview — Official Release Planned for January 2027**
```

BenchMAX is a library for benchmarking reinforcement learning algorithms across multi-agent games, with a focus on the exploitability of the policies they learn.

**Core features:**

- A selection of games and training algorithms, with comparable baselines.
- Exact exploitability computation for selected games.
- Approximate exploitability estimation.
- Integrations with [OpenSpiel](https://github.com/google-deepmind/open_spiel), [BenchMARL](https://github.com/facebookresearch/BenchMARL), and [PGX](https://github.com/sotetsuk/pgx).
- Native JAX training for PGX games, with Torch training through BenchMARL.
- Pretrained expert policies.

Use BenchMAX to compare new algorithms against baselines and analyse training dynamics!

## Getting started

Begin with [installation](getting-started/installation.md), choose a [game and algorithm](getting-started/games-and-algorithms.md), or load a [pretrained expert](getting-started/expert-policies.md). [Your first evaluation](getting-started/quickstart.md) compares two simple strategies in Rock–Paper–Scissors.

## Example notebooks

Each notebook is a small study that teaches part of the library, with its code, results, and figures:

- [Train and evaluate a policy](notebooks/rock_paper_scissors.ipynb): load a game, train with CFR, and see why self-play returns hide exploitability.
- [Monitor training](notebooks/training_monitoring.ipynb): evaluate during training, keep checkpoints, log to an experiment tracker, and watch background jobs.
- [Bring your own game and algorithm](notebooks/custom_game_and_algorithm.ipynb): define a matrix game and train it with your own fictitious play.
- [Compare CFR and CFR+](notebooks/cfr-convergence.ipynb): measure how both approach equilibrium on Kuhn Poker.
- [Write a sampling-based trainer](notebooks/phantom_tic_tac_toe.ipynb): train Phantom Tic-Tac-Toe with outcome-sampling MCCFR and evaluate it exactly.
- [Choose an evaluation method](notebooks/evaluation_methods.ipynb): compare exact, approximate, and reference-opponent evaluation.
- [Learn from an expert](notebooks/imitation_learning.ipynb): clone an expert from demonstrations, then compare with MURMAIL and MAIL-WARM, which query it while learning.
- [Run on a Slurm cluster](notebooks/slurm_demo.ipynb): submit jobs to a Slurm target and collect their results.

## A minimal workflow

Load Kuhn Poker, train a policy profile with counterfactual regret minimization (CFR), and evaluate it:

```python
from benchmax import load_game
from benchmax.training import train

game = load_game("kuhn_poker")
policy = train(game, "cfr", iterations=1_000, seed=7)
metrics = game.evaluate(policy)

print(f"Exploitability: {metrics['exploitability']:.4f}")
```

To evaluate an existing model, pass your own [batched policy callable](getting-started/quickstart.md#the-policy-interface) to `game.evaluate()`. The [training API](reference/training.md) explains the bundled algorithms and how to use a custom trainer.

## Documentation

- [API reference](reference/index.md): concepts and module interfaces.
- [Training](reference/training.md): bundled algorithms and custom trainers.
- [Evaluation](reference/evaluation.md): approximate best responses and PGX evaluation.
- [Configuration](reference/config.md): registered names, parameters, and overrides.
- [CLI](getting-started/cli.md): inspect, train, and manage experiments.

## About

BenchMAX is developed at the [ALPI Lab](https://sites.google.com/view/alpi-lab/home), University of Zurich. It is an early preview, so interfaces may still change before the official release. Questions and bug reports are welcome on [GitHub]({{ repository_url }}).

## Citing BenchMAX

If you use BenchMAX in your research, please cite it as below. The entry comes from [`CITATION.cff`]({{ repository_url }}/blob/main/CITATION.cff), which also provides GitHub's "Cite this repository" button.

```bibtex
{{ citation_bibtex }}
```

## Updates

### November 2026

- Train IPPO and MAPPO on PGX games with the [native JAX backend](getting-started/games-and-algorithms.md#native-jax-training) and [estimate policy exploitability](reference/evaluation.md#pgx-evaluation).
- [Monitor training](reference/training.md#monitoring-during-training) with periodic evaluations and a callback that receives metrics and policy snapshots.
- Load [BenchMARL tasks](reference/training.md#benchmarl-tasks) by name, for example `load_game("benchmarl.vmas.navigation")`.
- Initialize an [approximate best response](reference/evaluation.md#approximate-best-responses) from a trained policy.
- Load a pretrained IPPO expert for Liar's Dice or train with tuned IPPO and MAPPO presets.
- Follow new [example notebooks](#example-notebooks) on monitoring, custom games and algorithms, sampling-based training, evaluation methods, and Slurm.

### October 2026

[Initial preview release](https://github.com/ALPIuzh/benchmax-preview/tree/0d968bed7867e773bc87f6b337ae790252164f76).

```{toctree}
:hidden:
:caption: Start here

Home <self>
getting-started/installation
getting-started/games-and-algorithms
getting-started/expert-policies
getting-started/quickstart
getting-started/cli
```

```{toctree}
:hidden:
:caption: Example notebooks

notebooks/rock_paper_scissors
notebooks/training_monitoring
notebooks/custom_game_and_algorithm
notebooks/cfr-convergence
notebooks/phantom_tic_tac_toe
notebooks/evaluation_methods
notebooks/imitation_learning
notebooks/slurm_demo
```

```{toctree}
:hidden:
:caption: API reference
:maxdepth: 2
:titlesonly:

Overview <reference/index>
reference/core
reference/games
reference/policy
reference/experts
reference/training
reference/evaluation
reference/execution
reference/storage
reference/references
reference/utilities
```
