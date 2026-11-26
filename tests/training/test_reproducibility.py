"""A small CPU regression check, not a cross-platform reproducibility guarantee."""

import numpy as np
import pytest

from benchmax import load_game
from benchmax.training import train
from tests.training_helpers import tiny_training_params


def test_seed_cohort_statistics_are_stable_with_monitoring(tmp_path):
    pytest.importorskip("benchmarl")
    game = load_game("rock_paper_scissors")
    cohorts = []
    for monitored in (False, True):
        scores = []
        for seed in (7, 19, 31):
            options = {"evaluate_every": 1, "checkpoint_every": 1, "keep_checkpoints": 0,
                       "checkpoint_directory": tmp_path / str(seed)} if monitored else {}
            policy = train(game, "benchmarl.ippo", total_frames=8, seed=seed, device="cpu", verbose=False,
                           params=tiny_training_params(), backend_params={"torch": {"cuda_graphs": False}}, **options)
            scores.append(game.evaluate(policy)["exploitability"])
        cohorts.append((np.mean(scores), np.std(scores, ddof=1)))
    assert cohorts[1] == pytest.approx(cohorts[0], abs=1e-5)
