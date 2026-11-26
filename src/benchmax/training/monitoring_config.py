"""Checkpoint schedules and retention settings."""

import math

from benchmax.evaluation._base import evaluator_configuration, validate_evaluations
from benchmax.execution.specs import EntrySpec


def _schedule(value):
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    if isinstance(value, (list, tuple)) and value and all(type(x) is int and x >= 0 for x in value):
        return sorted(set(value))
    raise ValueError("evaluation/checkpoint schedules must be positive intervals or explicit nonnegative positions")


def monitoring_config(*, checkpoint_every=None, evaluate_every=None, keep_checkpoints=1,
                      evaluator=None, evaluators=None, max_workers=1, training_callback=None, portable=True):
    every, evaluate = _schedule(checkpoint_every), _schedule(evaluate_every)
    keep = 0 if keep_checkpoints is None else keep_checkpoints
    if keep == math.inf:
        keep = "all"
    if keep != "all" and (type(keep) is not int or keep < 0):
        raise ValueError("keep_checkpoints must be None, a nonnegative integer, or infinity")
    validate_evaluations(evaluator, evaluators, max_workers, portable=portable)
    evaluator = evaluator_configuration(evaluator) or evaluator
    if evaluators is not None:
        evaluators = {name: evaluator_configuration(value) or value for name, value in evaluators.items()}
    if training_callback is not None and (not callable(training_callback) or every is None and evaluate is None):
        raise ValueError("training_callback must be callable and requires an evaluation or checkpoint schedule")

    if every is None and evaluate is None:
        if evaluator is not None or evaluators is not None or max_workers != 1 or keep_checkpoints != 1:
            raise ValueError("evaluator and checkpoint retention require an evaluation or checkpoint schedule")
        return None
    config = {"checkpoint_every": every, "evaluate_every": evaluate,
              "keep_checkpoints": keep, "evaluator": evaluator}
    if evaluators is not None:
        config["evaluators"] = evaluators
    if max_workers != 1:
        config["max_workers"] = max_workers
    return config


def validate_monitoring(document):
    if document is None:
        return
    allowed = {"checkpoint_every", "evaluate_every", "keep_checkpoints", "evaluator",
               "evaluation_game"}
    if not isinstance(document, dict) or set(document) - {"evaluators", "max_workers"} != allowed:
        raise ValueError("invalid training monitoring configuration")
    entry = EntrySpec.from_document(document["evaluation_game"], label="checkpoint game")
    args = {k: v for k, v in document.items() if k != "evaluation_game"}
    if monitoring_config(**args) is None:
        raise ValueError("monitoring requires a schedule")
    return entry
