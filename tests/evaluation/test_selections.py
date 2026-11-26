import json
from threading import Barrier

import pytest

from benchmax import PolicyProfile, load_evaluator, load_game
from benchmax.evaluation import IncompatibleEvaluatorError, MatrixEvaluator
from benchmax.execution import LocalTarget
from benchmax.execution.artifacts.results import WorkloadResult
from benchmax.execution.specs import EvaluationSpec, SpecError, validate_workload_resolution
from benchmax.execution.targets.service import JobError
from benchmax.training import train


def uniform(player, observations, actions, mask):
    return mask.astype(float) / mask.sum(axis=-1, keepdims=True)


@pytest.mark.parametrize('workers', [1, 2])
def test_named_evaluations_preserve_all_metrics_and_call_once(workers):
    game = load_game('rock_paper_scissors')
    calls = []

    class Recording:
        def evaluate(self, actual_game, policy):
            assert actual_game is game
            calls.append(self)
            return MatrixEvaluator().evaluate(actual_game, policy)

    first, second = Recording(), Recording()
    result = game.evaluate(uniform, evaluators={'first': first, 'second': second}, max_workers=workers)
    assert list(result) == ['first', 'second']
    assert result['first'] == result['second'] == game.evaluate(uniform)
    assert calls.count(first) == calls.count(second) == 1


def test_parallel_evaluations_overlap():
    barrier = Barrier(2)

    class Waiting:
        def evaluate(self, game, policy):
            barrier.wait(timeout=5)
            return {'value': 1}

    game = load_game('rock_paper_scissors')
    assert game.evaluate(uniform, evaluators={'a': Waiting(), 'b': Waiting()}, max_workers=2) == {
        'a': {'value': 1}, 'b': {'value': 1}}


@pytest.mark.parametrize('workers', [1, 2])
def test_failure_preserves_exception_type_and_label(workers):
    class Refusing:
        def evaluate(self, game, policy):
            raise IncompatibleEvaluatorError('unsupported game')

    with pytest.raises(IncompatibleEvaluatorError, match='unsupported game') as caught:
        load_game('rock_paper_scissors').evaluate(uniform, evaluators={'exact': Refusing()}, max_workers=workers)
    assert caught.value.__notes__ == ["Evaluation 'exact' failed"]


@pytest.mark.parametrize('kwargs', [
    {'evaluators': {}}, {'evaluators': {'': 'matrix'}}, {'evaluators': {'a': None}},
    {'evaluators': {'a': object()}}, {'max_workers': True}, {'max_workers': 0},
    {'evaluator': 'matrix', 'evaluators': {'a': 'matrix'}},
    {'evaluator': {'method': 'policy_iteration'}},
    {'evaluator': {'name': 'matrix', '_target_': 'builtins.print'}},
])
def test_invalid_selections_fail_before_policy_is_called(kwargs):
    def forbidden(*args):
        pytest.fail('policy must not be queried')
    with pytest.raises((ValueError, TypeError)):
        load_game('rock_paper_scissors').evaluate(forbidden, **kwargs)


def test_parallel_reuse_of_mutable_object_is_rejected():
    evaluator = MatrixEvaluator()
    with pytest.raises(ValueError, match='distinct evaluator instances'):
        load_game('rock_paper_scissors').evaluate(uniform, evaluators={'a': evaluator, 'b': evaluator}, max_workers=2)


def test_loader_and_single_config_preserve_flat_results():
    game = load_game('gridworld_3x3')
    config = {'name': 'discounted_nash_gap', 'method': 'policy_iteration', 'tolerance': 1e-7}
    evaluator = load_evaluator(config['name'], method=config['method'], tolerance=config['tolerance'])
    assert evaluator.method == 'policy_iteration'
    assert game.evaluate(uniform, evaluator=config) == game.evaluate(uniform, evaluator=evaluator)
    assert 'nash_gap' in game.evaluate(uniform, evaluator=config)


@pytest.mark.parametrize('many', [False, True])
def test_json_config_durable_output_and_submitted_job(tmp_path, many):
    game = load_game('rock_paper_scissors', evaluator=None)
    policy = PolicyProfile.from_table({}, fallback='uniform')
    options = ({'evaluators': {'one': {'name': 'matrix'}, 'two': 'matrix'}, 'max_workers': 2}
               if many else {'evaluator': {'name': 'matrix'}})
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps(options))
    options = json.loads(path.read_text())
    expected = game.evaluate(policy, **options)
    output = tmp_path / 'result.json'
    assert game.evaluate(policy, output=output, **options) == expected
    result = WorkloadResult.from_document(json.loads(output.read_text()))
    spec = EvaluationSpec.from_document(json.loads(json.dumps(result.workload.to_document())))
    assert spec == result.workload
    validate_workload_resolution(spec)
    if many:
        assert [name for name, _ in spec.evaluators] == ['one', 'two']
        assert spec.max_workers == 2
        assert spec.game.resolved['evaluator'] is None
    else:
        assert 'evaluators' not in spec.to_document()
        assert spec.game.overrides['evaluator'] == {'name': 'matrix'}
    reference = policy.save(tmp_path / 'policy', game=game)
    target = LocalTarget(runs=str(tmp_path / 'runs'))
    job = game.evaluate(reference, submit=True, **options)
    assert job.run(target).result(timeout=30) == expected
    assert game.evaluator is None


def test_portable_objects_rejected_before_artifact_creation(tmp_path):
    game = load_game('rock_paper_scissors')
    with pytest.raises(ValueError, match='registered name'):
        game.evaluate(uniform, evaluators={'a': MatrixEvaluator()}, output=tmp_path / 'result.json')
    assert list(tmp_path.iterdir()) == []


def test_evaluator_configuration_drift_is_rejected(tmp_path):
    game = load_game('rock_paper_scissors')
    reference = PolicyProfile.from_table({}, fallback='uniform').save(tmp_path / 'policy', game=game)
    spec = EvaluationSpec.create(game='rock_paper_scissors', policy=reference,
                                 evaluators={'a': {'name': 'matrix'}})
    doc = spec.to_document()
    doc['evaluators']['a']['resolved']['unexpected'] = True
    with pytest.raises(SpecError, match='drifted'):
        validate_workload_resolution(EvaluationSpec.from_document(doc))


@pytest.mark.parametrize('submit', [False, True])
def test_game_config_can_supply_named_default_evaluations(tmp_path, submit):
    selections = {'one': {'name': 'matrix'}, 'two': 'matrix'}
    game = load_game('rock_paper_scissors', evaluator=selections)
    policy = PolicyProfile.from_table({}, fallback='uniform')
    expected = game.evaluate(policy, evaluators=selections)
    if submit:
        reference = policy.save(tmp_path / 'policy', game=game)
        actual = game.evaluate(reference, submit=True, max_workers=2).run(
            LocalTarget(runs=str(tmp_path / 'runs'))).result(timeout=30)
    else:
        actual = game.evaluate(policy, max_workers=2, output=tmp_path / 'result.json')
    assert actual == expected
    assert set(actual) == {'one', 'two'}
    assert 'exploitability' in game.evaluate(policy, evaluator={'name': 'matrix'})


def test_game_loader_accepts_named_instance_and_configuration(tmp_path):
    instance = MatrixEvaluator()
    game = load_game('rock_paper_scissors', evaluator={'local': instance, 'configured': {'name': 'matrix'}})

    assert game.evaluator['local'] is instance
    result = game.evaluate(uniform, max_workers=2)
    assert list(result) == ['local', 'configured']
    assert result['local'] == result['configured']

    with pytest.raises(JobError, match='submit=False'):
        game.evaluate(uniform, submit=True)
    with pytest.raises(JobError, match='omit output'):
        game.evaluate(uniform, output=tmp_path / 'result.json')

    policy = PolicyProfile.from_table({}, fallback='uniform')
    override = game.evaluate(policy, evaluators={'exact': 'matrix'}, output=tmp_path / 'result.json')
    assert override == {'exact': result['configured']}


@pytest.mark.parametrize('override', [False, True])
def test_training_monitoring_accepts_mixed_named_evaluators(tmp_path, override):
    class CustomEvaluator:
        def evaluate(self, game, policy):
            return {'custom_score': 7}

    selections = {'custom': CustomEvaluator(), 'exact': {'name': 'nash_conv'}}
    game = load_game('kuhn_poker', evaluator=None if override else selections)
    options = {'evaluators': selections} if override else {}
    rows = []
    train(game, 'cfr', iterations=1, seed=7, evaluate_every=[0, 1], checkpoint_directory=tmp_path,
          training_callback=lambda _, metrics, info: rows.append((info['step'], metrics)), **options)
    assert [step for step, _ in rows] == [0, 1]
    for _, metrics in rows:
        assert list(metrics) == ['custom', 'exact']
        assert metrics['custom'] == {'custom_score': 7}
        assert 'exploitability' in metrics['exact']

    with pytest.raises((JobError, ValueError), match='submit=False'):
        train(game, 'cfr', iterations=1, seed=7, evaluate_every=1, submit=True, **options)


def test_named_specs_are_detached_and_identity_tracks_settings(tmp_path):
    game = load_game('rock_paper_scissors')
    reference = PolicyProfile.from_table({}, fallback='uniform').save(tmp_path / 'policy', game=game)
    options = {'a': {'name': 'matrix'}}
    spec = EvaluationSpec.create(game='rock_paper_scissors', policy=reference, evaluators=options)
    options['a']['name'] = 'nash_conv'
    assert spec.evaluators[0][1].name == 'matrix'
    document = spec.to_document()
    document['max_workers'] = 2
    assert EvaluationSpec.from_document(document).digest != spec.digest
    document['evaluators']['a']['overrides']['_target_'] = 'builtins.print'
    with pytest.raises(SpecError, match='reserved configuration key'):
        EvaluationSpec.from_document(document)


@pytest.mark.parametrize('workers', [1, 2])
def test_invalid_later_selection_does_not_start_earlier_evaluation(workers):
    class Forbidden:
        def evaluate(self, *args):
            pytest.fail('evaluation must not start')

    with pytest.raises(ValueError, match='unknown evaluator'):
        load_game('rock_paper_scissors').evaluate(
            uniform, evaluators={'first': Forbidden(), 'second': {'name': 'not_registered'}}, max_workers=workers)
