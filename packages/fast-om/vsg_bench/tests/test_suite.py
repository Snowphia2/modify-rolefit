from pathlib import Path
import pytest

from vsg_bench.specs import ScenarioSpec
from vsg_bench.suite import Suite, summarize, tune_fixed, assert_disjoint


def test_fixed_tuning_rejects_test_data_before_creating_output(tmp_path):
    suite = Suite("test", "test", (ScenarioSpec("a", "GRID118-A54"),))
    with pytest.raises(ValueError, match="validation"):
        tune_fixed(suite, (1., 4.), tmp_path/"tuned")
    assert not (tmp_path/"tuned").exists()


def test_failures_are_not_deleted_from_restricted_time():
    base = dict(start_s=10., end_s=40., survived=True, abnormal_time_s=10., frequency_ise_hz2_s=1.)
    results = [dict(base, recovered=True, settled_time_s=2.),
               dict(base, recovered=False, settled_time_s=None)]
    report = summarize(results)
    assert report["recovered_rate"] == .5
    assert report["settled_success_mean_s"] == 2
    assert report["restricted_mean_time_s"] == 16


def test_relabeling_does_not_hide_train_test_overlap():
    from dataclasses import replace
    scenario = ScenarioSpec("train", "GRID118-A54")
    test = replace(scenario, scenario_id="test", integration_s=.0001, provenance="other")
    with pytest.raises(ValueError, match="overlap"):
        assert_disjoint((Suite("a", "train", (scenario,)), Suite("b", "test", (test,))))


def test_catalog_is_disjoint_and_uses_full_event_windows():
    from vsg_bench.catalog import grid118_suite
    suites = tuple(grid118_suite(s) for s in ("train", "validation", "test"))
    assert_disjoint(suites)
    assert len(suites[0].scenarios) > 8
    assert all(s.task.end_s == 45 for suite in suites for s in suite.scenarios)
    for suite in suites:
        for scenario in suite.scenarios:
            assert scenario.task.end_s-max(e.off_s or e.on_s for e in scenario.events) >= 30


def test_evaluation_relabeling_and_reordered_events_do_not_hide_electrical_overlap():
    from dataclasses import replace
    from vsg_bench.specs import EventSpec, TaskSpec
    events = (EventSpec('a', 'load_z', 8, 10, amplitude=10),
              EventSpec('b', 'load_z', 59, 15, amplitude=-10))
    spec = ScenarioSpec('train', 'GRID118-A54', events, TaskSpec(end_s=45))
    changed = replace(spec, scenario_id='test', task=TaskSpec(mode='rated_frequency', end_s=50),
                      events=tuple(replace(e, event_id='renamed_'+e.event_id, on_s=float(e.on_s), amplitude=float(e.amplitude))
                                   for e in reversed(events)))
    with pytest.raises(ValueError, match='overlap'):
        assert_disjoint((Suite('a', 'train', (spec,)), Suite('b', 'test', (changed,))))


def test_extended_catalog_covers_switching_compositions_and_full_windows():
    from vsg_bench.catalog import grid118_extended_suite, screen_lines118
    suites = tuple(grid118_extended_suite(s) for s in ('train', 'validation', 'test'))
    assert_disjoint(suites)
    assert [len(s.scenarios) for s in suites] == [21, 12, 21]
    for suite in suites:
        kinds = {e.kind for s in suite.scenarios for e in s.events}
        assert {'line_trip', 'source_trip'} <= kinds
        for s in suite.scenarios:
            assert s.task.end_s-max(e.off_s or e.on_s for e in s.events) >= 30
            if any(e.kind == 'source_trip' for e in s.events):
                assert s.integration_s == .0001
    assert all(r['operational_connected_components'] == 1 for r in screen_lines118((1,2,3,4,5)))


def test_suite_retains_invalid_cases_and_continues_other_scenarios(tmp_path, monkeypatch):
    from vsg_bench.controllers import FixedController
    from vsg_bench.specs import EventSpec
    from vsg_bench.suite import run_suite
    scenarios = (ScenarioSpec('invalid', 'GRID118-A54'),
                 ScenarioSpec('valid', 'GRID118-A54', (EventSpec('load','load_z',59,10,amplitude=10),)))
    called = []
    def fake_evaluate(spec, controller, output, checkpoint):
        called.append(spec.scenario_id)
        if spec.scenario_id == 'invalid':
            raise FloatingPointError('nonfinite electrical state')
        return dict(start_s=10.,end_s=40.,survived=True,recovered=False,settled_time_s=None,
                    abnormal_time_s=30.,frequency_ise_hz2_s=1.)
    monkeypatch.setattr('vsg_bench.suite.evaluate',fake_evaluate)
    summary = run_suite(Suite('mixed','validation',scenarios),FixedController(),tmp_path/'suite')
    assert called == ['invalid','valid']
    assert summary['requested_scenarios'] == 2
    assert summary['scenarios'] == 1
    assert summary['invalid_count'] == 1
    assert summary['execution_complete']
    assert summary['invalid_scenarios'][0]['type'] == 'FloatingPointError'
    assert summary['recovered_rate'] == 0.


def test_fixed_selection_cannot_publish_a_candidate_with_invalid_cases(tmp_path,monkeypatch):
    suite=Suite('validation','validation',(ScenarioSpec('a','GRID118-A54'),))
    def invalid_suite(*args,**kwargs):
        return dict(invalid_count=1,recovered_rate=None,survived_rate=None,
                    abnormal_mean_s=None,frequency_ise_mean_hz2_s=None)
    monkeypatch.setattr('vsg_bench.suite.run_suite',invalid_suite)
    with pytest.raises(ValueError,match='No fixed candidate'):
        tune_fixed(suite,(1.,4.),tmp_path/'selection')
    assert (tmp_path/'selection/selection_failure.json').exists()
    assert not (tmp_path/'selection/selected_fixed.json').exists()


def test_33_catalogs_keep_electrical_splits_disjoint_and_protocols_separate():
    from vsg_bench.catalog33 import grid33_suite
    for tie in (False,True):
        suites=tuple(grid33_suite(s,tie=tie) for s in ('train','validation','test'))
        assert_disjoint(suites)
        assert [len(s.scenarios) for s in suites]==[8,5,12]
        for suite in suites:
            for scenario in suite.scenarios:
                assert scenario.integration_s==.0001
                assert scenario.task.end_s-max(e.off_s or e.on_s for e in scenario.events)>=30
    sync=grid33_suite('train')
    rated=grid33_suite('train','rated_frequency')
    assert [s.split_digest for s in sync.scenarios]==[s.split_digest for s in rated.scenarios]
    assert all(s.task.rated_error_hz==.05 for s in rated.scenarios)


def test_adaptive_tuning_rejects_test_split_and_uses_validation_candidates(tmp_path,monkeypatch):
    from vsg_bench.controllers import AdaptiveBenchController
    from vsg_bench.suite import tune_adaptive
    from dataclasses import replace
    test=Suite('test','test',(ScenarioSpec('s','GRID118-A54'),))
    with pytest.raises(ValueError,match='validation'):
        tune_adaptive(test,(AdaptiveBenchController(),),tmp_path/'bad')
    assert not (tmp_path/'bad').exists()
    def fake(suite,c,path):
        return dict(invalid_count=0,recovered_rate=1.,survived_rate=1.,
                    abnormal_mean_s=c.filter_tau_s,frequency_ise_mean_hz2_s=1.)
    monkeypatch.setattr('vsg_bench.suite.run_suite',fake)
    result=tune_adaptive(Suite('v','validation',test.scenarios),
                         (AdaptiveBenchController(filter_tau_s=.1),AdaptiveBenchController(filter_tau_s=.02)),tmp_path/'good')
    assert result['controller']['filter_tau_s']==.02
    assert result['selection_split']=='validation'
