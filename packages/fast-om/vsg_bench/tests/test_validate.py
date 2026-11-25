import json
import numpy as np
from dataclasses import replace
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.validate import compare


def make(root,spec,opened):
    root.mkdir()
    (root/'scenario.json').write_text(json.dumps(spec.to_dict()))
    t=np.arange(5)*.01;f=np.full((5,2),60.);theta=np.zeros_like(f)
    np.savez_compressed(root/'signals.npz',time=t,frequency=f,theta=theta)
    (root/'result.json').write_text(json.dumps(dict(controller='fixed',survived=True,recovered=True,
        event_log=[dict(event_id='fault',actual_open_s=opened)])))


def test_fault_timing_mismatch_fails_even_when_frequency_and_outcome_match(tmp_path):
    spec=ScenarioSpec('fault','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',11,.01,.02),),
                      TaskSpec(end_s=.04,confirmation_s=.01))
    make(tmp_path/'a',spec,[.0201,.0202,.0203])
    make(tmp_path/'b',spec,[.0201,.0202,.0213])
    r=compare(tmp_path/'a',tmp_path/'b',tmp_path/'report.json')
    assert r['max_frequency_error_hz']==0
    assert r['same_outcome']
    assert not r['actual_contact_gate_passed'] and not r['passed']


def test_unopened_phase_is_not_hidden_by_comparing_only_opened_phases(tmp_path):
    spec=ScenarioSpec('fault','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',11,.01,.02),),
                      TaskSpec(end_s=.04,confirmation_s=.01))
    make(tmp_path/'a',spec,[.0201,.0202,.0203])
    make(tmp_path/'b',spec,[.0201,-1,.0203])
    r=compare(tmp_path/'a',tmp_path/'b',tmp_path/'report.json')
    assert not r['passed']
