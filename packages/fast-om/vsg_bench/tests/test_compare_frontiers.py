from dataclasses import replace
import json
import numpy as np
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.frontier import frontier_summary
from vsg_bench.compare_frontiers import compare_scans


def fixture(root,step,outcomes,checkpoint=None):
    root.mkdir()
    template=ScenarioSpec('frontier_fixture','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',11,.01,.02),),
        TaskSpec(mode='survival',end_s=.04,confirmation_s=.01),integration_s=step)
    rows=[]
    for index,(duration,passed) in enumerate(zip([0.,.01],outcomes)):
        folder=root/f'case{index}';folder.mkdir()
        s=replace(template,events=template.events if duration else ())
        t=np.arange(5)*.01;f=np.full((5,3),60.)
        np.savez_compressed(folder/'signals.npz',time=t,frequency=f,theta=np.zeros_like(f))
        result=dict(controller='fixture',checkpoint_sha256=checkpoint,survived=passed,recovered=passed,
            safety_pass=True,end_s=.04,event_log=[dict(event_id='fault',actual_open_s=[.02]*3)] if duration else [])
        (folder/'result.json').write_text(json.dumps(result));(folder/'scenario.json').write_text(json.dumps(s.to_dict()))
        rows.append(dict(status='scored',duration_command_s=duration,passed=passed,artifact=str(folder.resolve()),**result))
    report=dict(template=template.to_dict(),checkpoint_sha256=checkpoint,controller='fixture',
        outcome_field='survived_and_safety_and_cleared',scenarios=rows,**frontier_summary([0.,.01],outcomes))
    (root/'frontier.json').write_text(json.dumps(report))


def test_scan_convergence_is_not_native_cct_qualification(tmp_path):
    fixture(tmp_path/'c',.0001,[True,True]);fixture(tmp_path/'f',.000025,[True,True])
    r=compare_scans(tmp_path/'c',tmp_path/'f',tmp_path/'report')
    assert r['numerical_comparison_passed'] and not r['precision_sensitive']
    assert not r['numerical_qualification_complete'] and not r['exact_CCT_claim']


def test_scan_changed_outcome_is_precision_sensitive_and_both_boundaries_retained(tmp_path):
    fixture(tmp_path/'c',.0001,[True,True]);fixture(tmp_path/'f',.000025,[True,False])
    r=compare_scans(tmp_path/'c',tmp_path/'f',tmp_path/'report')
    assert r['precision_sensitive'] and not r['numerical_comparison_passed']
    assert r['coarse_boundary']['continuous_through_s']==.01
    assert r['fine_boundary']['continuous_through_s']==0.


def test_scan_frozen_weight_mismatch_rejects_before_output(tmp_path):
    fixture(tmp_path/'c',.0001,[True,True],'a');fixture(tmp_path/'f',.000025,[True,True],'b')
    with pytest.raises(ValueError,match='controller identity'):compare_scans(tmp_path/'c',tmp_path/'f',tmp_path/'report')
    assert not (tmp_path/'report').exists()
