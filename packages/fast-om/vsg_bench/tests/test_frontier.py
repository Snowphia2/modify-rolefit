from vsg_bench.frontier import frontier_summary


def test_nonmonotonic_pass_is_not_reported_as_continuous_cct():
    result = frontier_summary([0., .1, .2, .3], [True, True, False, True])
    assert result["continuous_through_s"] == .1
    assert result["maximum_tested_pass_s"] == .3
    assert result["nonmonotonic"]
    assert not result["exact_CCT_claim"]


def test_upper_scan_pass_is_only_lower_bound():
    result = frontier_summary([0., .1, .2], [True, True, True])
    assert result["boundary_kind"] == "lower_bound"
    assert result["first_failure_s"] is None


def test_invalid_scan_keeps_other_durations_but_never_publishes_a_boundary(tmp_path,monkeypatch):
    import pytest
    from vsg_bench.frontier import scan
    from vsg_bench.specs import ScenarioSpec,EventSpec,TaskSpec
    spec=ScenarioSpec('fault','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',11,.2,.3),),TaskSpec(end_s=1,confirmation_s=.1))
    visited=[]
    def fake(s,controller,output,checkpoint,**kwargs):
        assert kwargs=={'electrical_backend':'envpool','envpool_threads':1}
        visited.append(s.scenario_id)
        fault=next(iter(s.events),None)
        if fault and abs(fault.off_s-fault.on_s-.1)<1e-8:raise FloatingPointError('invalid electrical state')
        return dict(survived=True,safety_pass=True,recovered=True,end_s=1.,event_log=[] if not fault else
                    [dict(event_id='fault',actual_open_s=[fault.off_s+.001]*3)])
    monkeypatch.setattr('vsg_bench.frontier.evaluate',fake)
    r=scan(spec,[0.,.1,.2],tmp_path/'scan')
    assert len(visited)==3 and r['invalid_count']==1
    assert r['boundary_kind']=='unqualified_invalid_cases'
    assert r['continuous_through_s'] is None
    assert r['scenarios'][1]['passed'] is None
    assert r['scenarios'][2]['actual_max_duration_s']==pytest.approx(.201)


def test_survival_frontier_does_not_accept_a_safety_failure(tmp_path,monkeypatch):
    from vsg_bench.frontier import scan
    from vsg_bench.specs import ScenarioSpec,EventSpec,TaskSpec
    spec=ScenarioSpec('fault','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',11,.2,.3),),TaskSpec(mode='survival',end_s=1,confirmation_s=.1))
    def fake(s,*args,**kwargs):
        fault=next(iter(s.events),None)
        return dict(survived=True,safety_pass=False,recovered=False,end_s=1.,event_log=[] if not fault else
                    [dict(event_id='fault',actual_open_s=[fault.off_s]*3)])
    monkeypatch.setattr('vsg_bench.frontier.evaluate',fake)
    r=scan(spec,[0.,.1],tmp_path/'scan')
    assert r['boundary_kind']=='zero_case_failed'
    assert not any(r['passed'] for r in r['scenarios'])
