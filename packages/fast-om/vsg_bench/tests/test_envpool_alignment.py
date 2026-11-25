"""Synthetic artifact checks for alignment gates; circuit evidence is separate."""
import json
import numpy as np
from vsg_bench.specs import ScenarioSpec,TaskSpec
from vsg_bench.suite import Suite
from vsg_bench.envpool_alignment import align


def bundle(folder,spec,power_error=0.,action_error=0.):
    folder.mkdir(parents=True)
    (folder/'scenario.json').write_text(json.dumps(spec.to_dict()))
    (folder/'result.json').write_text(json.dumps(dict(controller='fixed',survived=True,recovered=True,
        event_log=[],abnormal_time_s=0.,frequency_ise_hz2_s=0.)))
    t=np.arange(5)*.01
    np.savez_compressed(folder/'signals.npz',time=t,frequency=np.full((5,2),60.),theta=np.zeros((5,2)),
        power=np.full((5,2),power_error),voltage=np.ones((5,33)),source_current_rms_a=np.zeros((5,2)),
        source_current_peak_a=np.zeros((5,2)),active_agents=np.ones((5,2),bool),fault_active=np.zeros(5,bool),
        control_source_indices=[1,2],applied_parameters=np.ones((4,2,2))+action_error)


def test_alignment_checks_power_and_actions_beyond_frequency(tmp_path):
    spec=ScenarioSpec('probe','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01))
    suite=Suite('probe','probe',(spec,))
    bundle(tmp_path/'reference'/'probe',spec)
    bundle(tmp_path/'power'/'probe',spec,power_error=.6)
    bundle(tmp_path/'action'/'probe',spec,action_error=.001)
    for name in ('power','action'):
        result=align(suite,tmp_path/'reference',tmp_path/name,tmp_path/(name+'_report'))
        assert not result['passed']
        assert result['cases'][0]['gate']['passed']
        assert result['cases'][0]['status']=='gate_failed'
    bundle(tmp_path/'same'/'probe',spec)
    assert align(suite,tmp_path/'reference',tmp_path/'same',tmp_path/'same_report')['passed']


def test_missing_artifact_is_invalid_not_a_pass(tmp_path):
    spec=ScenarioSpec('probe','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01))
    result=align(Suite('probe','probe',(spec,)),tmp_path/'reference',tmp_path/'missing',tmp_path/'report')
    assert result['complete'] and not result['passed'] and result['passed_cases']==0
    assert result['cases'][0]['status']=='invalid'
