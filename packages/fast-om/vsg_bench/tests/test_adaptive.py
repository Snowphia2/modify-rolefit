import numpy as np
import pytest
from vsg_bench.controllers import AdaptiveBenchController


def signal(t,f,live=None):
    x=dict(time=np.array([t]),frequency=np.array([f],float))
    if live is not None:x['active_agents']=np.array([live],bool)
    return x


def test_adaptive_sign_law_and_physical_time_filter_are_causal():
    c=AdaptiveBenchController()
    r=c.bind(np.ones((2,2)),1)
    np.testing.assert_array_equal(r.parameters(signal(0,[60,60])),np.ones((1,2,2)))
    alpha=-np.expm1(-.01/c.filter_tau_s)
    first=r.parameters(signal(.01,[60.1,59.9]))
    np.testing.assert_allclose(first[0,:,0],1+alpha*(4-1))
    np.testing.assert_allclose(first[0,:,1],1+alpha*(4-1))
    second=r.parameters(signal(.02,[60.05,59.95]))
    np.testing.assert_allclose(second[0,:,0],first[0,:,0]+alpha*(.25-first[0,:,0]))
    with pytest.raises(ValueError,match='increasing'):
        r.parameters(signal(.02,[60,60]))


def test_retired_control_returns_baseline_and_external_sensor_is_not_an_actuator():
    r=AdaptiveBenchController().bind(np.array([[.01,.02],[.03,.04]]),1)
    s=signal(0,[60,60,60]);s['control_indices']=np.array([1,2])
    r.parameters(s)
    s=signal(.01,[10,60.2,60.3],[True,False,True]);s['control_indices']=np.array([1,2])
    p=r.parameters(s)
    np.testing.assert_array_equal(p[0,0],[.01,.02])
    assert .03<p[0,1,0]<=.12
    assert .04<p[0,1,1]<=.16


def test_equilibrium_does_not_increase_parameters_on_roundoff():
    r=AdaptiveBenchController().bind(np.ones((1,2)),1)
    r.parameters(signal(0,[60.]))
    p=r.parameters(signal(.01,[60.+1e-10]))
    assert abs(p[0,0,0]-1)<1e-12
    assert abs(p[0,0,1]-1)<1e-8


def test_adaptive_frozen_execution_exports_real_parameter_history(tmp_path):
    from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
    from vsg_bench.evaluate import evaluate
    spec=ScenarioSpec('adaptive_test','GRID33-K2',(EventSpec('load','load_z',11,.01,amplitude=5),),
                      TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    result=evaluate(spec,AdaptiveBenchController(),tmp_path/'run')
    assert result['controller']['method']=='ADAPTIVE_BENCH_SIGN_ROCOF'
    assert (tmp_path/'run/method_manifest.json').is_file()
    with np.load(tmp_path/'run/signals.npz') as data:
        assert data['applied_parameters'].shape==(4,2,2)
        assert np.abs(np.diff(data['applied_parameters'],axis=0)).max()>0


def test_selection_loader_accepts_only_eligible_validation_candidate_on_matching_map(tmp_path):
    import json
    from vsg_bench.controllers import load_selected_controller
    path=tmp_path/'selected.json'
    config=vars(AdaptiveBenchController())
    record=dict(selection_split='validation',map_id='GRID33-K2',method=config['method'],
                controller=config,candidates=[dict(controller=config,eligible=True)])
    path.write_text(json.dumps(record))
    assert isinstance(load_selected_controller(path,'GRID33-K2'),AdaptiveBenchController)
    with pytest.raises(ValueError,match='matching map'):
        load_selected_controller(path,'GRID118-A54')
    record['candidates'][0]['eligible']=False
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='eligible'):
        load_selected_controller(path,'GRID33-K2')
    record['selection_split']='test'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError,match='validation'):
        load_selected_controller(path,'GRID33-K2')
