"""Execution-contract tests; these do not qualify long-horizon grid accuracy."""
import numpy as np
import pytest
import torch
from vsg_bench.native_backend import native_backend
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


def scenarios():
    return tuple(ScenarioSpec(name,'GRID39-Y8',events,TaskSpec(end_s=.03,confirmation_s=.01),
        decision_s=.001,integration_s=.00000025,initialization='wind39_declared_pll_prepared')
        for name,events in [('steady',()),('w2exit',(EventSpec('exit','wind_trip',2,.02,unit='wind_index'),))])


def test_wind_exit_preserves_colocated_vsg_and_exact_scalar_continuation(tmp_path):
    b=native_backend(scenarios()[1],model_dir=tmp_path)
    try:
        b.reset()
        assert (b.n_agents,b.n_sources)==(8,10)
        for _ in range(19):b.advance(b.baseline[None])
        saved=b.electrical_snapshot();expected=b.advance(b.baseline[None])
        assert expected['wind_power'][0,1]==0 and not expected['wind_operating'][0,1]
        assert b.active_agents.all() and expected['active_agents'][0,3]
        assert expected['power'][0,3]!=0
        b.restore_snapshot(saved);actual=b.advance(b.baseline[None])
        for key in expected:np.testing.assert_array_equal(actual[key],expected[key])
        assert b.event_log()[0]['device']=='GFL_wind'
    finally:b.close()


def test_wind_multimodel_batch_replays_gfl_states_and_partial_reset(tmp_path):
    specs=scenarios();a=NativeGridBatch(specs,2,2,model_dir=tmp_path)
    b=NativeGridBatch(specs,2,2,model_dir=tmp_path)
    try:
        params=np.stack([v.baseline for v in a.views])
        for _ in range(19):a.advance(params)
        b.restore(a.snapshot())
        expected=a.advance(params);actual=b.advance(params)
        for x,y in zip(expected,actual,strict=True):
            for key in x:np.testing.assert_array_equal(x[key],y[key])
        assert actual[0]['wind_operating'].all()
        assert not actual[1]['wind_operating'][0,1]
        assert a.views[1].event_log()[0]['target']==2
        old=a.signals[1]['wind_state'].copy()
        a.reset(np.array([0]),np.array([1]))
        np.testing.assert_array_equal(a.signals[1]['wind_state'],old)
        assert a.signals[0]['wind_operating'].all()
    finally:a.close();b.close()


@pytest.mark.parametrize('method',['kang_ppo_adapted','yang_sac_adapted','mappo_stab'])
def test_wind_full_learner_continuation_across_device_exit(tmp_path,method):
    from vsg_bench.suite import Suite
    from vsg_bench.tests.test_mixed39_training import equal
    if method=='mappo_stab':
        from vsg_bench.train_mappo_batch import train
        options=dict(hidden_dim=8,information_mode='common_causal',deviation_window_s=.002)
    else:
        from vsg_bench.train_independent_batch import train
        options=dict(hidden=(8,),replay_capacity=64)
    source=Suite('wind_continuation_contract','train',scenarios())
    common=dict(seed=7,num_envs=2,num_threads=2,rollout_steps=4,batch=2,**options)
    train(source,method,44,tmp_path/'whole',**common)
    train(source,method,38,tmp_path/'first',preserve_rollout=method!='yang_sac_adapted',**common)
    train(source,method,6,tmp_path/'second',resume=tmp_path/'first/checkpoint.pt')
    whole=torch.load(tmp_path/'whole/checkpoint.pt',weights_only=True)
    resumed=torch.load(tmp_path/'second/checkpoint.pt',weights_only=True)
    assert whole['metadata']['n_agents']==8
    equal(whole['runner_state'],resumed['runner_state'])
    for key in ('learner_state','policy','optimizer'):
        if key in whole:equal(whole[key],resumed[key])
