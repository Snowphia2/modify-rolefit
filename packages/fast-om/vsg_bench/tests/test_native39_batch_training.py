from pathlib import Path
import numpy as np
import pytest
import torch
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.envpool39 import Native39Backend
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.suite import Suite


def source():
    task=TaskSpec(end_s=.04,confirmation_s=.01)
    return Suite('periodic39_training','train',(
        ScenarioSpec('39_steady','GRID39-A10',(),task,integration_s=.0001,initialization='periodic_original39'),
        ScenarioSpec('39_fault','GRID39-A10',(EventSpec('fault','three_phase_ground_fault',31,.01,.02),),
            task,integration_s=.0001,initialization='periodic_original39')))


def equal(left,right):
    if isinstance(left,torch.Tensor):assert torch.equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:equal(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        assert len(left)==len(right)
        for x,y in zip(left,right,strict=True):equal(x,y)
    else:assert left==right


def test_native39_multi_scenario_pool_local_reset_matches_independent_instances(tmp_path):
    scenarios=source().scenarios;pool=NativeGridBatch(scenarios,2,2,model_dir=tmp_path)
    singles=[Native39Backend(s,model_dir=tmp_path) for s in scenarios]
    try:
        for s in singles:s.reset()
        for step in range(4):
            if step==2:
                before=pool.snapshot();pool.reset([0],[1]);singles[0].close()
                singles[0]=Native39Backend(scenarios[1],model_dir=tmp_path);singles[0].reset()
                assert torch.equal(before['slots'][1],pool.snapshot()['slots'][1])
            values=np.stack([s.baseline*(1+step*.02) for s in singles])
            actual=pool.advance(values)
            for i,s in enumerate(singles):
                expected=s.advance(values[i:i+1])
                for key in actual[i]:np.testing.assert_array_equal(actual[i][key],expected[key])
    finally:
        pool.close()
        for s in singles:s.close()


@pytest.mark.parametrize('method',['kang_ppo_adapted','yang_sac_adapted','mappo_stab'])
def test_actual_periodic39_parallel_algorithms_exact_interrupted_continuation(tmp_path,method):
    if method=='mappo_stab':
        from vsg_bench.train_mappo_batch import train
        options=dict(hidden_dim=8,information_mode='common_causal',deviation_window_s=.02)
    else:
        from vsg_bench.train_independent_batch import train
        options=dict(hidden=(8,),replay_capacity=64)
    common=dict(seed=7,num_envs=2,num_threads=2,rollout_steps=4,batch=2,**options)
    train(source(),method,20,tmp_path/'whole',**common)
    train(source(),method,6,tmp_path/'first',preserve_rollout=method!='yang_sac_adapted',**common)
    train(source(),method,14,tmp_path/'second',resume=tmp_path/'first/checkpoint.pt')
    whole=torch.load(tmp_path/'whole/checkpoint.pt',weights_only=True);resumed=torch.load(tmp_path/'second/checkpoint.pt',weights_only=True)
    equal(whole['runner_state'],resumed['runner_state'])
    for key in ('learner_state','policy','optimizer'):
        if key in whole:equal(whole[key],resumed[key])
