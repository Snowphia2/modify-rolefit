"""Same native trajectories must produce the same learner after segmented runs."""
from pathlib import Path
import numpy as np
import torch
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.envpool_backend import ROOT
from vsg_bench.train import train as independent
from vsg_bench.train_mappo import train as mappo


def same(left,right):
    if isinstance(left,torch.Tensor): assert torch.equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:same(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        assert len(left)==len(right)
        for a,b in zip(left,right,strict=True):same(a,b)
    elif isinstance(left,np.ndarray):np.testing.assert_array_equal(left,right)
    else:assert left==right


@pytest.mark.parametrize('method',['kang_ppo_adapted','yang_sac_adapted','mappo_stab'])
def test_native_training_exact_resume(tmp_path,method):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    spec=ScenarioSpec('train_native','GRID33-K2',(
        EventSpec('fault','three_phase_ground_fault',28,.02,.0357),
        EventSpec('exit','source_trip',18,.05273)),
        TaskSpec(end_s=.09,confirmation_s=.01),integration_s=.0001)
    options=dict(seed=7,batch=4,rollout_steps=8,electrical_backend='envpool')
    if method=='mappo_stab':
        function=mappo;options.update(hidden_dim=8,information_mode='common_causal')
    else:
        function=independent;options['hidden']=(8,)
        if method=='yang_sac_adapted':options['replay_capacity']=32
    function(spec,method,16,tmp_path/'whole',**options)
    first=options.copy()
    if method!='yang_sac_adapted':first['preserve_rollout']=True
    function(spec,method,6,tmp_path/'first',**first)
    function(spec,method,10,tmp_path/'second',resume=tmp_path/'first/checkpoint.pt')
    a=torch.load(tmp_path/'whole/checkpoint.pt',weights_only=True)
    b=torch.load(tmp_path/'second/checkpoint.pt',weights_only=True)
    assert b['metadata']['electrical_backend']=='envpool'
    keys=('policy','optimizer') if method=='mappo_stab' else ('learner_state',)
    for key in keys:same(a[key],b[key])
    for key in ['electrical','sampler','random','command','observation','history','pending_rollout','operating_agent_steps']:
        same(a['runner_state'][key],b['runner_state'][key])
    with pytest.raises(ValueError,match='runtime differs'):
        function(spec,method,1,tmp_path/'bad',resume=tmp_path/'first/checkpoint.pt',electrical_backend='python')
