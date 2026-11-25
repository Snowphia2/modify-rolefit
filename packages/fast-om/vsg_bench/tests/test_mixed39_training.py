import pytest
import torch
from vsg_bench.suite import Suite
from vsg_bench.tests.test_mixed39_benchmark import scenarios


def equal(left,right):
    if isinstance(left,torch.Tensor):assert torch.equal(left,right)
    elif isinstance(left,dict):
        assert left.keys()==right.keys()
        for key in left:equal(left[key],right[key])
    elif isinstance(left,(list,tuple)):
        assert len(left)==len(right)
        for x,y in zip(left,right,strict=True):equal(x,y)
    else:assert left==right


@pytest.mark.parametrize('method',['kang_ppo_adapted','yang_sac_adapted','mappo_stab'])
@pytest.mark.parametrize('family',['GRID39-K5','GRID9-G4','WEAKGRID-Y4'])
def test_mixed_sg_governor_full_learner_and_pending_rollout_exact_continuation(tmp_path,method,family):
    if method=='mappo_stab':
        from vsg_bench.train_mappo_batch import train
        options=dict(hidden_dim=8,information_mode='common_causal',deviation_window_s=.02)
    else:
        from vsg_bench.train_independent_batch import train
        options=dict(hidden=(8,),replay_capacity=64)
    if family=='GRID9-G4':
        from vsg_bench.tests.test_mixed9 import scenarios as family_scenarios
    elif family.startswith('WEAKGRID'):
        from vsg_bench.tests.test_weak_grid import scenarios as family_scenarios
    else:family_scenarios=scenarios
    source=Suite('mixed_training_exact_'+family,'train',family_scenarios())
    common=dict(seed=7,num_envs=2,num_threads=2,rollout_steps=4,batch=2,**options)
    train(source,method,32,tmp_path/'whole',**common)
    train(source,method,6,tmp_path/'first',preserve_rollout=method!='yang_sac_adapted',**common)
    train(source,method,26,tmp_path/'second',resume=tmp_path/'first/checkpoint.pt')
    whole=torch.load(tmp_path/'whole/checkpoint.pt',weights_only=True)
    resumed=torch.load(tmp_path/'second/checkpoint.pt',weights_only=True)
    assert whole['metadata']['n_agents']==(5 if family=='GRID39-K5' else 4)
    equal(whole['runner_state'],resumed['runner_state'])
    for key in ('learner_state','policy','optimizer'):
        if key in whole:equal(whole[key],resumed[key])
