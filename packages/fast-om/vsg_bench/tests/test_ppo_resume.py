import json
from dataclasses import replace
import torch
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.suite import Suite
from vsg_bench.train import train


def equal(x,y):
    if isinstance(x,torch.Tensor):torch.testing.assert_close(x,y,rtol=0,atol=0)
    elif isinstance(x,dict):
        assert x.keys()==y.keys()
        for key in x:equal(x[key],y[key])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for a,b in zip(x,y):equal(a,b)
    else:assert x==y


@pytest.mark.parametrize('cut',[2,4,5])
def test_ppo_resume_preserves_pending_rollout_update_timing_and_exact_state(tmp_path,cut):
    spec=ScenarioSpec('ppo_resume','GRID33-K2',(EventSpec('load','load_z',11,.01,amplitude=1),),
                      TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    a=train(spec,'kang_ppo_adapted',9,tmp_path/'full',seed=11,rollout_steps=4,batch=2,hidden=(8,))
    partial=train(spec,'kang_ppo_adapted',cut,tmp_path/'first',seed=11,rollout_steps=4,batch=2,hidden=(8,),preserve_rollout=True)
    assert partial['pending_rollout_steps']==cut%4
    b=train(spec,'kang_ppo_adapted',9-cut,tmp_path/'resumed',resume=tmp_path/'first/checkpoint.pt')
    assert a['updates']==b['updates']
    assert [r['step'] for r in a['updates']]==[4,8,9]
    assert a['episodes']==b['episodes']
    x=torch.load(tmp_path/'full/checkpoint.pt',weights_only=True)
    y=torch.load(tmp_path/'resumed/checkpoint.pt',weights_only=True)
    equal(x['learner_state'],y['learner_state'])
    equal(x['runner_state'],y['runner_state'])


def test_ppo_resume_with_retired_agent_does_not_reinclude_inactive_loss_samples(tmp_path):
    spec=ScenarioSpec('retire','GRID33-K2',(EventSpec('exit','source_trip',18,.02),),
                      TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    a=train(spec,'kang_ppo_adapted',8,tmp_path/'full',seed=3,rollout_steps=4,batch=2,hidden=(8,))
    train(spec,'kang_ppo_adapted',3,tmp_path/'first',seed=3,rollout_steps=4,batch=2,hidden=(8,),preserve_rollout=True)
    b=train(spec,'kang_ppo_adapted',5,tmp_path/'resume',resume=tmp_path/'first/checkpoint.pt')
    assert a['updates']==b['updates']
    assert a['agent_steps']==b['agent_steps']<a['nominal_agent_slots']
