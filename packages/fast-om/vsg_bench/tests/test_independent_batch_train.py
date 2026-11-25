import pytest
import torch
from vsg_bench.envpool_backend import ROOT
from vsg_bench.train_independent_batch import train
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.suite import Suite
from vsg_bench.tests.test_mappo_batch_train import same


@pytest.mark.parametrize('method',['kang_ppo_adapted','yang_sac_adapted'])
def test_independent_parallel_resume_with_retirement(tmp_path,method):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):pytest.skip('Native extension required')
    task=TaskSpec(end_s=.09,confirmation_s=.01)
    source=Suite('independent_batch','train',(
      ScenarioSpec('exit','GRID33-K2',(EventSpec('exit','source_trip',18,.05273),),task,integration_s=.0001),
      ScenarioSpec('load','GRID33-K2',(EventSpec('load','load_z',28,.01373,.04273,amplitude=.2),EventSpec('exit','source_trip',18,.05273)),task,integration_s=.0001)))
    config=dict(seed=7,num_envs=3,num_threads=2,rollout_steps=4,batch=4,hidden=(8,),replay_capacity=96)
    a=train(source,method,60,tmp_path/'whole',**config)
    first=config.copy()
    if method=='kang_ppo_adapted':first['preserve_rollout']=True
    train(source,method,21,tmp_path/'first',**first)
    b=train(source,method,39,tmp_path/'second',resume=tmp_path/'first/checkpoint.pt')
    x=torch.load(tmp_path/'whole/checkpoint.pt',weights_only=True);y=torch.load(tmp_path/'second/checkpoint.pt',weights_only=True)
    for key in ['learner_state','runner_state']:same(x[key],y[key])
    assert a['episodes']==b['episodes'] and a['joint_steps']==60
    assert a['agent_steps']<a['nominal_agent_slots']
    if method=='yang_sac_adapted':
        assert x['learner_state']['agents'][0]['replay']['size']!=x['learner_state']['agents'][1]['replay']['size']
        assert any(x['learner_state']['agents'][0]['replay']['data']['terminated'])
