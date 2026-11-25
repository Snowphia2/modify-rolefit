from dataclasses import replace
import numpy as np
import torch
import pytest
from vsg_bench.backends import ElectricalBackend
from vsg_bench.checkpoint_state import electrical_state,restore_electrical_state,sampler_state,restore_sampler_state
from vsg_bench.controllers import FixedController
from vsg_bench.specs import ScenarioSpec,EventSpec,TaskSpec
from vsg_bench.sampling import ScenarioSampler
from vsg_bench.suite import Suite


@pytest.mark.parametrize('map_id,target',[('GRID118-A54',69),('GRID33-K2',11),('GRID33-K2-TIE',11)])
def test_electrical_checkpoint_restores_actual_fault_contacts_and_exact_next_step(tmp_path,map_id,target):
    spec=ScenarioSpec('snapshot',map_id,(EventSpec('fault','three_phase_ground_fault',target,.01,.02),
        EventSpec('load','load_z',8,.015,.035,amplitude=1)),TaskSpec(end_s=.05,confirmation_s=.01),integration_s=.0001)
    original=ElectricalBackend(spec)
    params=FixedController(2.,3.).parameters(original.baseline,1)
    original.advance(params);original.advance(params)
    path=tmp_path/'electrical.pt';torch.save(electrical_state(original),path)
    expected=original.advance(params)
    restored=ElectricalBackend(spec)
    restore_electrical_state(restored,torch.load(path,weights_only=True))
    actual=restored.advance(params)
    for name in expected:
        np.testing.assert_array_equal(actual[name],expected[name])
    np.testing.assert_array_equal(restored.plant.x,original.plant.x)
    assert restored.event_log()==original.event_log()


def test_sampler_state_keeps_exact_remaining_scenario_sequence():
    a=ScenarioSpec('a','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01))
    b=replace(a,scenario_id='b',events=(EventSpec('load','load_z',11,.01,amplitude=1),))
    suite=Suite('training','train',(a,b))
    original=ScenarioSampler(suite,11)
    original.next();original.next()
    saved=sampler_state(original)
    expected=[original.next().scenario.scenario_id for _ in range(8)]
    restored=ScenarioSampler(suite,999)
    restore_sampler_state(restored,saved)
    assert [restored.next().scenario.scenario_id for _ in range(8)]==expected


def test_source_mismatch_rejects_snapshot_before_mutating_backend():
    spec=ScenarioSpec('s','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01))
    backend=ElectricalBackend(spec)
    saved=electrical_state(backend)
    saved['electrical_source_sha256']['vsg_bench/grid33.py']='incorrect'
    before=backend.plant.x.copy()
    with pytest.raises(ValueError,match='sources differ'):
        restore_electrical_state(backend,saved)
    np.testing.assert_array_equal(backend.plant.x,before)


def test_random_state_roundtrip_restores_all_cpu_random_streams(tmp_path):
    import random
    from vsg_bench.random_state import capture_random_state,restore_random_state
    np.random.seed(11);torch.manual_seed(11);random.seed(11)
    # Cache a gaussian to test restoration of that less-visible RNG field too.
    np.random.normal()
    saved=capture_random_state()
    path=tmp_path/'rng.pt';torch.save(saved,path)
    expected=(np.random.normal(size=10),torch.rand(10),[random.random() for _ in range(10)])
    restore_random_state(torch.load(path,weights_only=True))
    np.testing.assert_array_equal(np.random.normal(size=10),expected[0])
    torch.testing.assert_close(torch.rand(10),expected[1],rtol=0,atol=0)
    assert [random.random() for _ in range(10)]==expected[2]


def test_real_sac_trainer_saves_learner_and_mid_episode_runner_state(tmp_path):
    from vsg_bench.train import train
    spec=ScenarioSpec('snapshot_training','GRID33-K2',(EventSpec('load','load_z',11,.01,amplitude=1),),
                      TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    train(spec,'yang_sac_adapted',3,tmp_path/'training',batch=2,hidden=(8,8))
    checkpoint=torch.load(tmp_path/'training/checkpoint.pt',weights_only=True)
    runner=checkpoint['runner_state']
    assert runner['completed_joint_steps']==3
    assert runner['electrical']['active_events']==['load']
    assert len(checkpoint['learner_state']['agents'])==2
    assert all(agent['replay']['size']==3 for agent in checkpoint['learner_state']['agents'])
    backend=ElectricalBackend(spec)
    signals=restore_electrical_state(backend,runner['electrical'])
    np.testing.assert_array_equal(signals['frequency'][0],runner['history']['frequency'][-1].numpy())
    assert runner['command'].shape==(1,2,2)
    assert runner['observation'].shape==(1,2,5)


@pytest.mark.parametrize('split_step',[1,3,4])
def test_sac_continuation_matches_continuous_training_across_warmup_and_episode_reset(tmp_path,split_step):
    from vsg_bench.train import train
    spec=ScenarioSpec('resume','GRID33-K2',(EventSpec('load','load_z',11,.01,amplitude=1),),
                      TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    continuous=train(spec,'yang_sac_adapted',8,tmp_path/'continuous',seed=17,batch=2,hidden=(8,8),replay_capacity=16)
    train(spec,'yang_sac_adapted',split_step,tmp_path/'first',seed=17,batch=2,hidden=(8,8),replay_capacity=16)
    resumed=train(spec,'yang_sac_adapted',8-split_step,tmp_path/'resumed',resume=tmp_path/'first/checkpoint.pt')
    assert continuous['updates']==resumed['updates']
    assert continuous['episodes']==resumed['episodes']
    assert continuous['sampled_scenarios']==resumed['sampled_scenarios']
    assert continuous['agent_steps']==resumed['agent_steps']
    a=torch.load(tmp_path/'continuous/checkpoint.pt',weights_only=True)
    b=torch.load(tmp_path/'resumed/checkpoint.pt',weights_only=True)
    def equal(x,y):
        if isinstance(x,torch.Tensor):torch.testing.assert_close(x,y,rtol=0,atol=0)
        elif isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:equal(x[k],y[k])
        elif isinstance(x,(list,tuple)):
            assert len(x)==len(y)
            for u,v in zip(x,y):equal(u,v)
        else:assert x==y
    equal(a['learner_state'],b['learner_state'])
    equal(a['runner_state'],b['runner_state'])


def test_sac_resume_preserves_multiscenario_sampling_and_retired_agent_replay(tmp_path):
    from vsg_bench.train import train
    task=TaskSpec(end_s=.04,confirmation_s=.01)
    a=ScenarioSpec('exit','GRID33-K2',(EventSpec('exit','source_trip',18,.02),),task,integration_s=.0001)
    b=ScenarioSpec('load','GRID33-K2',(EventSpec('load','load_z',11,.01,amplitude=1),),task,integration_s=.0001)
    suite=Suite('mixed','train',(a,b))
    full=train(suite,'yang_sac_adapted',12,tmp_path/'full',seed=1,batch=2,hidden=(8,),replay_capacity=8)
    train(suite,'yang_sac_adapted',7,tmp_path/'part',seed=1,batch=2,hidden=(8,),replay_capacity=8)
    resumed=train(suite,'yang_sac_adapted',5,tmp_path/'resume',resume=tmp_path/'part/checkpoint.pt')
    assert set(full['sampled_scenarios'])=={'exit','load'}
    assert full['updates']==resumed['updates']
    assert full['episodes']==resumed['episodes']
    assert full['sampled_scenarios']==resumed['sampled_scenarios']
    assert full['agent_steps']==resumed['agent_steps']<full['nominal_agent_slots']
    x=torch.load(tmp_path/'full/checkpoint.pt',weights_only=True)
    y=torch.load(tmp_path/'resume/checkpoint.pt',weights_only=True)
    for expected,actual in zip(x['agents'],y['agents']):
        assert expected['replay']['rng_json']==actual['replay']['rng_json']
        assert expected['replay']['position']==actual['replay']['position']
        for key,tensor in expected['replay']['data'].items():
            torch.testing.assert_close(tensor,actual['replay']['data'][key],rtol=0,atol=0)
        for key,tensor in expected['actor'].items():
            torch.testing.assert_close(tensor,actual['actor'][key],rtol=0,atol=0)


def test_resume_rejects_algorithm_override_and_source_mismatch_before_creating_output(tmp_path):
    from vsg_bench.train import train
    spec=ScenarioSpec('safe','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01))
    train(spec,'yang_sac_adapted',1,tmp_path/'saved',seed=11,batch=2,hidden=(8,),replay_capacity=8)
    path=tmp_path/'saved/checkpoint.pt'
    with pytest.raises(ValueError,match='override'):
        train(spec,'yang_sac_adapted',1,tmp_path/'override',batch=3,resume=path)
    assert not (tmp_path/'override').exists()
    different=replace(spec,events=(EventSpec('load','load_z',11,.01,amplitude=1),))
    with pytest.raises(ValueError,match='training source differs'):
        train(different,'yang_sac_adapted',1,tmp_path/'wrongsource',resume=path)
    assert not (tmp_path/'wrongsource').exists()
