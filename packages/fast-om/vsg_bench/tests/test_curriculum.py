from dataclasses import replace
import json
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.suite import Suite
from vsg_bench.sampling import ScenarioSampler,CurriculumStage,TrainingCurriculum,read_training_source
from vsg_bench.checkpoint_state import sampler_state,restore_sampler_state


def source():
    task=TaskSpec(end_s=.04,confirmation_s=.01)
    easy=ScenarioSpec('easy','GRID33-K2',task=task,integration_s=.0001)
    hard=replace(easy,scenario_id='hard',events=(EventSpec('load','load_z',11,.01,amplitude=1),))
    return TrainingCurriculum(Suite('stages','train',(easy,hard)),
                              (CurriculumStage(0,('easy',)),CurriculumStage(4,('easy','hard'))))


def test_curriculum_threshold_changes_only_the_next_episode_sample_and_restores_exactly():
    c=source();sampler=ScenarioSampler(c,1)
    assert sampler.next(0).scenario.scenario_id=='easy'
    assert sampler.next(3).scenario.scenario_id=='easy'
    state=sampler_state(sampler)
    expected=[sampler.next(t).scenario.scenario_id for t in (4,8,12,16,20)]
    restored=ScenarioSampler(c,999);restore_sampler_state(restored,state)
    assert [restored.next(t).scenario.scenario_id for t in (4,8,12,16,20)]==expected
    assert all(row['stage_index']==1 for row in restored.sample_history[2:])
    assert set(expected)=={'easy','hard'}
    with pytest.raises(ValueError,match='nondecreasing'):restored.next(2)


def test_curriculum_rejects_nontraining_unknown_or_omitted_final_cases():
    c=source()
    with pytest.raises(ValueError,match='training split'):
        TrainingCurriculum(replace(c.suite,split='test'),c.stages)
    with pytest.raises(ValueError,match='outside'):
        TrainingCurriculum(c.suite,(CurriculumStage(0,('unknown',)),c.stages[-1]))
    with pytest.raises(ValueError,match='complete training'):
        TrainingCurriculum(c.suite,(c.stages[0],))
    with pytest.raises(ValueError,match='zero'):
        TrainingCurriculum(c.suite,(CurriculumStage(1,('easy','hard')),))


def test_json_curriculum_loaded_by_both_training_entrypoints(tmp_path):
    c=source();p=tmp_path/'curriculum.json'
    p.write_text(json.dumps(dict(suite_id=c.suite.suite_id,split='train',scenarios=[s.to_dict() for s in c.suite.scenarios],
        curriculum=[dict(start_joint_step=s.start_joint_step,scenario_ids=s.scenario_ids) for s in c.stages])))
    loaded=read_training_source(p)
    assert isinstance(loaded,TrainingCurriculum)
    assert ScenarioSampler(loaded,1).digest==ScenarioSampler(c,1).digest


def test_real_sac_resume_across_curriculum_stage_matches_continuous(tmp_path):
    from vsg_bench.train import train
    c=source()
    a=train(c,'yang_sac_adapted',12,tmp_path/'full',seed=1,batch=2,hidden=(8,),replay_capacity=16)
    train(c,'yang_sac_adapted',3,tmp_path/'first',seed=1,batch=2,hidden=(8,),replay_capacity=16)
    b=train(c,'yang_sac_adapted',9,tmp_path/'resumed',resume=tmp_path/'first/checkpoint.pt')
    assert a['updates']==b['updates'] and a['episodes']==b['episodes']
    assert a['scenario_sampling_history']==b['scenario_sampling_history']
    assert a['scenario_sampling_history'][0]['stage_index']==0
    assert a['scenario_sampling_history'][1]['stage_index']==1
    assert a['scenario_sampling_history'][1]['completed_joint_steps']==4


def test_restore_rejects_a_false_curriculum_history_before_mutating_sampler():
    c=source();sampler=ScenarioSampler(c,1);sampler.next(0)
    saved=sampler_state(sampler)
    saved['sample_history'][0]['stage_index']=1
    restored=ScenarioSampler(c,3)
    with pytest.raises(ValueError,match='curriculum stage'):
        restore_sampler_state(restored,saved)
    assert restored.sampled_ids==[]
    assert restored.sample_history==[]
