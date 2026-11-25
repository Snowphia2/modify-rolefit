from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import pytest
from vsg_bench.experiment import ExperimentPlan, PhaseLedger, seed_interval, validation_key, execute

ROOT=Path(__file__).resolve().parents[1]/'configs/experiments'


def test_registered_formal_plans_preserve_split_independence_and_five_training_seeds():
    for name in ('33_sync_modeling_common_registered_v2.json','33_sync_method_registered_v1.json'):
        plan=ExperimentPlan.read(ROOT/name)
        resolved, source, val, test=plan.resolve()
        assert len(resolved['seeds'])==5
        assert resolved['training_steps_per_method_seed']==65536
        assert resolved['numerical_qualification']=='separate_native_gates_required'
        assert resolved['selection_split']=='validation'
    with pytest.raises(ValueError,match='common causal'):
        ExperimentPlan.read(ROOT/'33_sync_modeling_registered_v1.json').resolve()
    with pytest.raises(ValueError,match='at least five'):
        replace(plan,seeds=(1,2)).resolve()
    with pytest.raises(ValueError,match='splits'):
        replace(plan,test=plan.validation,validation=plan.test).resolve()


def test_experiment_rejects_test_overlap_and_modeling_architecture_changes(tmp_path):
    plan=ExperimentPlan.read(ROOT/'33_multiseed_execution_v1.json')
    raw=json.loads(plan.train_source.read_text());raw['split']='test'
    p=tmp_path/'test.json';p.write_text(json.dumps(raw))
    with pytest.raises(ValueError,match='overlap'):replace(plan,test=p).resolve()
    with pytest.raises(ValueError,match='identical'):
        replace(plan,track='MODELING',methods={'mappo_tracking':{'hidden_dim':8},'mappo_stab':{'hidden_dim':16}}).resolve()
    with pytest.raises(ValueError,match='override'):
        replace(plan,methods={'mappo_stab':{'test_reward':1}}).resolve()


def test_validation_selection_retains_failed_candidates_and_excludes_invalid():
    s=dict(invalid_count=0,scenarios=2,requested_scenarios=2,recovered_rate=0.,survived_rate=.5,
           abnormal_mean_s=12.,frequency_ise_mean_hz2_s=1.)
    assert validation_key(s,4) is not None # Real failures are scored, not invalid.
    assert validation_key(dict(s,invalid_count=1,scenarios=1),4) is None
    assert validation_key(s,4)<validation_key(s,8)
    assert validation_key(dict(s,recovered_rate=.5),8)<validation_key(s,4)


def test_seed_interval_uses_training_seed_means_and_no_ci_for_single_seed():
    one=seed_interval([2.],np.random.default_rng(1),100)
    assert one['ci95'] is None and one['sample_std'] is None
    two=seed_interval([1.,3.],np.random.default_rng(1),100)
    assert two['mean']==2. and two['n_training_seeds']==2
    assert two['sample_std']==pytest.approx(2**.5)


def test_phase_ledger_reuses_complete_artifacts_and_archives_interrupted_evidence(tmp_path):
    phase=tmp_path/'phase';phase.mkdir();(phase/'partial.txt').write_text('interrupted')
    ledger=PhaseLedger(tmp_path)
    calls=[]
    def action():
        phase.mkdir();(phase/'required.json').write_text('{}');(phase/'raw.txt').write_text('evidence')
        calls.append(1);return dict(status='done')
    assert ledger.run('phase',phase,action,('required.json',))['status']=='done'
    assert list((tmp_path/'interrupted').glob('*/partial.txt'))
    assert ledger.run('phase',phase,action,('required.json',))['status']=='done' and len(calls)==1
    (phase/'raw.txt').write_text('tampered')
    with pytest.raises(ValueError,match='changed'):ledger.run('phase',phase,action,('required.json',))


def test_real_registered_pipeline_selects_on_validation_and_reuses_frozen_test(tmp_path):
    plan=replace(ExperimentPlan.read(ROOT/'33_multiseed_execution_v1.json'),seeds=(7,),
                 methods={'mappo_stab':dict(rollout_steps=4,batch=2,hidden_dim=8,deviation_window_s=.02)})
    a=execute(plan,tmp_path/'run')
    assert a['all_requested_seed_runs_scored']
    assert not a['numerical_qualification_complete']
    assert a['performance_claim_scope']=='execution_only'
    selection=json.loads((tmp_path/'run/mappo_stab/seed_7/selection.json').read_text())
    assert len(selection['candidates'])==2 and selection['selection_split']=='validation'
    selected=selection['selected']
    result=json.loads((tmp_path/'run/mappo_stab/seed_7/test/execution_test/result.json').read_text())
    assert result['checkpoint_sha256']==selected['checkpoint_sha256']
    ledger=(tmp_path/'run/ledger.json').read_bytes()
    b=execute(plan,tmp_path/'run',resume=True)
    assert a==b and ledger==(tmp_path/'run/ledger.json').read_bytes()
    changed=replace(plan,candidate_joint_steps=(4,12))
    with pytest.raises(ValueError,match='plan or implementation changed'):execute(changed,tmp_path/'run',resume=True)
    raw=tmp_path/'run/mappo_stab/seed_7/test/execution_test/signals.npz'
    raw.write_bytes(raw.read_bytes()+b'tampered')
    with pytest.raises(ValueError,match='changed'):execute(plan,tmp_path/'run',resume=True)


def test_all_invalid_validation_candidates_produce_no_selected_test_checkpoint(tmp_path):
    from vsg_bench.specs import ScenarioSpec, EventSpec
    plan=ExperimentPlan.read(ROOT/'33_multiseed_execution_v1.json')
    raw=json.loads(plan.validation.read_text())
    spec=ScenarioSpec.from_dict(raw['scenarios'][0])
    events=tuple(EventSpec('exit_'+str(bus),'source_trip',bus,.01) for bus in (1,18,33))
    raw['scenarios']=[replace(spec,events=events).to_dict()]
    path=tmp_path/'validation.json';path.write_text(json.dumps(raw))
    plan=replace(plan,validation=path,seeds=(7,),candidate_joint_steps=(4,),
                 methods={'mappo_stab':dict(rollout_steps=4,batch=2,hidden_dim=8)})
    result=execute(plan,tmp_path/'invalid_validation')
    assert not result['all_requested_seed_runs_scored']
    method=result['methods']['mappo_stab']
    assert method['complete_scored_seeds']==[] and not method['primary_inference_eligible']
    assert method['runs'][7]['status']=='no_eligible_validation_checkpoint'
    root=tmp_path/'invalid_validation/mappo_stab/seed_7'
    assert not (root/'test').exists()
    selected=json.loads((root/'selection.json').read_text())
    assert selected['selected'] is None and not selected['candidates'][0]['eligible']
    assert (root/'validation_4/execution_validation/invalid.json').exists()


def test_modeling_pipeline_audits_exact_parameter_shapes_initial_weights_and_common_inputs(tmp_path):
    plan=ExperimentPlan.read(ROOT/'33_modeling_common_execution_v1.json')
    plan=replace(plan,seeds=(7,),candidate_joint_steps=(4,),
                 methods={m:plan.methods[m] for m in ('mappo_tracking','mappo_stab')})
    report=execute(plan,tmp_path/'common')
    audit=report['modeling_audit']
    assert audit['status']=='passed_exact_architecture_initialization_and_information_contract'
    assert report['all_requested_seed_runs_scored']
    per_seed=audit['per_seed'][7]
    assert per_seed['modeling_common_config']['information_mode']=='common_causal'
    assert per_seed['obs_dim']>20 and per_seed['state_dim']>38
    count=8*(per_seed['obs_dim']+per_seed['state_dim'])+2*8**2+7*8+5
    assert per_seed['capacity']['parameter_count']==count
