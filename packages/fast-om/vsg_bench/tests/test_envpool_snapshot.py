"""Native physics restoration must reproduce states bit for bit."""
import copy
import numpy as np
import pytest
import torch
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.envpool_backend import EnvPoolElectricalBackend,ROOT
from vsg_bench.checkpoint_state import electrical_state,restore_electrical_state


@pytest.mark.parametrize('map_id',['GRID118-A54','GRID33-K2','GRID33-K2-TIE'])
@pytest.mark.parametrize('cut',[0,3,6])
def test_native_snapshot_exact_continuation(tmp_path,map_id,cut):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    big=map_id=='GRID118-A54'
    events=(EventSpec('fault','three_phase_ground_fault',69 if big else 28,.02,.0357),
            EventSpec('load','load_z',28,.01373,.04873,amplitude=20 if big else .2),
            EventSpec('exit','source_trip',69 if big else 18,.05273))
    spec=ScenarioSpec('snapshot',map_id,events,TaskSpec(mode='survival',end_s=.09,confirmation_s=.01),
        integration_s=.0001)
    original=EnvPoolElectricalBackend(spec,2,2,model_dir=tmp_path)
    restored=EnvPoolElectricalBackend(spec,2,2,model_dir=tmp_path)
    try:
        a=original.reset();restored.reset()
        rng=np.random.default_rng(50)
        actions=[np.broadcast_to(original.baseline,(2,original.n_agents,2))*np.exp(rng.uniform(-1,1,(2,original.n_agents,2))) for _ in range(9)]
        for action in actions[:cut]: a=original.advance(action)
        saved=electrical_state(original)
        torch.save(saved,tmp_path/'physical.pt')
        loaded=torch.load(tmp_path/'physical.pt',weights_only=True)
        b=restore_electrical_state(restored,loaded)
        for name in a: np.testing.assert_array_equal(a[name],b[name])
        assert original.event_log()==restored.event_log()
        for action in actions[cut:]:
            a=original.advance(action);b=restored.advance(action)
            for name in a: np.testing.assert_array_equal(a[name],b[name])
            assert original.event_log()==restored.event_log()
        after=electrical_state(original);other=electrical_state(restored)
        for left,right in zip(after['slots'],other['slots'],strict=True): assert torch.equal(left,right)
    finally:
        original.close();restored.close()


def test_snapshot_bad_contact_or_contract_cannot_modify_slots(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    spec=ScenarioSpec('invalid_snapshot','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    native=EnvPoolElectricalBackend(spec,2,2,model_dir=tmp_path)
    try:
        native.reset();native.advance(np.broadcast_to(native.baseline,(2,2,2)))
        saved=electrical_state(native)
        bad=copy.deepcopy(saved);bad['contract']['model_sha256']='changed'
        with pytest.raises(ValueError):restore_electrical_state(native,bad)
        bad=copy.deepcopy(saved);bad['slots'][1][9]=1000
        with pytest.raises((ValueError,RuntimeError)):restore_electrical_state(native,bad)
        bad=copy.deepcopy(saved);bad['slots'][1][11]=float('nan')
        with pytest.raises(ValueError):restore_electrical_state(native,bad)
        current=electrical_state(native)
        for left,right in zip(saved['slots'],current['slots'],strict=True):assert torch.equal(left,right)
    finally:native.close()


def test_valid_native_checkpoint_recovers_an_invalid_transition(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    spec=ScenarioSpec('recover_invalid','GRID33-K2',task=TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    native=EnvPoolElectricalBackend(spec,model_dir=tmp_path)
    peer=EnvPoolElectricalBackend(spec,model_dir=tmp_path)
    try:
        a=native.reset();peer.reset();saved=electrical_state(native)
        huge=np.broadcast_to(native.baseline,(1,2,2)).copy();huge[...,1]=1e308
        with pytest.raises(FloatingPointError):native.advance(huge)
        with pytest.raises(RuntimeError):electrical_state(native)
        restored=restore_electrical_state(native,saved)
        for name in a:np.testing.assert_array_equal(a[name],restored[name])
        parameters=np.broadcast_to(native.baseline,(1,2,2))
        a=native.advance(parameters);b=peer.advance(parameters)
        for name in a:np.testing.assert_array_equal(a[name],b[name])
    finally:
        native.close();peer.close()
