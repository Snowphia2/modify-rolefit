import copy
import numpy as np
import pytest
import torch
from vsg_bench.envpool_mixed39 import NativeMixed39Prototype
from vsg_bench.mixed39_plant import Mixed39Plant
from vsg_bench.specs import EventSpec


@pytest.mark.parametrize('fault',[False,True])
@pytest.mark.parametrize('initialization',['unconstrained_declared','declared_limits_prepared'])
def test_native_sg_vsg_full_state_parallel_events_and_exact_restore(tmp_path,fault,initialization):
    events=[EventSpec('load','load_z',2,.0123,.0345,amplitude=100.),EventSpec('exit','source_trip',4,.0623),
        EventSpec('sg_exit','source_trip',30,.0723)]
    if fault:events.append(EventSpec('fault','three_phase_ground_fault',2,.02,.0457))
    events=tuple(events)
    native=NativeMixed39Prototype(events,2,2,model_dir=tmp_path,initialization=initialization)
    continued=NativeMixed39Prototype(events,2,2,model_dir=tmp_path,initialization=initialization)
    reference=Mixed39Plant(events,2,initialization=initialization)
    try:
        native.reset();reference.reset();rng=np.random.default_rng(34515)
        for tick in range(9):
            parameters=native.baseline[None]*np.exp(rng.uniform(-.15,.15,(2,5,2)))
            actual=native.advance(parameters);expected=reference.step(parameters)
            for key,atol in [('frequency',1e-8),('theta',1e-9),('power',.5),('voltage',.002),('sg_mechanical_power_w',.001),
                ('source_current_rms_a',.002),('source_current_peak_a',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=atol)
            np.testing.assert_array_equal(actual['active_agents'],expected['active_agents'])
            np.testing.assert_allclose(native.plant.actual_open,reference.actual_open,rtol=0,atol=1e-10)
            if tick in (2,6):
                restored=continued.restore(native.snapshot())
                for key in actual:np.testing.assert_array_equal(actual[key],restored[key])
            elif tick>2:
                after=continued.advance(parameters)
                for key in actual:np.testing.assert_array_equal(actual[key],after[key])
        assert np.all(native.operating.sum(axis=1)==13)
        assert np.max(abs(actual['sg_mechanical_power_w']-native.circuit.pset_w[:10]))>100.
        before=native.snapshot();bad=copy.deepcopy(before);bad['slots'][1][-1]=-1
        with pytest.raises(RuntimeError,match='mechanical power'):native.restore(bad)
        after=native.snapshot()
        for x,y in zip(before['slots'],after['slots'],strict=True):assert torch.equal(x,y)
    finally:native.close();continued.close()


def test_native_sg_roles_reject_vsg_actions_and_allow_valid_snapshot_recovery(tmp_path):
    native=NativeMixed39Prototype(model_dir=tmp_path)
    try:
        native.reset();saved=native.snapshot()
        full=native.full_baseline[None].copy();full[0,0,0]*=1.1
        _,_,_,_,info=native.pool.step(full)
        assert info['solver_error'][0]
        native.restore(saved)
        observed=native.advance(native.baseline[None])
        assert np.max(abs(observed['frequency']-60))<1e-9
    finally:native.close()
