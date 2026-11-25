import copy
import numpy as np
import pytest
import torch
from openmodelica_vsg.marl.fault_plant import FaultPlant
from vsg_bench.operating39 import PeriodicFaultPlant39
from vsg_bench.envpool39 import Native39Backend,validate_scenario
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


@pytest.mark.parametrize('initialization',['map_default','periodic_original39'])
@pytest.mark.parametrize('h',[.001,.0001])
def test_native39_actual_parallel_fault_trace_and_snapshot(tmp_path,initialization,h):
    spec=ScenarioSpec('native39','GRID39-A10',(EventSpec('fault','three_phase_ground_fault',31,.02,.0357),),
        TaskSpec(end_s=.09,confirmation_s=.01),integration_s=h,initialization=initialization)
    a=Native39Backend(spec,2,2,model_dir=tmp_path);b=Native39Backend(spec,2,2,model_dir=tmp_path)
    cls=FaultPlant if initialization=='map_default' else PeriodicFaultPlant39
    reference=cls(2,h=h,fault_on=.02)
    try:
        actual=a.reset();expected=reference.reset(durations=.0157)
        rng=np.random.default_rng(3901)
        for step in range(9):
            values=a.baseline[None]*np.exp(rng.uniform(-.3,.3,(2,10,2)))
            actual=a.advance(values);expected=reference.step(values[...,0],values[...,1])
            for key,atol in [('frequency',1e-8),('theta',1e-9),('power',.5),('voltage',.002),('source_voltage',.002),('time',1e-10)]:
                np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=atol)
            np.testing.assert_allclose(a.plant.actual_open,reference.actual_open,rtol=0,atol=1e-10)
            if step in (2,5):
                restored=b.restore_snapshot(a.electrical_snapshot())
                for key in actual:np.testing.assert_array_equal(actual[key],restored[key])
            elif step>2:
                later=b.advance(values)
                for key in actual:np.testing.assert_array_equal(actual[key],later[key])
        before=b.electrical_snapshot();bad=copy.deepcopy(before);bad['slots'][1][9]=99
        with pytest.raises(RuntimeError):b.restore_snapshot(bad)
        after=b.electrical_snapshot()
        for left,right in zip(before['slots'],after['slots'],strict=True):assert torch.equal(left,right)
        assert np.all(a.plant.actual_open>=.0357-1e-10)
    finally:a.close();b.close()


def test_dense39_capability_checks_do_not_silently_omit_events():
    task=TaskSpec(end_s=.1,confirmation_s=.01)
    for event in [EventSpec('line','line_trip',8,.01,unit='branch_index'),EventSpec('fault','three_phase_ground_fault',3,.01,.02)]:
        with pytest.raises(ValueError):validate_scenario(ScenarioSpec('invalid','GRID39-A10',(event,),task))
