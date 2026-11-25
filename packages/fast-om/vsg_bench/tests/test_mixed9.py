import numpy as np
import pytest
from vsg_bench.mixed39 import Mixed9Circuit
from vsg_bench.mixed39_plant import Mixed39Plant
from vsg_bench.native_backend import native_backend
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec


def scenarios():
    return tuple(ScenarioSpec(name,'GRID9-G4',events,TaskSpec(end_s=.12,confirmation_s=.02),
        integration_s=.000025,initialization='declared_limits_prepared')
        for name,events in [('nine_load',(EventSpec('load','load_z',5,.0123,.0345,amplitude=20.),)),
        ('nine_fault_exit',(EventSpec('fault','three_phase_ground_fault',7,.02,.05),
            EventSpec('vsg','source_trip',4,.0723),EventSpec('sg','source_trip',1,.0823)))])


def test_mixed9_full_operating_point_roles_capacities_and_native_family(tmp_path):
    circuit=Mixed9Circuit()
    assert circuit.nb==9 and circuit.ng==7 and circuit.nx==84
    assert (circuit.gen_buses[circuit.sg_indices]+1).tolist()==[1,2,3]
    assert (circuit.gen_buses[circuit.control_indices]+1).tolist()==[4,5,7,9]
    assert circuit.metadata()['declared_initial_limit_audit']['declared_limits_passed']
    assert np.all(circuit.vsg_apparent_mva<50) and circuit.steady_residual<1e-9
    with pytest.raises(ValueError,match='constraint-changing'):
        Mixed39Plant((EventSpec('bare','load_z',2,.02,amplitude=20.),),map_id='GRID9-G4')
    for spec in scenarios():
        backend=native_backend(spec,n_envs=2,num_threads=2,model_dir=tmp_path)
        reference=Mixed39Plant(spec.events,2,h=spec.integration_s,initialization=spec.initialization,map_id=spec.map_id)
        try:
            backend.reset();reference.reset();rng=np.random.default_rng(479)
            for _ in range(12):
                params=backend.baseline[None]*np.exp(rng.uniform(-.1,.1,(2,4,2)))
                actual=backend.advance(params);expected=reference.step(params)
                for key,atol in [('frequency',1e-8),('theta',1e-9),('power',.5),('voltage',.002),('sg_mechanical_power_w',.001)]:
                    np.testing.assert_allclose(actual[key],expected[key],atol=atol,rtol=0)
                np.testing.assert_array_equal(actual['active_agents'],expected['active_agents'])
            assert backend.n_agents==4 and backend.n_sources==7
        finally:backend.close()


def test_mixed9_independent_pool_and_mechanical_snapshot_remain_exact(tmp_path):
    first=NativeGridBatch(scenarios(),2,2,model_dir=tmp_path)
    second=NativeGridBatch(scenarios(),2,2,model_dir=tmp_path)
    try:
        params=np.stack([v.baseline for v in first.views])*1.05
        for _ in range(8):first.advance(params)
        second.restore(first.snapshot())
        for _ in range(4):
            actual=second.advance(params);expected=first.advance(params)
            for left,right in zip(actual,expected,strict=True):
                for key in left:np.testing.assert_array_equal(left[key],right[key])
    finally:first.close();second.close()
