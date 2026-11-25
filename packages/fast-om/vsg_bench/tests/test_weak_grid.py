import numpy as np
import pytest
from vsg_bench.weak_grid import WeakGridCircuit
from vsg_bench.mixed39_plant import Mixed39Plant
from vsg_bench.native_backend import native_backend
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.modeling import current_context


def scenarios(agents=4):
    return tuple(ScenarioSpec(name,f'WEAKGRID-Y{agents}',events,TaskSpec(end_s=.12,confirmation_s=.02),
        integration_s=.000025,initialization=initialization)
        for name,events,initialization in [('weak_load',(EventSpec('load','load_z',2,.0123,.0456,amplitude=5.),),'scr2_xr10'),
        ('weak_island',(EventSpec('grid_exit','source_trip',1,.0723),EventSpec('vsg','source_trip',3,.0823)),'scr5_xr10')])


@pytest.mark.parametrize('agents',[2,4,8])
def test_weak_scr_roles_full_circuit_and_native_events(agents,tmp_path):
    circuit=WeakGridCircuit(agents,'scr2_xr10')
    impedance=complex(circuit.case.branch[0,2],circuit.case.branch[0,3])*circuit.zref+complex(circuit.r_source,120*np.pi*circuit.l_source)
    assert circuit.vref**2/(50e6*abs(impedance))==pytest.approx(2,rel=1e-12)
    assert impedance.imag/impedance.real==pytest.approx(10,rel=1e-12)
    assert len(circuit.sg_indices)==0 and circuit.external_indices.tolist()==[0]
    assert circuit.metadata()['declared_initial_limit_audit']['declared_limits_passed']
    assert circuit.nb==agents+1 and circuit.ng==agents+1 and circuit.nx==12*agents+6
    spec=scenarios(agents)[1];backend=native_backend(spec,n_envs=2,num_threads=2,model_dir=tmp_path)
    reference=Mixed39Plant(spec.events,2,h=spec.integration_s,initialization=spec.initialization,map_id=spec.map_id)
    try:
        backend.reset();reference.reset();rng=np.random.default_rng(1234)
        for _ in range(12):
            params=backend.baseline[None]*np.exp(rng.uniform(-.1,.1,(2,agents,2)))
            actual=backend.advance(params);expected=reference.step(params)
            for key,atol in [('frequency',1e-8),('theta',1e-9),('power',.5),('voltage',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],atol=atol,rtol=0)
            np.testing.assert_array_equal(actual['frequency'][:,0],np.array([60.,60.]))
        assert not backend.active_agents[1] and current_context(backend,2)[-1]==0
        assert actual['sg_mechanical_power_w'].shape==(2,0)
        snapshot=backend.electrical_snapshot();full=backend.full_baseline[None].repeat(2,0);full[:,0,0]*=1.1
        _,_,_,_,info=backend.pool.step(full);assert info['solver_error'].all()
        backend.restore_snapshot(snapshot)
    finally:backend.close()


def test_weak_pool_model_scr_switch_and_exact_snapshot(tmp_path):
    batch=NativeGridBatch(scenarios(),2,2,model_dir=tmp_path);continued=NativeGridBatch(scenarios(),2,2,model_dir=tmp_path)
    try:
        params=np.stack([v.baseline for v in batch.views])
        for _ in range(8):batch.advance(params)
        continued.restore(batch.snapshot())
        for _ in range(4):
            left=batch.advance(params);right=continued.advance(params)
            for a,b in zip(left,right,strict=True):
                for key in a:np.testing.assert_array_equal(a[key],b[key])
        saved_other=batch.snapshot()['slots'][1].clone()
        batch.reset(np.array([0]),np.array([1]))
        import torch
        assert torch.equal(saved_other,batch.snapshot()['slots'][1])
    finally:batch.close();continued.close()


def test_invalid_scr_and_fixed_grid_power_command_fail_before_integration():
    with pytest.raises(ValueError,match='realized'):WeakGridCircuit(4,'scr1000_xr10')
    with pytest.raises(ValueError,match='scrVALUE'):ScenarioSpec('bad','WEAKGRID-Y4')
    with pytest.raises(ValueError,match='actuator'):
        Mixed39Plant((EventSpec('bad','source_power',1,.02,amplitude=5.),),map_id='WEAKGRID-Y4',initialization='scr2_xr10')
