import numpy as np
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.native_backend import native_backend
from vsg_bench.envpool_batch import NativeGridBatch
from vsg_bench.backends import ElectricalBackend,UnsupportedScenario
from vsg_bench.modeling import current_context


def scenarios():
    task=TaskSpec(end_s=.1,confirmation_s=.02)
    return tuple(ScenarioSpec(name,'GRID39-K5',events,task,integration_s=.0001,initialization='declared_limits_prepared')
        for name,events in [('load',(EventSpec('load','load_z',2,.0123,.0456,amplitude=100.),)),
            ('power_exit',(EventSpec('sg','source_power',30,.02,.04,amplitude=50.),EventSpec('exit','source_trip',4,.0623)))])


def test_mixed_benchmark_native_metadata_action_mask_context_and_scalar_restore(tmp_path):
    spec=scenarios()[1]
    with pytest.raises(UnsupportedScenario,match='EnvPool'):ElectricalBackend(spec)
    with pytest.raises(ValueError,match='prepared'):ScenarioSpec('bad','GRID39-K5')
    backend=native_backend(spec,model_dir=tmp_path)
    try:
        backend.reset();saved=None
        for tick in range(8):
            actual=backend.advance(backend.baseline[None]*1.1)
            if tick==2:
                np.testing.assert_allclose(current_context(backend,2)[:2],[0,.05])
                saved=backend.electrical_snapshot()
        assert not backend.active_agents[0] and backend.plant.operating_mask().sum()==14
        np.testing.assert_array_equal(backend.applied_parameters[0,0],backend.baseline[0])
        assert len(backend.event_log())==3
        after=backend.restore_snapshot(saved)
        assert after['sg_mechanical_power_w'].shape==(1,10)
        assert backend.active_agents.all() and backend.n_agents==5 and backend.n_sources==15
        assert backend.map_manifest['declared_initial_limit_audit']['declared_limits_passed']
    finally:backend.close()


def test_mixed_independent_grid_models_partial_reset_and_exact_mechanical_continuation(tmp_path):
    specs=scenarios();batch=NativeGridBatch(specs,2,2,model_dir=tmp_path)
    restored=NativeGridBatch(specs,2,2,model_dir=tmp_path)
    try:
        parameters=np.stack([v.baseline for v in batch.views])*1.1
        for _ in range(3):batch.advance(parameters)
        restored.restore(batch.snapshot())
        for _ in range(5):
            expected=batch.advance(parameters);actual=restored.advance(parameters)
            for x,y in zip(expected,actual,strict=True):
                for key in x:np.testing.assert_array_equal(x[key],y[key])
        old_other=batch.signals[1]['sg_mechanical_power_w'].copy();time=batch.signals[1]['time'].copy()
        batch.reset(np.array([0]),np.array([1]))
        np.testing.assert_array_equal(batch.signals[1]['sg_mechanical_power_w'],old_other)
        np.testing.assert_array_equal(batch.signals[1]['time'],time)
        assert batch.signals[0]['time'][0]==0 and batch.model_ids.tolist()==[1,1]
    finally:batch.close();restored.close()
