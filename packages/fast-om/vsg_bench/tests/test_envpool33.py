"""Real33/33-TIE EnvPool migration alignment including external-source clock."""
import numpy as np
import pytest
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.backends import ElectricalBackend
from vsg_bench.envpool_backend import EnvPoolElectricalBackend,ROOT


@pytest.mark.parametrize('map_id',['GRID33-K2','GRID33-K2-TIE'])
@pytest.mark.parametrize('events',[
    (),
    (EventSpec('fault','three_phase_ground_fault',28,.02,.0357),),
    (EventSpec('load','load_z',28,.01373,.04373,amplitude=.5),),
    (EventSpec('power','source_power',18,.02373,.04373,amplitude=.2),),
    (EventSpec('line','line_trip',5,.02373,.04373,unit='branch_index'),),
    (EventSpec('exit','source_trip',18,.03573),),
    (EventSpec('grid_exit','source_trip',1,.03573),
     EventSpec('load','load_z',28,.01373,amplitude=.1)),
])
def test_native33_random_actions_and_events(tmp_path,map_id,events):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    spec=ScenarioSpec('native33',map_id,events,TaskSpec(mode='survival',end_s=.07,confirmation_s=.01),
        integration_s=.0001)
    reference=ElectricalBackend(spec,2)
    native=EnvPoolElectricalBackend(spec,2,2,model_dir=tmp_path)
    try:
        expected=reference.reset();actual=native.reset()
        assert native.n_agents==2 and native.n_sources==3
        def check():
            for key,atol in [('frequency',1e-8),('theta',2e-7),('power',.5),('voltage',.002),
                             ('source_current_rms_a',.002),('source_current_peak_a',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],atol=atol,rtol=0)
            np.testing.assert_allclose(native.plant.x,reference.plant.x,atol=2e-7,rtol=0)
            np.testing.assert_array_equal(actual['active_agents'],expected['active_agents'])
            np.testing.assert_array_equal(actual['fault_active'],expected['fault_active'])
            np.testing.assert_allclose(native.plant.actual_open,reference.plant.actual_open,atol=1e-10,rtol=0)
            np.testing.assert_allclose(native.plant.first_slip,reference.plant.first_slip,atol=1e-10,rtol=0)
            np.testing.assert_array_equal(actual['frequency'][:,0],[60,60])
            assert native.plant.active_events==reference.plant.active_events
        check()
        rng=np.random.default_rng(28)
        for _ in range(7):
            parameters=np.broadcast_to(reference.baseline,(2,2,2))*np.exp(rng.uniform(-1,1,(2,2,2)))
            expected=reference.advance(parameters);actual=native.advance(parameters)
            check()
        actual=native.reset();expected=reference.reset();check()
        assert native.plant.operating_mask().all()
    finally: native.close()


def test_native33_fault_fine_integration(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    spec=ScenarioSpec('fine','GRID33-K2',(EventSpec('fault','three_phase_ground_fault',28,.01,.0237),),
        TaskSpec(mode='survival',end_s=.04,confirmation_s=.01),integration_s=.000025)
    ref=ElectricalBackend(spec);native=EnvPoolElectricalBackend(spec,model_dir=tmp_path)
    try:
        ref.reset();native.reset()
        for _ in range(4):
            params=np.broadcast_to(ref.baseline,(1,2,2))
            a=ref.advance(params);b=native.advance(params)
            np.testing.assert_allclose(a['frequency'],b['frequency'],rtol=0,atol=1e-8)
            np.testing.assert_allclose(a['theta'],b['theta'],rtol=0,atol=2e-7)
            np.testing.assert_allclose(a['voltage'],b['voltage'],rtol=0,atol=.002)
        np.testing.assert_allclose(ref.plant.actual_open,native.plant.actual_open,rtol=0,atol=1e-10)
    finally: native.close()


def test_native33_fine_clock_does_not_accumulate_rounding_drift(tmp_path):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent EnvPool extension not built')
    spec=ScenarioSpec('clock','GRID33-K2',task=TaskSpec(mode='survival',end_s=1.,confirmation_s=.01),
        integration_s=.000025)
    reference=ElectricalBackend(spec)
    native=EnvPoolElectricalBackend(spec,model_dir=tmp_path)
    try:
        reference.reset();native.reset()
        params=np.broadcast_to(reference.baseline,(1,2,2))
        for _ in range(100):
            a=reference.advance(params);b=native.advance(params)
            np.testing.assert_allclose(b['time'],a['time'],rtol=0,atol=1e-13)
            np.testing.assert_allclose(b['source_voltage'],a['source_voltage'],rtol=0,atol=.002)
    finally: native.close()
