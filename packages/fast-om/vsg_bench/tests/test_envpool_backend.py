from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from vsg_bench.backends import ElectricalBackend, UnsupportedScenario
from vsg_bench.envpool_backend import EnvPoolElectricalBackend, ROOT
from vsg_bench.specs import ScenarioSpec, EventSpec, TaskSpec


def test_envpool_rejects_unsupported_before_preparation():
    for spec in (ScenarioSpec('39','GRID39-A10'), ScenarioSpec('two_fault','GRID118-A54',
                 (EventSpec('f1','three_phase_ground_fault',69,.01,.02),
                  EventSpec('f2','three_phase_ground_fault',89,.03,.04)))):
        with pytest.raises(UnsupportedScenario): EnvPoolElectricalBackend(spec)


@pytest.mark.parametrize('integration',[.0001,.000025])
def test_real_envpool_physics_and_slot_isolation(tmp_path, integration):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent native EnvPool extension not built')
    spec=ScenarioSpec('native_pool','GRID118-A54',
        (EventSpec('fault','three_phase_ground_fault',69,.02,.0357),),
        TaskSpec(mode='survival',end_s=.09,confirmation_s=.01),integration_s=integration)
    reference=ElectricalBackend(spec,2)
    native=EnvPoolElectricalBackend(spec,2,num_threads=2,model_dir=tmp_path)
    try:
        expected=reference.reset(); actual=native.reset()
        def compare():
            for key,atol in [('frequency',1e-8),('theta',2e-7),('power',.5),
                             ('voltage',.002),('source_current_rms_a',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],atol=atol,rtol=0)
            np.testing.assert_array_equal(actual['fault_active'],expected['fault_active'])
            np.testing.assert_array_equal(actual['active_agents'],expected['active_agents'])
            np.testing.assert_allclose(native.plant.actual_open,reference.plant.actual_open,atol=1e-10,rtol=0)
            np.testing.assert_allclose(native.plant.x,reference.plant.x,atol=2e-7,rtol=0)
        compare()
        rng=np.random.default_rng(42)
        for index in range(9):
            parameters=np.broadcast_to(reference.baseline,(2,54,2))*np.exp(rng.uniform(-1,1,(2,54,2)))
            expected=reference.advance(parameters); actual=native.advance(parameters)
            compare()
        assert not np.allclose(actual['frequency'][0],actual['frequency'][1],rtol=0,atol=1e-9)
        before=native.plant.time.copy()
        with pytest.raises(ValueError): native.advance(np.zeros((2,54,2)))
        np.testing.assert_array_equal(native.plant.time,before)
        reset=native.reset()
        np.testing.assert_allclose(reset['frequency'],60,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(native.plant.actual_open,-np.ones((2,3)))
    finally:
        native.close()

@pytest.mark.parametrize('events', [
    (EventSpec('load','load_z',28,.01373,.04873,amplitude=20),),
    (EventSpec('power','source_power',69,.02373,.05273,amplitude=15),),
    (EventSpec('line','line_trip',1,.02373,.05273,unit='branch_index'),),
    (EventSpec('exit','source_trip',69,.03573),),
    (EventSpec('fault','three_phase_ground_fault',69,.01,.0237),
     EventSpec('load','load_z',28,.01873,.04873,amplitude=20),
     EventSpec('power','source_power',69,.02673,.05273,amplitude=15),
     EventSpec('exit','source_trip',69,.03573)),
])
def test_real_envpool_electrical_events(tmp_path,events):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent native EnvPool extension not built')
    spec=ScenarioSpec('event_pool','GRID118-A54',events,
        TaskSpec(mode='survival',end_s=.08,confirmation_s=.01),integration_s=.0001)
    reference=ElectricalBackend(spec,2)
    native=EnvPoolElectricalBackend(spec,2,2,model_dir=tmp_path)
    try:
        expected=reference.reset(); actual=native.reset()
        rng=np.random.default_rng(107)
        for _ in range(8):
            parameters=np.broadcast_to(reference.baseline,(2,54,2))*np.exp(rng.uniform(-1,1,(2,54,2)))
            expected=reference.advance(parameters); actual=native.advance(parameters)
            for key,atol in [('frequency',1e-8),('theta',2e-7),('power',.5),('voltage',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],atol=atol,rtol=0)
            np.testing.assert_array_equal(actual['active_agents'],expected['active_agents'])
            np.testing.assert_array_equal(actual['fault_active'],expected['fault_active'])
            np.testing.assert_allclose(native.plant.x,reference.plant.x,atol=2e-7,rtol=0)
            np.testing.assert_allclose(native.plant.actual_open,reference.plant.actual_open,atol=1e-10,rtol=0)
            assert native.plant.active_events==reference.plant.active_events
            np.testing.assert_allclose(native.plant.first_slip,reference.plant.first_slip,atol=1e-10,rtol=0)
        for record in native.event_log():
            if 'time_s' in record:
                event=next(e for e in events if e.event_id==record['event_id'])
                expected_time=event.on_s if record['active'] else event.off_s
                assert abs(record['time_s']-expected_time)<1e-9
        if any(e.kind=='source_trip' for e in events): assert actual['active_agents'].sum()==106
        # Reset restores all sources and removes actual switch-history evidence.
        actual=native.reset()
        assert actual['active_agents'].all()
        assert not native.plant.active_events
        assert not [r for r in native.event_log() if 'time_s' in r]
    finally:
        native.close()


def test_runtime_never_calls_python_electrical_substeps(tmp_path,monkeypatch):
    if not list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so')):
        pytest.skip('Independent native EnvPool extension not built')
    spec=ScenarioSpec('boundary','GRID118-A54',(EventSpec('load','load_z',28,.01373,.02873,amplitude=20),),
        TaskSpec(mode='survival',end_s=.04,confirmation_s=.01),integration_s=.0001)
    native=EnvPoolElectricalBackend(spec,2,2,model_dir=tmp_path)
    from vsg_bench.events118 import EventPlant118
    from openmodelica_vsg.ieee118.plant import FaultPlant
    def denied(*args,**kwargs): raise AssertionError('Python electrical execution reached at runtime')
    monkeypatch.setattr(EventPlant118,'_events',denied)
    monkeypatch.setattr(FaultPlant,'step',denied)
    monkeypatch.setattr(FaultPlant,'_solver',denied)
    try:
        native.reset()
        for _ in range(4): native.advance(np.broadcast_to(native.baseline,(2,54,2)))
        assert native.plant.time[0]==pytest.approx(.04)
        assert len(native.event_log())==4
    finally: native.close()


def test_loaded_extension_digest_cannot_silently_change(monkeypatch):
    from vsg_bench.envpool_backend import pool_types
    import sys
    files=list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so'))
    if not files: pytest.skip('Independent native EnvPool extension not built')
    pool_types(files[0])
    monkeypatch.setattr(sys.modules['vsg_bench_envpool'],'_bench_binary_sha256','0'*64)
    with pytest.raises(ValueError,match='fresh process'): pool_types(files[0])
