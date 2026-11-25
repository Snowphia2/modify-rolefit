import numpy as np
import torch
import pytest
from vsg_bench.envpool39 import Native39Backend
from vsg_bench.events39 import EventPlant39
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.native_events39 import model_source


@pytest.mark.parametrize('sign',[1.,-1.])
def test_original39_added_load_pulse_exact_native_reference_and_recovery_snapshot(tmp_path,sign):
    spec=ScenarioSpec('39_two_load_pulse','GRID39-A10',(
        EventSpec('load8','load_z',8,.0123,.0345,amplitude=sign*26.1),
        EventSpec('load4','load_z',4,.0123,.0345,amplitude=sign*10.),
        EventSpec('power31','source_power',31,.0256,amplitude=5.)),
        TaskSpec(end_s=.06,confirmation_s=.01),integration_s=.0001,initialization='periodic_original39')
    native=Native39Backend(spec,2,2,model_dir=tmp_path)
    restored=Native39Backend(spec,2,2,model_dir=tmp_path);reference=EventPlant39(spec,2)
    try:
        native.reset();reference.reset(durations=0.)
        rng=np.random.default_rng(3904)
        for step in range(6):
            values=native.baseline[None]*np.exp(rng.uniform(-.1,.1,(2,10,2)))
            actual=native.advance(values);expected=reference.step(values[...,0],values[...,1])
            for key,atol in [('frequency',1e-8),('theta',1e-9),('power',.5),('voltage',.002)]:
                np.testing.assert_allclose(actual[key],expected[key],rtol=0,atol=atol)
            if step==1:
                restored.restore_snapshot(native.electrical_snapshot())
                assert native.plant.active_events=={'load8','load4'}
            elif step>1:
                resumed=restored.advance(values)
                for key in actual:np.testing.assert_array_equal(actual[key],resumed[key])
        assert native.plant.active_events=={'power31'}
        assert len(native.map_manifest['load_stage_matrices'])==1
        assert {r['bus'] for r in native.map_manifest['load_stage_matrices'][0]['loads']}=={4,8}
        for row in native.event_log():
            if row['event_id'].startswith('load'):
                assert abs(row['time_s']-(.0123 if row['active'] else .0345))<1e-10
        assert native.plant.x.shape==(2,282)
    finally:native.close();restored.close()


def test_native39_load_connections_are_regular_equations_and_parameters_match_calibration():
    spec=ScenarioSpec('load39native','GRID39-A10',(EventSpec('load8','load_z',8,.02,.04,amplitude=26.1),),
        TaskSpec(end_s=.1,confirmation_s=.01),initialization='periodic_original39')
    source,_=model_source(spec)
    assert source.index('connect(node[49],addedLoad0.p[1])')<source.index('initial equation')
    assert 'time>=tOn and time<tOff' in source
    assert source.count('initial equation')==1


def test_native39_reduction_restores_demand_and_rejects_overlapping_overwithdrawal():
    from vsg_bench.envpool39 import validate_scenario
    from vsg_bench.load39_reduction import load_inventory
    spec=ScenarioSpec('reduce39native','GRID39-A10',(
        EventSpec('reduce8','load_z',8,.02,.04,amplitude=-26.1),),
        TaskSpec(end_s=.1,confirmation_s=.01),initialization='periodic_original39')
    source,_=model_source(spec)
    for load in load_inventory()[8]:
        assert f'RetainedResistiveLoad3 {load["name"]}(G=' in source
    assert 'time>=0.02 and time<0.040000000000000001' in source
    assert 'addedLoad0(' not in source
    from dataclasses import replace
    invalid=replace(spec,events=(EventSpec('too_much','load_z',8,.02,.04,amplitude=-10000.),))
    with pytest.raises(ValueError,match='existing passive demand'):validate_scenario(invalid)
    # Each reduction is individually feasible; their overlap is not.
    inventory=load_inventory()[8]
    from vsg_bench.export39_load import generate
    _,calibration,_=generate({8:1.})
    nominal=sum(r['g_s'] for r in inventory)*calibration[0]['reference_line_voltage_rms_v']**2/1e6
    invalid=replace(spec,events=(EventSpec('a','load_z',8,.02,.06,amplitude=-.6*nominal),
        EventSpec('b','load_z',8,.04,.08,amplitude=-.6*nominal)))
    with pytest.raises(ValueError,match='existing passive demand'):validate_scenario(invalid)
