"""Offline33-model conversion evidence; no C++33 simulation claim."""
import numpy as np
import pytest
from vsg_bench.grid33 import Plant33
from vsg_bench.specs import ScenarioSpec,TaskSpec,EventSpec
from vsg_bench.envpool_models33 import projection,export33


@pytest.mark.parametrize('map_id',['GRID33-K2','GRID33-K2-TIE'])
def test_algebraic_projection_keeps_current_coordinates(map_id):
    spec=ScenarioSpec('projection',map_id,(EventSpec('fault','three_phase_ground_fault',28,.01,.02),),
        TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.000025)
    plant=Plant33(spec,2);c=plant.circuit
    rng=np.random.default_rng(13)
    for mask in [0,3,7]:
        plant.mask[:]=mask
        plant.time[:]=.0123
        plant.x[:,3*c.nb:]=c.initial[3*c.nb:][None]*(1+rng.normal(0,.001,(2,c.nx-3*c.nb)))
        currents=plant.x[:,3*c.nb:].copy()
        current,source=projection(plant,mask)
        expected=(current@currents.T+source@plant._source(plant.theta,plant.time).T).T
        plant._project_algebraic_voltages()
        np.testing.assert_allclose(plant.x[:,:3*c.nb],expected,rtol=0,atol=2e-9)
        np.testing.assert_array_equal(plant.x[:,3*c.nb:],currents)


def test_33_event_export_restores_preparation_state(tmp_path):
    spec=ScenarioSpec('export','GRID33-K2',(
        EventSpec('load','load_z',28,.01,.02,amplitude=.5),
        EventSpec('exit','source_trip',18,.025)),TaskSpec(end_s=.04,confirmation_s=.01),integration_s=.0001)
    plant=Plant33(spec)
    output=tmp_path/'model.bin';export33(plant,output)
    assert output.read_bytes()[:8]==b'VSGARR01'
    assert plant.time[0]==0 and not plant.active_events
    assert plant.operating_mask().all()
    np.testing.assert_array_equal(plant.x[:,3*plant.circuit.nb:],plant.circuit.initial[None,3*plant.circuit.nb:])
