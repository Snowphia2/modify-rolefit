from dataclasses import replace
import numpy as np
import pytest

from vsg_bench.backends import ElectricalBackend, UnsupportedScenario
from vsg_bench.controllers import FixedController
from vsg_bench.native118 import generate_reference
from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec
from vsg_bench.events118 import EventPlant118


def test_line_open_restore_preserves_coordinates_and_exactly_restores_series_matrix():
    event = EventSpec("line", "line_trip", 1, .015, .025, unit="branch_index")
    spec = ScenarioSpec("line", "GRID118-A54", (event,), TaskSpec(end_s=.04, confirmation_s=.01))
    backend = ElectricalBackend(spec)
    p = backend.plant
    original = p.circuit.k.copy()
    parameters = FixedController().parameters(backend.baseline, 1)
    backend.advance(parameters)
    backend.advance(parameters)
    assert p.active_events == {"line"}
    assert (original-p.circuit.k).nnz == 3
    assert p.x.shape == (1, 1350)
    backend.advance(parameters)
    assert not p.active_events
    assert (original-p.circuit.k).nnz == 0
    assert [e["time_s"] for e in backend.event_log()] == pytest.approx([.015, .025])
    assert np.isfinite(p.x).all()
    source, _ = generate_reference(spec, FixedController())
    assert "time < 0.025000000000000001" in source


def test_source_exit_reports_active_sources_and_projects_retired_actuators():
    event = EventSpec("trip", "source_trip", 69, .01)
    spec = ScenarioSpec("source_exit", "GRID118-A54", (event,), TaskSpec(end_s=.04, confirmation_s=.01))
    backend = ElectricalBackend(spec)
    parameters = FixedController(4., 4.).parameters(backend.baseline, 1)
    signals = backend.advance(parameters)
    index = np.flatnonzero(backend.plant.circuit.gen_buses == 68)[0]
    assert not signals["active_agents"][0, index]
    backend.advance(parameters)
    np.testing.assert_array_equal(backend.applied_parameters[0, index], backend.baseline[index])


def test_source_exit_contact_retains_states_and_retired_rotor_cannot_trigger_grid_slip():
    event = EventSpec("trip", "source_trip", 69, .015)
    plant = EventPlant118((event,), n_envs=1, h=.001, dt=.005, fault_on=10., fault_buses=(69,))
    plant.reset(durations=0.)
    original = plant.circuit.k.copy()
    for _ in range(3):
        plant.step(plant.baseline_M[None], plant.baseline_D[None])
        plant._events()
    index = np.flatnonzero(plant.circuit.gen_buses == 68)[0]
    assert not plant.operating_mask()[index]
    assert plant.operating_mask().sum() == 53
    assert plant.pset_w[index] == 0.
    assert (plant.circuit.k-original).nnz == 3
    assert plant.x.shape == (1, 1350)
    assert np.isfinite(plant.x).all()
    assert plant.actual_log[0]["time_s"] == pytest.approx(.015)
    # Diagnostic mutation distinguishes the retired computational oscillator
    # from a real synchronism loss among the still connected sources.
    plant.theta[0, index] = plant.ref_theta[0, index]+20*np.pi
    plant.observe()
    assert plant.first_slip[0] < 0
    live_index = np.flatnonzero(plant.operating_mask())[0]
    plant.theta[0, live_index] += 4*np.pi
    plant.observe()
    assert plant.first_slip[0] == pytest.approx(.015)
    plant.reset(durations=0.)
    assert plant.operating_mask().all()
    assert plant.first_slip[0] < 0
    assert (plant.circuit.k-original).nnz == 0


def test_source_exit_projects_actuators_inside_a_decision_interval():
    event = EventSpec('exit','source_trip',69,.015)
    spec = ScenarioSpec('offgrid_exit','GRID118-A54',(event,),TaskSpec(end_s=.04,confirmation_s=.01))
    backend=ElectricalBackend(spec)
    index=np.flatnonzero(backend.plant.circuit.gen_buses==68)[0]
    original_step=backend.plant.step
    received=[]
    def capture(m,d):
        received.append((float(backend.plant.time[0]),float(m[0,index]),float(d[0,index])))
        return original_step(m,d)
    backend.plant.step=capture
    params=FixedController(4.,4.).parameters(backend.baseline,1)
    backend.advance(params)
    backend.advance(params)
    assert [r[0] for r in received] == pytest.approx([0.,.01,.015])
    assert received[1][1:] == pytest.approx(4*backend.baseline[index])
    assert received[2][1:] == pytest.approx(backend.baseline[index])
