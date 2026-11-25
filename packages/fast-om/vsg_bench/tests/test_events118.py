import numpy as np
import pytest

from vsg_bench.backends import ElectricalBackend
from vsg_bench.controllers import FixedController
from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec


def test_load_pulse_exact_boundary_restores_matrix_without_reset():
    event = EventSpec("pulse", "load_z", 59, .015, .025, amplitude=10.)
    spec = ScenarioSpec("pulse", "GRID118-A54", (event,), TaskSpec(end_s=.04, confirmation_s=.01))
    backend = ElectricalBackend(spec)
    parameters = FixedController().parameters(backend.baseline, 1)
    base = backend.plant.circuit.k.copy()
    backend.advance(parameters)
    backend.advance(parameters)
    assert backend.plant.active_events == {"pulse"}
    assert (base-backend.plant.circuit.k).nnz == 3
    backend.advance(parameters)
    assert backend.plant.active_events == set()
    assert (base-backend.plant.circuit.k).nnz == 0
    assert [x["time_s"] for x in backend.event_log()] == pytest.approx([.015, .025])
    assert np.abs(backend.plant.x).max() > 0


def test_source_step_replaces_setpoint_and_resets():
    event = EventSpec("generation", "source_power", 69, .01, amplitude=-50)
    spec = ScenarioSpec("source", "GRID118-A54", (event,), TaskSpec(end_s=.04, confirmation_s=.01))
    backend = ElectricalBackend(spec)
    baseline = backend.plant.pset_w.copy()
    backend.advance(FixedController().parameters(backend.baseline, 1))
    i = np.flatnonzero(backend.plant.circuit.gen_buses == 68)[0]
    assert backend.plant.pset_w[i] == pytest.approx(baseline[i]-50e6)
    backend.reset()
    np.testing.assert_array_equal(backend.plant.pset_w, baseline)


def test_three_phase_current_meter_matches_power_flow_units():
    from openmodelica_vsg.ieee118.network import BASE, VREF
    spec = ScenarioSpec("current", "GRID118-A54", task=TaskSpec(end_s=.04, confirmation_s=.01))
    backend = ElectricalBackend(spec)
    signals = backend.reset()
    circuit = backend.plant.circuit
    expected = np.abs(circuit.sgen/circuit.v0[circuit.gen_buses])*BASE/(np.sqrt(3)*VREF)
    np.testing.assert_allclose(signals["source_current_rms_a"][0], expected, atol=1e-9, rtol=1e-10)


def test_fault_only_batch_durations_match_individual_runs():
    event = EventSpec('fault', 'three_phase_ground_fault', 69, .01, .035)
    spec = ScenarioSpec('fault_batch', 'GRID118-A54', (event,),
                        TaskSpec(end_s=.08, confirmation_s=.01))
    durations = [0., .01, .025]
    batch = ElectricalBackend(spec, n_envs=3)
    batch.plant.reset(durations=durations)
    parameters = FixedController().parameters(batch.baseline, 3)
    for _ in range(8):
        batch.advance(parameters)
    for slot, duration in enumerate(durations):
        single = ElectricalBackend(spec)
        single.plant.reset(durations=duration)
        for _ in range(8):
            single.advance(parameters[slot:slot+1])
        np.testing.assert_allclose(batch.plant.x[slot], single.plant.x[0], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(batch.plant.theta[slot], single.plant.theta[0], atol=1e-9, rtol=1e-9)
        np.testing.assert_allclose(batch.plant.actual_open[slot], single.plant.actual_open[0], atol=1e-10)
