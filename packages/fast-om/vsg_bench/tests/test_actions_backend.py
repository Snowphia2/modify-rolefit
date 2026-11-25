import numpy as np
import pytest

from vsg_bench.backends import ElectricalBackend, UnsupportedScenario
from vsg_bench.controllers import FixedController, RelativeActionAdapter
from vsg_bench.specs import EventSpec, ScenarioSpec


def test_zero_actions_preserve_heterogeneous_baselines():
    baseline = np.array([[.2, .2], [.02, .02], [.02, .2]])
    adapter = RelativeActionAdapter(baseline, 2)
    applied = adapter.apply(np.zeros((2, 3, 2)))
    np.testing.assert_array_equal(applied[0], baseline)
    adapter.apply(np.ones((2, 3, 2)))
    adapter.reset()
    np.testing.assert_array_equal(adapter.command, 0)
    np.testing.assert_array_equal(FixedController().parameters(baseline, 2)[1], baseline)


def test_unsupported_electrical_events_are_not_silently_ignored():
    scenario = ScenarioSpec("load", "GRID39-A10", events=(EventSpec("load", "load_z", 8, 10, amplitude=20),))
    with pytest.raises(UnsupportedScenario, match="zero or one fault"):
        ElectricalBackend(scenario)


def test_fault_model_constraints_fail_before_loading_models():
    scenario = ScenarioSpec("fault", "GRID39-A10", events=(EventSpec("fault", "three_phase_ground_fault", 3, 10, 10.1),))
    with pytest.raises(UnsupportedScenario, match="bus31"):
        ElectricalBackend(scenario)
