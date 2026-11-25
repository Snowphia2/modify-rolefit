import numpy as np
import pytest

from vsg_bench.metrics import Trace, score
from vsg_bench.specs import EventSpec, ScenarioSpec, TaskSpec


def trace(frequency: np.ndarray, theta: np.ndarray | None = None) -> Trace:
    t = np.linspace(0, 4, len(frequency))
    return Trace(t, frequency, np.zeros_like(frequency) if theta is None else theta,
                 np.zeros_like(frequency))


def test_joint_frequency_offset_is_not_rated_recovery():
    tr = trace(np.full((401, 3), 59.8))
    sync = score(tr, TaskSpec(end_s=4))
    rated = score(tr, TaskSpec(mode="rated_frequency", end_s=4))
    assert sync["recovered"]
    assert not rated["recovered"]
    assert sync["synchronization_ise_hz2_s"] == pytest.approx(0)
    assert rated["frequency_ise_hz2_s"] == pytest.approx(3*.2**2*4)


def test_common_oscillation_not_confused_with_synchronism():
    t = np.linspace(0, 4, 401)
    tr = trace(np.tile((60+.1*np.sin(2*np.pi*t))[:, None], (1, 3)))
    result = score(tr, TaskSpec(end_s=4))
    assert result["max_frequency_spread_hz"] == 0
    assert not result["recovered"]


def test_redeparture_invalidates_early_entry():
    f = np.full((401, 2), 60.)
    f[390:, 0] = 60.2
    result = score(trace(f), TaskSpec(end_s=4))
    assert not result["recovered"]
    assert result["settled_time_s"] is None


def test_pair_identity_and_unwrapped_pole_slip():
    f = np.tile([59.9, 60.1, 60.], (401, 1))
    theta = np.zeros_like(f)
    theta[:, 0] = np.linspace(0, 7, 401)
    result = score(trace(f, theta), TaskSpec(end_s=4))
    assert result["pairwise_ise_hz2_s"] == pytest.approx(6*result["synchronization_ise_hz2_s"])
    assert result["reason"] == "pole_slip"
    assert not result["survived"]


def test_invalid_trace_is_not_physical_failure():
    f = np.full((401, 2), 60.)
    f[20, 0] = np.nan
    with pytest.raises(ValueError, match="invalidity"):
        trace(f)


def test_scenario_roundtrip_and_validation():
    spec = ScenarioSpec("test", "GRID118-A54", events=(EventSpec("fault", "three_phase_ground_fault", 69, 10., 10.1),))
    assert ScenarioSpec.from_dict(spec.to_dict()).digest == spec.digest
    with pytest.raises(ValueError):
        EventSpec("bad", "load_z", 1, 1, .5)
    with pytest.raises(ValueError):
        ScenarioSpec("bad", "GRID118-A54", decision_s=.013)
    with pytest.raises(ValueError):
        TaskSpec(end_s=float("nan"))
