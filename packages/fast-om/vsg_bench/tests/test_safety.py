import numpy as np
import pytest

from vsg_bench.metrics import Trace, score
from vsg_bench.specs import TaskSpec


def test_current_violation_blocks_recovery_without_claiming_pole_slip():
    t = np.linspace(0, 4, 401)
    f = np.full((401, 2), 60.)
    current = np.ones_like(f)
    current[10, 0] = 20
    task = TaskSpec(end_s=4, safety_current_rms_a=10)
    result = score(Trace(t, f, np.zeros_like(f), np.zeros_like(f), current_rms_a=current), task)
    assert result["survived"] and not result["recovered"]
    assert result["reason"] == "safety_failure"
    assert result["first_safety_failure_s"] == .1


def test_missing_current_signal_cannot_silently_pass_safety():
    t = np.linspace(0, 4, 401)
    f = np.full((401, 2), 60.)
    with pytest.raises(ValueError, match="measurements"):
        score(Trace(t, f, np.zeros_like(f), np.zeros_like(f)), TaskSpec(end_s=4, safety_current_rms_a=10))


def test_fault_voltage_grace_uses_actual_contact_state():
    t = np.linspace(0, 4, 401)
    f = np.full((401, 2), 60.)
    v = np.full_like(f, 22000.)
    v[20:31] = 100
    active = np.zeros(len(t), bool)
    active[20:31] = True
    task = TaskSpec(end_s=4, safety_min_voltage_v=10000)
    tr = Trace(t, f, np.zeros_like(f), np.zeros_like(f), v, fault_active=active)
    assert score(tr, task)["safety_pass"]
    active[30] = False
    assert not score(tr, task)["safety_pass"]
