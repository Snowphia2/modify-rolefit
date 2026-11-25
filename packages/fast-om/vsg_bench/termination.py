"""Common decision-sample termination for full-horizon native reference traces."""
from __future__ import annotations
from dataclasses import fields
import numpy as np
from .metrics import Trace, safety_mask
from .specs import TaskSpec


def terminate_trace(trace: Trace, task: TaskSpec, first_slip_s: float | None = None) -> tuple[Trace, dict]:
    t = trace.time
    substep_slip = first_slip_s is not None
    if first_slip_s is not None and (not np.isfinite(first_slip_s) or not t[0] <= first_slip_s <= t[-1]+1e-8):
        raise ValueError('First slip lies outside native trace')
    if first_slip_s is None:
        displacement = trace.theta-trace.theta[0]
        live = trace.active_agents if trace.active_agents is not None else np.ones_like(displacement, bool)
        spread = np.where(live, displacement, -np.inf).max(axis=1)-np.where(live, displacement, np.inf).min(axis=1)
        rows = np.flatnonzero(spread >= 2*np.pi)
        first_slip_s = float(t[rows[0]]) if len(rows) else None
    unsafe = np.flatnonzero(safety_mask(trace, task))
    if len(unsafe) and unsafe[0] == 0:
        raise ValueError('Native initial state violates task safety envelope')
    safety_time = float(t[unsafe[0]]) if len(unsafe) else None
    failure = min((x for x in (first_slip_s, safety_time) if x is not None), default=None)
    index = len(t)-1 if failure is None else min(int(np.searchsorted(t, failure-1e-9)), len(t)-1)
    if index < 1: raise ValueError('Native failure leaves fewer than two decision samples')
    data = {field.name: (getattr(trace, field.name)[:index+1] if getattr(trace, field.name) is not None else None)
            for field in fields(Trace)}
    clipped = Trace(**data)
    return clipped, dict(evaluation_end_s=float(t[index]), native_recorded_end_s=float(t[-1]),
        first_slip_s=first_slip_s if first_slip_s is not None and first_slip_s <= t[index]+1e-8 else None,
        first_safety_failure_s=safety_time if safety_time is not None and safety_time <= t[index]+1e-8 else None,
        termination='first_decision_sample_at_or_after_physical_failure' if failure is not None else 'requested_horizon',
        discarded_post_failure_samples=len(t)-index-1,
        slip_detection='native_substep' if substep_slip else 'recorded_decision_samples')


def censor_contacts(opened: list[float], end_s: float) -> list[float]:
    if opened and (len(opened) != 3 or not np.isfinite(opened).all()):
        raise ValueError('Expected three finite actual phase contact times')
    return [float(value) if 0 <= value <= end_s+1e-8 else -1. for value in opened]
