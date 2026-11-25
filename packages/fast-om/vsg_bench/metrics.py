"""Offline metrics: unwrapped angles, physical time and explicit task labels."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .specs import TaskSpec


@dataclass(frozen=True)
class Trace:
    time: np.ndarray
    frequency: np.ndarray
    theta: np.ndarray
    power_w: np.ndarray
    voltage_v: np.ndarray | None = None
    current_rms_a: np.ndarray | None = None
    fault_active: np.ndarray | None = None
    active_agents: np.ndarray | None = None

    def __post_init__(self) -> None:
        t = self.time
        if t.ndim != 1 or len(t) < 2 or np.any(np.diff(t) <= 0):
            raise ValueError("Trace needs strictly increasing physical times")
        shape = self.frequency.shape
        if len(shape) != 2 or shape[0] != len(t) or shape[1] < 2:
            raise ValueError("Frequency trace must have time and at least two machines")
        if self.theta.shape != shape or self.power_w.shape != shape:
            raise ValueError("Signal shapes differ")
        if any(not np.isfinite(x).all() for x in (t, self.frequency, self.theta, self.power_w)):
            raise ValueError("Numerical invalidity cannot be scored as physical failure")
        for array in (self.voltage_v, self.current_rms_a, self.fault_active):
            if array is not None and (array.shape[0] != len(t) or not np.isfinite(array).all()):
                raise ValueError("Optional signal has invalid time axis or values")
        if self.active_agents is not None:
            if self.active_agents.shape != shape or self.active_agents.dtype != bool or np.any(self.active_agents.sum(axis=1) == 0):
                raise ValueError("Active-agent masks must be boolean with at least one operating source")


def safety_mask(trace: Trace, task: TaskSpec) -> np.ndarray:
    failed = np.zeros(len(trace.time), bool)
    live = trace.active_agents if trace.active_agents is not None else np.ones_like(trace.frequency, bool)
    if task.safety_frequency_error_hz is not None:
        failed |= np.where(live, np.abs(trace.frequency-task.reference_hz), 0.).max(axis=1) > task.safety_frequency_error_hz
    if task.safety_current_rms_a is not None:
        if trace.current_rms_a is None:
            raise ValueError("Current safety cannot be evaluated without current measurements")
        failed |= trace.current_rms_a.max(axis=1) > task.safety_current_rms_a
    if task.safety_min_voltage_v is not None:
        if trace.voltage_v is None:
            raise ValueError("Voltage safety cannot be evaluated without voltage measurements")
        low = trace.voltage_v.min(axis=1) < task.safety_min_voltage_v
        if task.allow_fault_low_voltage:
            if trace.fault_active is None:
                raise ValueError("Fault grace requires actual fault status, not a planned interval")
            low &= ~trace.fault_active.astype(bool)
        failed |= low
    return failed


def signals_unsafe(signals: dict, task: TaskSpec) -> bool:
    """The same research envelopes for online termination and offline scoring."""
    live = signals.get("active_agents", np.ones_like(signals["frequency"], bool))
    if task.safety_frequency_error_hz is not None and np.where(live, np.abs(signals["frequency"]-task.reference_hz), 0.).max() > task.safety_frequency_error_hz:
        return True
    if task.safety_current_rms_a is not None:
        if "source_current_rms_a" not in signals:
            raise ValueError("Current safety requires current measurements")
        if signals["source_current_rms_a"].max() > task.safety_current_rms_a:
            return True
    if task.safety_min_voltage_v is not None:
        if "voltage" not in signals:
            raise ValueError("Voltage safety requires voltage measurements")
        grace = task.allow_fault_low_voltage and bool(np.any(signals.get("fault_active", False)))
        if not grace and signals["voltage"].min() < task.safety_min_voltage_v:
            return True
    return False


def normal_mask(trace: Trace, task: TaskSpec) -> np.ndarray:
    """Causal trailing windows. Short startup history is not abnormal by itself."""
    t, f, theta = trace.time, trace.frequency, trace.theta
    normal = np.zeros(len(t), dtype=bool)
    if task.mode == "survival":
        return np.ones(len(t), dtype=bool)
    active = trace.active_agents if trace.active_agents is not None else np.ones_like(f, bool)
    all_active = bool(active.all())
    delta = np.diff(t)
    if np.allclose(delta, delta[0], rtol=1e-7, atol=1e-10):
        from scipy.ndimage import maximum_filter1d, minimum_filter1d
        width = min(len(t), int(np.floor(task.confirmation_s/delta[0]+1e-7))+1)
        origin = (width-1)//2
        def extent(x):
            return (maximum_filter1d(x, width, axis=0, origin=origin, mode="nearest")
                    -minimum_filter1d(x, width, axis=0, origin=origin, mode="nearest"))
        spread = np.ptp(f, axis=1)
        normal = (maximum_filter1d(spread, width, origin=origin, mode="nearest") < task.spread_hz
                  if all_active else np.ones(len(t), bool))
        normal &= np.where(active, extent(f), 0.).max(axis=1) < task.oscillation_hz
        a, b = np.triu_indices(f.shape[1], k=1)
        # Bounded temporary memory for the 54-agent pair history.
        for start in range(0, len(a), 128):
            relative = theta[:, a[start:start+128]]-theta[:, b[start:start+128]]
            operating_pair = active[:, a[start:start+128]] & active[:, b[start:start+128]]
            normal &= np.where(operating_pair, extent(relative), 0.).max(axis=1)*180/np.pi < task.angle_change_deg
            if not all_active:
                difference = f[:, a[start:start+128]]-f[:, b[start:start+128]]
                pair_max = np.maximum(np.abs(maximum_filter1d(difference, width, axis=0, origin=origin, mode="nearest")),
                                      np.abs(minimum_filter1d(difference, width, axis=0, origin=origin, mode="nearest")))
                normal &= np.where(operating_pair, pair_max, 0.).max(axis=1) < task.spread_hz
        if task.mode == "rated_frequency":
            maximum = maximum_filter1d(np.abs(f-task.reference_hz), width, axis=0, origin=origin, mode="nearest")
            normal &= np.where(active, maximum, 0.).max(axis=1) < task.rated_error_hz
        return normal
    for k, now in enumerate(t):
        start = np.searchsorted(t, now-task.confirmation_s-1e-9)
        live = active[k]
        fw = f[start:k+1, live]
        # Pairwise angle range, including initial offsets, evaluated exactly.
        tw = theta[start:k+1, live]
        relative = tw[:, :, None]-tw[:, None, :]
        ok = (np.ptp(fw, axis=1).max() < task.spread_hz
              and np.ptp(fw, axis=0).max() < task.oscillation_hz
              and np.ptp(relative, axis=0).max()*180/np.pi < task.angle_change_deg)
        if task.mode == "rated_frequency":
            ok = ok and np.max(np.abs(fw-task.reference_hz)) < task.rated_error_hz
        normal[k] = ok
    return normal


def score(trace: Trace, task: TaskSpec, start_s: float = 0.,
          first_slip_s: float | None = None, cleared: bool = True) -> dict:
    t, f, theta = trace.time, trace.frequency, trace.theta
    if not t[0] <= start_s < t[-1]:
        raise ValueError("Metric start must lie inside the recorded trace")
    idx = np.searchsorted(t, start_s-1e-9)
    ts, fs = t[idx:], f[idx:]
    occupancy_normal = normal_mask(trace, task)
    all_live = trace.active_agents if trace.active_agents is not None else np.ones_like(f, bool)
    live = all_live[idx:]
    if ts[0] > start_s+1e-10:
        # Exact physical clearing may lie between decision samples.
        first_frequency = np.array([np.interp(start_s, t, f[:, i]) for i in range(f.shape[1])])
        ts = np.r_[start_s, ts]
        fs = np.vstack([first_frequency, fs])
        previous_index = max(0, idx-1)
        occupancy = np.r_[occupancy_normal[previous_index], occupancy_normal[idx:]]
        live = np.vstack([all_live[previous_index], live])
    else:
        occupancy = occupancy_normal[idx:]
    err = fs-task.reference_hz
    counts = live.sum(axis=1)
    mean_frequency = np.sum(fs*live, axis=1)/counts
    sync = (fs-mean_frequency[:, None])*live
    n = fs.shape[1]
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    sync_ise = float(integ((sync**2).sum(axis=1), ts))
    displacement = theta-theta[0]
    displacement_spread = (np.where(all_live, displacement, -np.inf).max(axis=1)
                           -np.where(all_live, displacement, np.inf).min(axis=1))
    slip_rows = np.flatnonzero(displacement_spread >= 2*np.pi)
    detected = float(t[slip_rows[0]]) if len(slip_rows) else None
    slip = first_slip_s if first_slip_s is not None else detected
    survived = slip is None
    normal = occupancy_normal
    # Fixed left-end quadrature for occupancy; does not interpolate booleans.
    abnormal_s = float(np.sum(np.diff(ts)*(~occupancy[:-1])))
    complete = t[-1] >= task.end_s-1e-8
    unsafe = safety_mask(trace, task)
    safety_rows = np.flatnonzero(unsafe)
    safety_pass = not len(safety_rows)
    recovered = bool(complete and survived and cleared and safety_pass and normal[-1]
                     and t[-1]-max(t[0], start_s) >= task.confirmation_s-1e-9)
    unsettled = np.flatnonzero(~normal[idx:])
    settled = None
    if recovered:
        k = idx + (int(unsettled[-1])+1 if len(unsettled) else 0)
        settled = max(0., float(t[k]-start_s)) if len(unsettled) else 0.
    rocof = {}
    for window in (.02, .1):
        eligible = ts >= ts[0]+window-1e-9
        if eligible.any():
            now = ts[eligible]
            old = np.stack([np.interp(now-window, ts, fs[:, i]) for i in range(n)], axis=1)
            rocof[str(window)] = float(np.max(np.where(live[eligible], np.abs(fs[eligible]-old), 0.))/window)
        else:
            rocof[str(window)] = None
    reason = "pole_slip" if not survived else "safety_failure" if not safety_pass else "incomplete" if not complete else "success" if recovered else "timeout_unsettled"
    first_entry = np.flatnonzero(occupancy)
    departures = np.flatnonzero(normal[:-1] & ~normal[1:])
    first_safety_s = float(t[safety_rows[0]]) if len(safety_rows) else None
    power = trace.power_w[idx:]/1e6
    power_final = trace.power_w[t >= max(t[idx], t[-1]-task.confirmation_s)].mean(axis=0)/1e6
    return dict(metrics_version="v1", start_s=float(start_s), end_s=float(t[-1]),
                requested_end_s=task.end_s, censoring_horizon_s=task.end_s-start_s,
                nadir_hz=float(np.where(live, fs, np.inf).min()), zenith_hz=float(np.where(live, fs, -np.inf).max()),
                min_operating_sources=int(counts.min()),
                max_frequency_error_hz=float(np.where(live, np.abs(err), 0.).max()),
                frequency_iae_hz_s=float(integ((np.abs(err)*live).sum(axis=1), ts)),
                frequency_ise_hz2_s=float(integ((err**2*live).sum(axis=1), ts)),
                synchronization_ise_hz2_s=sync_ise,
                synchronization_mean_ise_hz2_s=float(integ((sync**2).sum(axis=1)/counts, ts)),
                pairwise_ise_hz2_s=float(integ(2*counts*(sync**2).sum(axis=1), ts)),
                pairwise_mean_ise_hz2_s=float(integ(np.divide(2*(sync**2).sum(axis=1), counts-1,
                    out=np.zeros(len(counts)), where=counts>1), ts)),
                max_frequency_spread_hz=float((np.where(live, fs, -np.inf).max(axis=1)-np.where(live, fs, np.inf).min(axis=1)).max()),
                rocof_hz_s=rocof, abnormal_time_s=abnormal_s,
                first_entry_time_s=float(ts[first_entry[0]]-start_s) if len(first_entry) else None,
                relapse_count=int(np.sum(t[departures+1] >= start_s)),
                power_peak_to_peak_mw=np.ptp(power, axis=0).tolist(),
                power_rms_about_final_mean_mw=np.sqrt(np.mean((power-power_final)**2, axis=0)).tolist(),
                power_total_variation_mw=float(np.abs(np.diff(power, axis=0)).sum()),
                safety_pass=bool(safety_pass), first_safety_failure_s=first_safety_s,
                voltage_proxy_min_v=float(trace.voltage_v.min()) if trace.voltage_v is not None else None,
                source_current_rms_max_a=float(trace.current_rms_a.max()) if trace.current_rms_a is not None else None,
                settled_time_s=settled, survived=bool(survived and complete),
                recovered=recovered, first_slip_s=slip, reason=reason)
