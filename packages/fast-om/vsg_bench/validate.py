"""Compare source-frequency and relative-angle trajectories with declared gates."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .specs import ScenarioSpec


def compare(reference: Path, candidate: Path, output: Path, frequency_hz: float = .001,
            angle_deg: float = .1, contact_time_s: float = .00011) -> dict:
    if not np.isfinite([frequency_hz, angle_deg, contact_time_s]).all() or min(frequency_hz, angle_deg, contact_time_s) <= 0:
        raise ValueError("Precision gates must be positive")
    with np.load(reference/"signals.npz") as data:
        r = dict(data)
    with np.load(candidate/"signals.npz") as data:
        c = dict(data)
    rs, cs = (ScenarioSpec.read(p/"scenario.json").to_dict() for p in (reference, candidate))
    # Integration precision is intentionally allowed to differ; physics isn't.
    rs.pop("integration_s", None)
    cs.pop("integration_s", None)
    if rs != cs:
        raise ValueError("Physical scenarios differ")
    if c["time"][0] < r["time"][0]-1e-8 or c["time"][-1] > r["time"][-1]+1e-8:
        raise ValueError("Reference does not cover candidate's time interval")
    rf = np.stack([np.interp(c["time"], r["time"], f) for f in r["frequency"].T], axis=-1)
    relative = r["theta"]-r["theta"][:, :1]
    rt = np.stack([np.interp(c["time"], r["time"], a) for a in relative.T], axis=-1)
    frequency = float(np.abs(c["frequency"]-rf).max())
    ractive = r.get("active_agents", np.ones_like(r["frequency"], bool))
    cactive = c.get("active_agents", np.ones_like(c["frequency"], bool))
    indices = np.clip(np.searchsorted(r["time"], c["time"]+1e-8, side="right")-1, 0, len(r["time"])-1)
    if not np.array_equal(cactive, ractive[indices]):
        raise ValueError("Operating source histories differ")
    operating_frequency = float(np.where(cactive, np.abs(c["frequency"]-rf), 0.).max())
    angle = float(np.abs(c["theta"]-c["theta"][:, :1]-rt).max()*180/np.pi)
    rr = json.loads((reference/"result.json").read_text())
    cr = json.loads((candidate/"result.json").read_text())
    if rr["controller"] != cr["controller"]:
        raise ValueError("Control profiles differ; this is not a backend precision comparison")
    if rr.get("checkpoint_sha256") != cr.get("checkpoint_sha256"):
        raise ValueError("Frozen checkpoints differ")
    contact_error, contact_pass = None, True
    fault = next((e for e in rs["events"] if e["kind"] == "three_phase_ground_fault"), None)
    if fault:
        def contacts(result):
            rows = [e for e in result.get("event_log", [])
                    if e.get("event_id") == fault["event_id"] and "actual_open_s" in e]
            value = rows[0]["actual_open_s"] if len(rows) == 1 else result.get("native_open_s")
            if value is None or len(value) != 3 or not np.isfinite(value).all():
                raise ValueError("Fault precision comparison requires three actual contact times")
            return np.asarray(value, float)
        ropen, copen = contacts(rr), contacts(cr)
        status_equal = bool(np.array_equal(ropen >= 0, copen >= 0))
        opened = (ropen >= 0) & (copen >= 0)
        contact_error = float(np.max(np.abs(ropen[opened]-copen[opened]), initial=0.))
        contact_pass = status_equal and contact_error < contact_time_s
    same = all(rr[k] == cr[k] for k in ("survived", "recovered"))
    report = dict(reference=str(reference), candidate=str(candidate),
                  max_frequency_error_hz=frequency, max_relative_angle_error_deg=angle,
                  max_operating_frequency_error_hz=operating_frequency,
                  frequency_gate_hz=frequency_hz, angle_gate_deg=angle_deg, same_outcome=same,
                  max_actual_contact_time_error_s=contact_error, actual_contact_time_gate_s=contact_time_s,
                  actual_contact_gate_passed=contact_pass,
                  passed=frequency < frequency_hz and angle < angle_deg and same and contact_pass,
                  scope="recorded_decision_samples_no_claim_about_unobserved_peak_current")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frequency-hz", type=float, default=.001)
    parser.add_argument("--angle-deg", type=float, default=.1)
    parser.add_argument("--contact-time-s", type=float, default=.00011)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate, args.output, args.frequency_hz, args.angle_deg, args.contact_time_s)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
