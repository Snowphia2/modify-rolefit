"""Compare canonical EMT CSV files without time shifting or inferred bases.

Usage: python compare_reference.py --reference data/reference/L10 \
    --candidate results/L10 --output reports/L10_comparison.json
Both directories contain signals.csv and metadata.json. The metadata must state
the same case and initialization mode. Candidate thresholds are reported only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np


def load_run(directory: Path) -> tuple[dict, np.ndarray, dict[str, np.ndarray]]:
    metadata_path = directory / "metadata.json"
    csv_path = directory / "signals.csv"
    if not metadata_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(f"Missing metadata.json or signals.csv in {directory}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") != "completed":
        raise ValueError(f"Run is not completed: {directory}")
    digest = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    if metadata.get("csv_sha256") != digest:
        raise ValueError(f"CSV checksum mismatch: {directory}")
    with csv_path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or reader.fieldnames[0] != "time_s":
            raise ValueError(f"time_s must be the first column: {csv_path}")
        names = reader.fieldnames
        rows = list(reader)
    if len(rows) < 2:
        raise ValueError(f"At least two samples required: {csv_path}")
    data = {name: np.array([float(row[name]) for row in rows]) for name in names}
    time = data.pop("time_s")
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise ValueError(f"Time must increase strictly: {csv_path}")
    for name, values in data.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Nonfinite signal {name}: {csv_path}")
    return metadata, time, data


def error_stats(reference: np.ndarray, candidate: np.ndarray, base: float | None = None) -> dict:
    difference = candidate - reference
    result = {
        "rmse": float(np.sqrt(np.mean(difference**2))),
        "max_abs": float(np.max(np.abs(difference))),
        "mean_abs": float(np.mean(np.abs(difference))),
        "bias": float(np.mean(difference)),
        "samples": int(len(reference)),
    }
    if base is not None:
        if not math.isfinite(base) or base <= 0:
            raise ValueError("Normalization base must be positive and finite")
        result["base"] = base
        result["normalized_rmse"] = result["rmse"] / base
        result["normalized_max_abs"] = result["max_abs"] / base
    return result


def moving_average(time: np.ndarray, values: np.ndarray, period: float) -> np.ndarray:
    """Centered time integral; NaN where a full 60 Hz cycle is unavailable."""
    integral = np.r_[0.0, np.cumsum(np.diff(time) * (values[:-1] + values[1:]) / 2)]
    lo, hi = time - period / 2, time + period / 2
    result = np.full(len(time), np.nan)
    valid = (lo >= time[0]) & (hi <= time[-1])
    result[valid] = (np.interp(hi[valid], time, integral) -
                     np.interp(lo[valid], time, integral)) / period
    return result


def window_masks(time: np.ndarray, case: str) -> dict[str, np.ndarray]:
    if case.startswith("L"):
        limits = {"pre_step": (0, 1), "post_0_2s": (1, 3),
                  "post_2_5s": (3, 6), "post_5_10s": (6, 11)}
    elif case == "F0":
        limits = {"pre_fault": (0, 10), "fault": (10, 10.7),
                  "recovery": (10.7, 20)}
    else:
        limits = {"full": (0, float(time[-1]))}
    masks = {}
    for name, (start, end) in limits.items():
        # The final endpoint belongs to the final window only.
        mask = (time >= start) & (time < end if end < time[-1] else time <= end)
        if np.any(mask):
            masks[name] = mask
    return masks


def get_base(bases: dict, name: str) -> float | None:
    if name in bases:
        return float(bases[name])
    match = re.match(r"(vsg\d{2}|bus\d{2})_", name)
    if match and match.group(1) in bases:
        return float(bases[match.group(1)])
    return None


def threshold_observations(metrics: dict, thresholds: dict) -> dict:
    """Show candidate-limit exceedances without issuing a pass certificate."""
    checks = {}
    rules = (
        (r"vsg\d{2}_frequency_hz$", "frequency_max_abs_hz", "max_abs"),
        (r"vsg\d{2}_relative_angle_deg$", "relative_angle_max_abs_deg", "max_abs"),
        (r"(?:bus\d{2}_vllabc|vsg\d{2}_vabc)_v_[abc]_rms$",
         "voltage_rms_max_abs_per_nominal", "normalized_max_abs"),
        (r"vsg\d{2}_[pq]_(?:w|var)_cycle_mean$",
         "power_cycle_mean_rmse_per_fixed_base", "normalized_rmse"),
    )
    for name, windows in metrics.items():
        for pattern, limit_key, statistic in rules:
            if not re.fullmatch(pattern, name) or limit_key not in thresholds:
                continue
            limit = float(thresholds[limit_key])
            for window, values in windows.items():
                observed = values.get(statistic)
                checks[f"{name}/{window}"] = {
                    "limit_key": limit_key,
                    "statistic": statistic,
                    "observed": observed,
                    "limit": limit,
                    "exceeded": observed > limit if observed is not None else None,
                    "reason": None if observed is not None else "fixed base absent",
                }
            break
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bases", type=Path, help="Fixed normalization bases in canonical units")
    parser.add_argument("--thresholds", type=Path, help="JSON with status=frozen for acceptance")
    args = parser.parse_args()

    ref_meta, ref_time, ref = load_run(args.reference)
    cand_meta, cand_time, cand = load_run(args.candidate)
    for key in ("case_id", "initialization_mode", "source_slx_sha256",
                "source_data_sha256", "units", "event_sample_selection"):
        if key not in ref_meta or key not in cand_meta:
            raise ValueError(f"Required metadata absent: {key}")
        if ref_meta.get(key) != cand_meta.get(key):
            raise ValueError(f"{key} mismatch; comparable provenance and units required")
    case = ref_meta["case_id"]
    if case.startswith("L"):
        keys = ("source_load_sid", "switch_time_s", "breaker_initial_state",
                "breaker_ron_ohm", "breaker_rs_ohm", "breaker_cs_f",
                "breaker_open_effective_ohm", "breaker_closed_effective_ohm")
        ref_step = ref_meta.get("load_step", {})
        cand_step = cand_meta.get("load_step", {})
        for key in keys:
            if key not in ref_step or key not in cand_step:
                raise ValueError(f"Missing load-step metadata: {key}")
            left, right = ref_step[key], cand_step[key]
            equal = (math.isclose(float(left), float(right), rel_tol=1e-12)
                     if isinstance(left, (int, float)) and isinstance(right, (int, float))
                     else left == right)
            if not equal:
                raise ValueError(f"Load-step metadata mismatch: {key}")
    if cand_time[0] > ref_time[0] or cand_time[-1] < ref_time[-1]:
        raise ValueError("Candidate does not cover the complete reference time range")
    if set(ref) != set(cand):
        missing = sorted(set(ref) - set(cand))
        extra = sorted(set(cand) - set(ref))
        raise ValueError(f"Signal set mismatch: missing={missing}, extra={extra}")
    if not np.all(np.diff(ref_time) <= 1.01e-4):
        raise ValueError("Reference output spacing exceeds 101 microseconds")
    aligned = {name: np.interp(ref_time, cand_time, values) for name, values in cand.items()}
    bases = json.loads(args.bases.read_text(encoding="utf-8")) if args.bases else {}
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8")) if args.thresholds else {}
    masks = window_masks(ref_time, case)
    metrics: dict[str, dict] = {}

    def record(name: str, a: np.ndarray, b: np.ndarray, base: float | None = None) -> None:
        valid = np.isfinite(a) & np.isfinite(b)
        metrics[name] = {}
        for window, mask in masks.items():
            selected = valid & mask
            if np.count_nonzero(selected) < 2:
                continue
            metrics[name][window] = error_stats(a[selected], b[selected], base)

    for name in sorted(ref):
        record(name, ref[name], aligned[name], get_base(bases, name))
    for i in range(1, 11):
        prefix = f"vsg{i:02d}_"
        omega = prefix + "omega_rad_s"
        theta = prefix + "theta_rad"
        if omega in ref:
            record(prefix + "frequency_hz", ref[omega] / (2 * np.pi),
                   aligned[omega] / (2 * np.pi))
        if theta in ref:
            ra = np.unwrap(ref[theta]); ca = np.unwrap(aligned[theta])
            record(prefix + "absolute_angle_deg", np.rad2deg(ra), np.rad2deg(ca))
            if "vsg01_theta_rad" in ref:
                r0 = np.unwrap(ref["vsg01_theta_rad"])
                c0 = np.unwrap(aligned["vsg01_theta_rad"])
                record(prefix + "relative_angle_deg", np.rad2deg(ra - r0),
                       np.rad2deg(ca - c0))
    period = 1 / 60
    for prefix in [*(f"bus{i:02d}" for i in range(1, 40)),
                   *(f"vsg{i:02d}" for i in range(1, 11))]:
        for kind in ("vabc_v", "vllabc_v", "iabc_a"):
            for phase in "abc":
                name = f"{prefix}_{kind}_{phase}"
                if name not in ref:
                    continue
                r = np.sqrt(np.maximum(0, moving_average(ref_time, ref[name]**2, period)))
                c = np.sqrt(np.maximum(0, moving_average(ref_time, aligned[name]**2, period)))
                record(name + "_rms", r, c, get_base(bases, name + "_rms"))
    for i in range(1, 11):
        for quantity in ("p_w", "q_var"):
            name = f"vsg{i:02d}_{quantity}"
            if name in ref:
                record(name + "_cycle_mean",
                       moving_average(ref_time, ref[name], period),
                       moving_average(ref_time, aligned[name], period),
                       get_base(bases, name + "_cycle_mean"))

    acceptance = "unassessed"
    if thresholds:
        acceptance = "thresholds_not_frozen"
        if thresholds.get("status") == "frozen":
            # A frozen file is a declaration for review. Automated acceptance
            # requires per-metric bases and explicit limits for all signals.
            acceptance = "frozen_thresholds_supplied_manual_review_required"
    report = {
        "case_id": case,
        "reference_csv_sha256": ref_meta["csv_sha256"],
        "candidate_csv_sha256": cand_meta["csv_sha256"],
        "reference_source_slx_sha256": ref_meta.get("source_slx_sha256"),
        "initialization_mode": ref_meta.get("initialization_mode"),
        "alignment": "physical time only; candidate linearly interpolated to reference timestamps",
        "cycle_window_s": period,
        "acceptance": acceptance,
        "thresholds": thresholds,
        "threshold_observations": threshold_observations(metrics, thresholds),
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; acceptance={acceptance}; {len(metrics)} signal groups")


if __name__ == "__main__":
    main()
