#!/usr/bin/env python3
"""Reproduce the corrected 10.7 s fault and compare native solver settings.

The source build and its original result are immutable inputs. Each run has a
separate output directory; ``run`` is restartable and never overwrites a CSV.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/network_F0_20_mask_corrected_20261009"
OUTPUT = ROOT / "results/corrected_fault_precision_speed"
SOURCE_CSV = BUILD / "VSG39.FaultCase_res.csv"
BINARY = BUILD / "VSG39.FaultCase"
INIT = BUILD / "VSG39.FaultCase_init.xml"
CASES = (("tol1e-6_step1e-4", 1e-6, 1e-4),
         ("tol1e-5_step1e-4", 1e-5, 1e-4),
         ("tol1e-4_step1e-4", 1e-4, 1e-4),
         ("tol1e-4_step2e-4", 1e-4, 2e-4),
         ("tol1e-4_step5e-4", 1e-4, 5e-4),
         ("tol1e-3_step2e-4", 1e-3, 2e-4))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source() -> tuple[dict, list[int], list[str]]:
    run = json.loads((BUILD / "run.json").read_text())
    expected = {"status": "completed", "case": "F0", "stop_s": 20.0,
                "output_interval_s": 0.001, "max_step_s": 0.0001,
                "tolerance": 1e-6}
    for key, value in expected.items():
        if run.get(key) != value:
            raise ValueError(f"Source {key} differs: {run.get(key)}")
    if digest(SOURCE_CSV) != run["result_csv_sha256"]:
        raise ValueError("Original result hash differs from frozen run.json")
    controls = json.loads((BUILD / "source_snapshot/controls.json").read_text())
    machines = sorted(controls["machines"], key=lambda m: m["index"])
    if [m["index"] for m in machines] != list(range(1, 11)):
        raise ValueError("Expected DG1..DG10")
    ids = [m["sid"] for m in machines]
    columns = (["time"] + [f"control_{sid}.{field}" for field in ("omega", "theta") for sid in ids]
               + [f"fault_2725.{field}[{phase}]"
                  for field in ("actualOpenTime", "iFault") for phase in range(1, 4)])
    return run, ids, columns


def freeze_baseline(run: dict, columns: list[str]) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target = OUTPUT / "original_baseline.csv"
    meta_path = OUTPUT / "baseline.json"
    if target.exists() or meta_path.exists():
        if not (target.exists() and meta_path.exists()):
            raise FileExistsError("Partial baseline files exist")
        meta = json.loads(meta_path.read_text())
        if digest(target) != meta["extracted_csv_sha256"]:
            raise ValueError("Extracted baseline hash differs")
        return
    frame = pd.read_csv(SOURCE_CSV, usecols=columns)
    if list(frame.columns) != columns:
        frame = frame[columns]
    temp = target.with_suffix(".tmp")
    frame.to_csv(temp, index=False, float_format="%.17g")
    temp.replace(target)
    meta = {"source_run_json": str(BUILD / "run.json"),
            "source_raw_csv": str(SOURCE_CSV),
            "source_raw_csv_sha256": run["result_csv_sha256"],
            "extracted_csv": str(target), "extracted_csv_sha256": digest(target),
            "source_binary_sha256": digest(BINARY), "source_init_xml_sha256": digest(INIT),
            "source_file_sha256": run["file_sha256"],
            "original_build_and_simulation_elapsed_wall_s": run["elapsed_wall_s"],
            "original_rows": len(frame), "columns": columns,
            "extracted_utc": datetime.now(timezone.utc).isoformat()}
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")


def run_one(case: tuple[str, float, float], core: int, columns: list[str]) -> dict:
    label, tol, step = case
    path = OUTPUT / label
    path.mkdir(parents=True, exist_ok=True)
    csv_path = path / "trajectory.csv"
    meta_path = path / "run.json"
    if csv_path.exists() or meta_path.exists():
        if not (csv_path.exists() and meta_path.exists()):
            raise FileExistsError(f"Partial run exists: {path}")
        old = json.loads(meta_path.read_text())
        if old.get("status") != "completed" or digest(csv_path) != old.get("trajectory_sha256"):
            raise FileExistsError(f"Incomplete run exists: {path}")
        return old
    regex = "|".join(re.escape(col) for col in columns[1:])
    command = [str(BINARY), f"-inputPath={BUILD}", f"-outputPath={path}",
               f"-r={csv_path}", "-outputFormat=csv", "-stopTime=20",
               "-stepSize=0.001", f"-tolerance={tol:g}", f"-maxStepSize={step:g}",
               "-override=faultOff=10.7", f"-variableFilter={regex}",
               "-output=faultOff,fault_2725.tOff"]
    meta = {"status": "running", "label": label, "relative_tolerance": tol,
            "max_step_s": step, "output_interval_s": 0.001, "stop_s": 20,
            "fault_on_s": 10, "fault_off_command_s": 10.7,
            "source_binary_sha256": digest(BINARY), "source_init_xml_sha256": digest(INIT),
            "source_raw_csv_sha256": json.loads((OUTPUT / "baseline.json").read_text())["source_raw_csv_sha256"],
            "cpu_affinity": core, "command": command,
            "started_utc": datetime.now(timezone.utc).isoformat()}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    with (path / "native.log").open("w") as log:
        result = subprocess.run(command, cwd=path, stdout=log, stderr=subprocess.STDOUT,
                                preexec_fn=lambda: os.sched_setaffinity(0, {core}))
    meta["elapsed_wall_s"] = time.monotonic() - start
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["native_exit_code"] = result.returncode
    log = (path / "native.log").read_text(errors="replace")
    meta["native_log_sha256"] = digest(path / "native.log")
    match = re.search(r"faultOff=([0-9.eE+-]+),fault_2725.tOff=([0-9.eE+-]+)", log)
    if match:
        meta["override_observed"] = {"faultOff": float(match.group(1)),
                                     "fault_2725.tOff": float(match.group(2))}
    if result.returncode == 0 and "The simulation finished successfully" in log and csv_path.exists():
        head = pd.read_csv(csv_path, nrows=0).columns.tolist()
        if set(columns).issubset(head) and match and all(abs(float(v) - 10.7) < 1e-9 for v in match.groups()):
            meta["status"] = "completed"
            meta["trajectory_sha256"] = digest(csv_path)
            meta["trajectory_bytes"] = csv_path.stat().st_size
    if meta["status"] != "completed":
        meta["status"] = "failed"
        meta["log_tail"] = "\n".join(log.splitlines()[-20:])
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"case": label, "status": meta["status"], "wall_s": meta["elapsed_wall_s"]}), flush=True)
    if meta["status"] != "completed":
        raise RuntimeError(f"{label} failed: {meta['log_tail']}")
    return meta


def grid_data(path: Path, columns: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    frame = pd.read_csv(path, usecols=columns)
    if not set(columns).issubset(frame.columns):
        raise ValueError(f"Missing signals: {path}")
    frame = frame[columns]
    raw_rows = len(frame)
    t_raw = frame.time.to_numpy(dtype=float)
    if not np.all(np.isfinite(frame.to_numpy(dtype=float))) or np.any(np.diff(t_raw) < -1e-10):
        raise ValueError(f"Nonfinite or decreasing trajectory: {path}")
    # Events occasionally introduce two rows separated only by solver roundoff.
    # Rounding to nanoseconds then keeping the final row gives the post-event state.
    frame["time"] = np.round(t_raw, 9)
    frame = frame.drop_duplicates("time", keep="last")
    t = frame.time.to_numpy(dtype=float)
    if not (t[0] <= 1e-9 and t[-1] >= 20 - 1e-9 and np.all(np.diff(t) > 0)):
        raise ValueError(f"Incomplete or nonunique trajectory: {path}")
    grid = np.arange(20001, dtype=float) * 0.001
    if grid[0] < t[0] - 1e-9 or grid[-1] > t[-1] + 1e-9:
        raise ValueError(f"Grid outside trajectory support: {path}")
    # Explicitly identify any missing output-grid points before interpolation.
    nearest = np.minimum(np.searchsorted(t, grid), len(t) - 1)
    near_left = np.maximum(nearest - 1, 0)
    missing = np.minimum(abs(t[nearest] - grid), abs(t[near_left] - grid)) > 1e-8
    if np.any(missing):
        raise ValueError(f"Missing {int(missing.sum())} 1 ms output samples: {path}")
    values = np.column_stack([np.interp(grid, t, frame[col].to_numpy(dtype=float)) for col in columns[1:]])
    return grid, values, {"raw_rows": raw_rows, "unique_rows": len(frame),
                          "interpolated_grid_points": int(missing.sum()),
                          "time_start_s": float(t[0]), "time_end_s": float(t[-1])}


def metrics(grid: np.ndarray, data: np.ndarray, ids: list[int]) -> dict:
    freq = data[:, :10] / (2 * math.pi)
    theta = data[:, 10:20]
    dg2_pu = freq[:, 1] / 60
    last5 = grid >= 15
    post = grid >= 10
    first = int(round(9.9 / 0.001))
    first_slip = None
    for i in range(10):
        for j in range(i + 1, 10):
            rel = theta[:, i] - theta[:, j]
            crossing = np.flatnonzero((grid >= 9.9) & (abs(rel - rel[first]) >= 2 * math.pi))
            if len(crossing):
                candidate = (float(grid[crossing[0]]), f"DG{i+1}-DG{j+1}")
                if first_slip is None or candidate[0] < first_slip[0]:
                    first_slip = candidate
    peaks, _ = find_peaks(dg2_pu[last5], prominence=0.001, distance=100)
    peak_t = grid[last5][peaks]
    return {"actual_open_time_s": {str(i + 1): float(data[-1, 20 + i]) for i in range(3)},
            "dg2_postfault_peak_to_peak_pu": float(np.ptp(dg2_pu[post])),
            "dg2_last5_min_pu": float(np.min(dg2_pu[last5])),
            "dg2_last5_max_pu": float(np.max(dg2_pu[last5])),
            "dg2_last5_peak_to_peak_pu": float(np.ptp(dg2_pu[last5])),
            "dg2_last5_peak_times_s": peak_t.tolist(),
            "dg2_last5_peak_period_mean_s": float(np.mean(np.diff(peak_t))) if len(peak_t) > 1 else None,
            "first_prefault_9p9_pairwise_360_time_s": first_slip[0] if first_slip else None,
            "first_prefault_9p9_pairwise_360_pair": first_slip[1] if first_slip else None}


def compare(base: np.ndarray, actual: np.ndarray, grid: np.ndarray,
            base_metrics: dict, actual_metrics: dict) -> dict:
    delta_hz = (actual[:, :10] - base[:, :10]) / (2 * math.pi)
    dg2_delta_pu = delta_hz[:, 1] / 60
    post = grid >= 10
    last5 = grid >= 15
    result = {}
    for label, mask in (("full_0_20", np.ones(len(grid), dtype=bool)),
                        ("postfault_10_20", post), ("last5_15_20", last5)):
        difference = delta_hz[mask]
        result[label] = {"ten_machine_rmse_hz": float(np.sqrt(np.mean(difference ** 2))),
                         "ten_machine_max_abs_hz": float(np.max(abs(difference))),
                         "dg2_rmse_pu": float(np.sqrt(np.mean(dg2_delta_pu[mask] ** 2))),
                         "dg2_max_abs_pu": float(np.max(abs(dg2_delta_pu[mask]))),
                         "per_machine_rmse_hz": np.sqrt(np.mean(difference ** 2, axis=0)).tolist(),
                         "per_machine_max_abs_hz": np.max(abs(difference), axis=0).tolist()}
    denom = base_metrics["dg2_postfault_peak_to_peak_pu"]
    result["dg2_postfault_curve_match_percent"] = float(np.clip(
        100 * (1 - result["postfault_10_20"]["dg2_rmse_pu"] / denom), 0, 100))
    result["match_definition"] = "100*(1 - postfault DG2 RMSE pu / original baseline postfault DG2 peak-to-peak pu), clipped to [0,100]"
    result["actual_open_delta_s"] = {phase: actual_metrics["actual_open_time_s"][phase]
                                     - base_metrics["actual_open_time_s"][phase] for phase in ("1", "2", "3")}
    ref_peaks = np.asarray(base_metrics["dg2_last5_peak_times_s"])
    run_peaks = np.asarray(actual_metrics["dg2_last5_peak_times_s"])
    result["dg2_last5_peak_period_delta_s"] = (
        actual_metrics["dg2_last5_peak_period_mean_s"] - base_metrics["dg2_last5_peak_period_mean_s"]
        if actual_metrics["dg2_last5_peak_period_mean_s"] is not None
        and base_metrics["dg2_last5_peak_period_mean_s"] is not None else None)
    result["dg2_last5_peak_time_mean_abs_delta_s"] = (
        float(np.mean(abs(run_peaks - ref_peaks))) if len(run_peaks) == len(ref_peaks) and len(ref_peaks)
        else None)
    result["dg2_last5_peak_count_delta"] = int(len(run_peaks) - len(ref_peaks))
    a = actual_metrics["first_prefault_9p9_pairwise_360_time_s"]
    b = base_metrics["first_prefault_9p9_pairwise_360_time_s"]
    result["first_360_time_delta_s"] = a - b if a is not None and b is not None else None
    return result


def analyze(ids: list[int], columns: list[str]) -> None:
    base_meta = json.loads((OUTPUT / "baseline.json").read_text())
    base_grid, base_data, base_grid_info = grid_data(OUTPUT / "original_baseline.csv", columns)
    base_metrics = metrics(base_grid, base_data, ids)
    summary = {"status": "completed", "scope": "same corrected native binary; MATLAB numerical trajectory unavailable",
               "baseline": {**base_meta, "grid": base_grid_info, "metrics": base_metrics},
               "grid": "0..20 s, 1 ms, right-continuous duplicate event samples, no extrapolation or time shift",
               "timing_scope": "six simulations run concurrently, each with one distinct CPU core; wall times include native startup and filtered CSV write",
               "cases": {}}
    for label, tol, step in CASES:
        path = OUTPUT / label
        meta = json.loads((path / "run.json").read_text())
        if meta.get("status") != "completed" or digest(path / "trajectory.csv") != meta["trajectory_sha256"]:
            raise ValueError(f"Incomplete or modified result: {path}")
        grid, data, grid_info = grid_data(path / "trajectory.csv", columns)
        own = metrics(grid, data, ids)
        similarity = compare(base_data, data, grid, base_metrics, own)
        summary["cases"][label] = {"relative_tolerance": tol, "max_step_s": step,
                                   "wall_s": meta["elapsed_wall_s"],
                                   "run_json": str(path / "run.json"),
                                   "trajectory_sha256": meta["trajectory_sha256"],
                                   "grid": grid_info, "metrics": own,
                                   "comparison_to_original": similarity}
    fair = summary["cases"][CASES[0][0]]["wall_s"]
    for result in summary["cases"].values():
        result["speedup_vs_fair_native_baseline"] = fair / result["wall_s"]
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(OUTPUT / "summary.json")


def plot(columns: list[str]) -> None:
    grid, base, _ = grid_data(OUTPUT / "original_baseline.csv", columns)
    variants = {}
    for label, _, _ in CASES[1:]:
        other_grid, data, _ = grid_data(OUTPUT / label / "trajectory.csv", columns)
        if not np.array_equal(grid, other_grid):
            raise ValueError("Time grids differ")
        variants[label] = data
    for lo, hi, suffix in ((0, 20, "full"), (15, 20, "last5")):
        selected = (grid >= lo) & (grid <= hi)
        fig, (ax, error_ax) = plt.subplots(2, 1, figsize=(13, 7), sharex=True,
                                           gridspec_kw={"height_ratios": [3, 1]})
        ax.plot(grid[selected], base[selected, 1] / (2 * math.pi * 60),
                color="black", linewidth=1.6, label="Original corrected baseline", zorder=9)
        for label, data in variants.items():
            pu = data[:, 1] / (2 * math.pi * 60)
            delta = pu - base[:, 1] / (2 * math.pi * 60)
            ax.plot(grid[selected], pu[selected], linewidth=0.85, alpha=0.8, label=label)
            error_ax.plot(grid[selected], delta[selected], linewidth=0.85, label=label)
        ax.set_ylabel("DG2 frequency (pu)")
        error_ax.set_ylabel("Difference (pu)")
        error_ax.set_xlabel("Time (s)")
        ax.set_title("Corrected fault 10.7 s: solver precision comparison")
        ax.grid(alpha=0.25)
        error_ax.grid(alpha=0.25)
        ax.legend(ncol=3, fontsize=8)
        fig.tight_layout()
        target = OUTPUT / f"dg2_precision_{suffix}.png"
        fig.savefig(target, dpi=160)
        plt.close(fig)
        print(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "baseline", "analyze", "plot"), nargs="?", default="run")
    args = parser.parse_args()
    run, _, columns = source()
    freeze_baseline(run, columns)
    if args.action == "baseline":
        return
    if args.action == "analyze":
        _, ids, _ = source()
        analyze(ids, columns)
        return
    if args.action == "plot":
        plot(columns)
        return
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < len(CASES):
        raise RuntimeError(f"Need six CPU cores, available {cpus}")
    with ThreadPoolExecutor(max_workers=len(CASES)) as pool:
        jobs = [pool.submit(run_one, case, cpu, columns) for case, cpu in zip(CASES, cpus)]
        for future in as_completed(jobs):
            future.result()


if __name__ == "__main__":
    main()
