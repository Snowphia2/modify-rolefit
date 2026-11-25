#!/usr/bin/env python3
"""Sweep three-phase fault duration with the frozen native VSG39.FaultCase binary.

The output is a numerical candidate. It does not certify MATLAB/SPS parity.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/network_F0_20_final_v2"
BINARY = BUILD / "VSG39.FaultCase"
INIT = BUILD / "VSG39.FaultCase_init.xml"
BASELINE = BUILD / "run.json"
OUTPUT = ROOT / "results/fault_cct_native"
SLIP_RAD = 2 * math.pi


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def key(duration: float) -> str:
    return f"d_{duration:.3f}".replace(".", "p")


def source_info() -> dict:
    if not BINARY.is_file() or not INIT.is_file() or not BASELINE.is_file():
        raise FileNotFoundError("Frozen F0 build is incomplete")
    baseline = json.loads(BASELINE.read_text())
    if baseline.get("status") != "completed" or baseline.get("case") != "F0":
        raise ValueError("Frozen F0 baseline is not completed")
    component = baseline["file_sha256"]["modelica/VSG39/Components.mo"]
    expected = "456bea7aec4dab50ac0d7252dab4f69ba57ebec90dd31cfe0ce6240da603115c"
    if component != expected:
        raise ValueError("Frozen component hash differs from final_v2")
    return {"binary_sha256": sha256_file(BINARY), "init_xml_sha256": sha256_file(INIT),
            "source_file_sha256": baseline["file_sha256"],
            "baseline_run_json": str(BASELINE)}


def names() -> tuple[list[str], str]:
    controls = json.loads((BUILD / "source_snapshot/controls.json").read_text())
    machines = sorted(controls["machines"], key=lambda item: item["index"])
    if len(machines) != 10:
        raise ValueError("Expected ten VSG machines")
    columns = [f"control_{m['sid']}.{quantity}" for m in machines for quantity in ("omega", "theta")]
    columns += [f"fault_2725.{quantity}[{phase}]"
                for quantity in ("actualOpenTime", "iFault") for phase in range(1, 4)]
    regex = "|".join(re.escape(name) for name in columns)
    return columns, regex


def analyze_csv(path: Path, columns: list[str], fault_off: float, stop: float) -> dict:
    samples: dict[float, dict[str, float]] = {}
    row_count = 0
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        actual = set(reader.fieldnames or [])
        missing = sorted(set(columns) - actual)
        if missing:
            raise ValueError(f"Missing result columns: {missing}")
        previous = -math.inf
        for row in reader:
            t = float(row["time"])
            values = {name: float(row[name]) for name in columns}
            if not math.isfinite(t) or not all(math.isfinite(value) for value in values.values()):
                raise ValueError("Nonfinite time or signal")
            if t < previous:
                raise ValueError("Time decreased")
            samples[t] = values  # Last row at an event time is the post-event sample.
            previous = t
            row_count += 1
    times = sorted(samples)
    if len(times) < 2 or abs(times[0]) > 1e-10 or abs(times[-1] - stop) > 1e-8:
        raise ValueError(f"Incomplete time range: {times[0] if times else None}..{times[-1] if times else None}")
    machine_ids = [name.removeprefix("control_").removesuffix(".theta")
                   for name in columns if name.endswith(".theta")]
    if len(machine_ids) != 10:
        raise ValueError("Expected ten theta columns")
    after_fault = [t for t in times if t >= 10]
    final_window = [t for t in times if t >= stop - 5]
    if len(after_fault) < 2 or len(final_window) < 2:
        raise ValueError("Fault or five-second recovery window is too short")
    relative_span_deg: dict[str, float] = {}
    post_fault_span_deg: dict[str, float] = {}
    relative_drift_last5_deg: dict[str, float] = {}
    for first, second in combinations(machine_ids, 2):
        pair = f"{first}-{second}"
        def relative(t: float) -> float:
            row = samples[t]
            return row[f"control_{first}.theta"] - row[f"control_{second}.theta"]
        relative_values = [relative(t) for t in times]
        relative_span_deg[pair] = math.degrees(max(relative_values) - min(relative_values))
        post_values = [relative(t) for t in after_fault]
        post_fault_span_deg[pair] = math.degrees(max(post_values) - min(post_values))
        start = relative(final_window[0])
        relative_drift_last5_deg[pair] = max(abs(math.degrees(relative(t) - start)) for t in final_window)
    spreads_hz = []
    pairwise_gaps_hz = []
    means_hz = []
    frequency_limits_hz = {sid: [math.inf, -math.inf] for sid in machine_ids}
    for t in final_window:
        frequencies = [samples[t][f"control_{sid}.omega"]/(2*math.pi) for sid in machine_ids]
        for sid, frequency in zip(machine_ids, frequencies):
            limits = frequency_limits_hz[sid]
            limits[0] = min(limits[0], frequency)
            limits[1] = max(limits[1], frequency)
        mean = sum(frequencies)/len(frequencies)
        means_hz.append(mean)
        spreads_hz.append(max(abs(f - mean) for f in frequencies))
        pairwise_gaps_hz.append(max(frequencies) - min(frequencies))
    actual_open = {str(phase): samples[times[-1]][f"fault_2725.actualOpenTime[{phase}]" ]
                   for phase in range(1, 4)}
    contacts_opened_after_command = all(t >= fault_off - 1e-6 for t in actual_open.values())
    slip = max(relative_span_deg.values()) >= 360
    max_spread = max(spreads_hz)
    max_pairwise_gap = max(pairwise_gaps_hz)
    max_angle_drift = max(relative_drift_last5_deg.values())
    common_drift = max(means_hz) - min(means_hz)
    def window_frequency_metrics(window: list[float]) -> dict[str, float]:
        machine_frequencies = [
            [samples[t][f"control_{sid}.omega"]/(2*math.pi) for t in window]
            for sid in machine_ids
        ]
        return {
            "max_machine_range_hz": max(max(values) - min(values) for values in machine_frequencies),
            "max_pairwise_gap_hz": max(
                max(samples[t][f"control_{sid}.omega"]/(2*math.pi) for sid in machine_ids)
                - min(samples[t][f"control_{sid}.omega"]/(2*math.pi) for sid in machine_ids)
                for t in window
            ),
        }
    first_second = window_frequency_metrics([t for t in final_window if t < stop - 4])
    last_second = window_frequency_metrics([t for t in final_window if t >= stop - 1])
    synchronized = (contacts_opened_after_command and not slip and max_pairwise_gap < 0.01 and max_angle_drift < 0.5
                    and common_drift < 0.005)
    return {
        "rows_raw": row_count, "rows_unique": len(times), "time_end_s": times[-1],
        "actual_open_time_s": actual_open,
        "all_contacts_opened_after_command": contacts_opened_after_command,
        "relative_angle_span_deg_by_pair": relative_span_deg,
        "relative_angle_span_max_deg": max(relative_span_deg.values()),
        "post_fault_relative_angle_span_deg_by_pair": post_fault_span_deg,
        "post_fault_relative_angle_span_max_deg": max(post_fault_span_deg.values()),
        "relative_slip_360deg": slip,
        "last5_max_frequency_deviation_from_mean_hz": max_spread,
        "last5_max_pairwise_frequency_gap_hz": max_pairwise_gap,
        "last5_max_relative_angle_change_from_window_start_deg": max_angle_drift,
        "last5_common_frequency_range_hz": common_drift,
        "last5_common_frequency_mean_hz": sum(means_hz)/len(means_hz),
        "last5_common_frequency_min_hz": min(means_hz),
        "last5_common_frequency_max_hz": max(means_hz),
        "last5_common_frequency_start_hz": means_hz[0],
        "last5_common_frequency_end_hz": means_hz[-1],
        "last5_machine_frequency_range_hz": {
            sid: limits[1] - limits[0] for sid, limits in frequency_limits_hz.items()
        },
        "last5_max_machine_frequency_range_hz": max(
            limits[1] - limits[0] for limits in frequency_limits_hz.values()
        ),
        "first_of_last5_second_frequency_metrics": first_second,
        "last_second_frequency_metrics": last_second,
        "synchronized_by_fixed_window_criteria": synchronized,
        "criteria": {"slip_span_deg": 360, "pairwise_frequency_gap_hz_lt": 0.01,
                     "relative_angle_change_deg_lt": 0.5,
                     "common_frequency_range_hz_lt": 0.005,
                     "window_s": [stop - 5, stop]},
    }


def run_one(duration: float, *, stop: float, timeout: int, source: dict,
            columns: list[str], regex: str, probe: bool = False) -> dict:
    if duration <= 0 or duration > stop - 10:
        raise ValueError(f"Duration outside simulation horizon: {duration}")
    run_dir = OUTPUT / ("probe" if probe else key(duration))
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "trajectory.csv"
    fault_off = 10 + duration
    output_names = "faultOff,fault_2725.tOff"
    command = [str(BINARY), f"-inputPath={BUILD}", f"-outputPath={run_dir}",
               f"-r={result_path}", "-outputFormat=csv", f"-stopTime={0.001 if probe else stop:g}",
               "-stepSize=0.001", "-tolerance=0.01", "-maxStepSize=0.0001",
               f"-override=faultOff={fault_off:.12g}",
               f"-variableFilter={regex}", f"-output={output_names}"]
    started = datetime.now(timezone.utc).isoformat()
    metadata = {"status": "running", "fault_duration_command_s": duration,
                "fault_on_s": 10, "fault_off_command_s": fault_off,
                "stop_s": 0.001 if probe else stop,
                "output_interval_s": 0.001, "max_integrator_step_s": 0.0001,
                "relative_tolerance": 0.01, "source": source,
                "command": command, "started_utc": started,
                "initialization": "source_startup_candidate",
                "criterion_scope": "native Modelica candidate; no MATLAB/SPS parity"}
    meta_path = run_dir / "run.json"
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    t0 = time.monotonic()
    process = subprocess.Popen(command, cwd=run_dir, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        process.returncode = 124
    elapsed = time.monotonic() - t0
    log = stdout + "\nSTDERR\n" + stderr
    (run_dir / "native.log").write_text(log)
    metadata.update({"elapsed_wall_s": elapsed, "finished_utc": datetime.now(timezone.utc).isoformat(),
                     "native_exit_code": process.returncode})
    if process.returncode or "The simulation finished successfully" not in log:
        metadata["status"] = "numerical_failure"
        metadata["failure_tail"] = "\n".join(log.splitlines()[-20:])
    else:
        match = re.search(r"faultOff=([0-9.eE+-]+),fault_2725.tOff=([0-9.eE+-]+)", log)
        if not match or any(abs(float(value) - fault_off) > 1e-9 for value in match.groups()):
            metadata["status"] = "override_unverified"
            metadata["failure_tail"] = "\n".join(log.splitlines()[-20:])
        else:
            metadata["override_observed"] = {"faultOff": float(match.group(1)),
                                             "fault_2725.tOff": float(match.group(2))}
            if probe:
                with result_path.open(newline="") as stream:
                    header = next(csv.reader(stream))
                missing = sorted(set(columns) - set(header))
                metadata["probe_columns"] = header
                metadata["status"] = "probe_passed" if not missing else "probe_missing_columns"
                if missing:
                    metadata["missing_columns"] = missing
            else:
                try:
                    metrics = analyze_csv(result_path, columns, fault_off, stop)
                    metadata.update(metrics)
                    metadata["trajectory_sha256"] = sha256_file(result_path)
                    metadata["status"] = "completed"
                except Exception as exc:
                    metadata["status"] = "result_validation_failure"
                    metadata["failure_reason"] = str(exc)
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--durations", nargs="+", type=float, default=[0.6, 0.7, 0.8, 0.9, 1.0])
    parser.add_argument("--stop", type=float, default=20)
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--reanalyze", action="store_true", help="Recompute metrics from completed native CSV files")
    args = parser.parse_args()
    source = source_info()
    columns, regex = names()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.probe:
        result = run_one(0.6, stop=args.stop, timeout=args.timeout, source=source,
                         columns=columns, regex=regex, probe=True)
        print(json.dumps({"status": result["status"], "override_observed": result.get("override_observed")},
                         ensure_ascii=False))
        return 0 if result["status"] == "probe_passed" else 1
    if args.reanalyze:
        results = []
        for duration in args.durations:
            run_dir = OUTPUT / key(duration)
            meta_path = run_dir / "run.json"
            metadata = json.loads(meta_path.read_text())
            csv_path = run_dir / "trajectory.csv"
            if metadata.get("status") != "completed" or sha256_file(csv_path) != metadata.get("trajectory_sha256"):
                raise ValueError(f"Run is incomplete or CSV hash changed: {duration}")
            metrics = analyze_csv(csv_path, columns, 10 + duration, args.stop)
            metadata.update(metrics)
            metadata["analysis_version"] = 5
            meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
            results.append(metadata)
            print(json.dumps({"duration_s": duration, "status": metadata["status"],
                              "slip": metadata["relative_slip_360deg"],
                              "synchronized": metadata["synchronized_by_fixed_window_criteria"],
                              "max_pairwise_gap_hz": metadata["last5_max_pairwise_frequency_gap_hz"]},
                             ensure_ascii=False), flush=True)
        (OUTPUT / "summary.json").write_text(json.dumps({"source": source, "stop_s": args.stop,
                                                           "runs": sorted(results, key=lambda x: x["fault_duration_command_s"])},
                                                          indent=2) + "\n")
        return 0
    if len(set(args.durations)) != len(args.durations) or args.workers < 1:
        parser.error("durations must be unique and workers positive")
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(args.durations))) as pool:
        futures = {pool.submit(run_one, duration, stop=args.stop, timeout=args.timeout,
                               source=source, columns=columns, regex=regex): duration
                   for duration in args.durations}
        for future in as_completed(futures):
            duration = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"status": "runner_failure", "fault_duration_command_s": duration,
                          "failure_reason": str(exc)}
            results.append(result)
            print(json.dumps({"duration_s": duration, "status": result["status"],
                              "slip": result.get("relative_slip_360deg"),
                              "synchronized": result.get("synchronized_by_fixed_window_criteria"),
                              "max_span_deg": result.get("relative_angle_span_max_deg"),
                              "max_pairwise_gap_hz": result.get("last5_max_pairwise_frequency_gap_hz")},
                             ensure_ascii=False), flush=True)
            summary = {"source": source, "stop_s": args.stop,
                       "runs": sorted(results, key=lambda x: x["fault_duration_command_s"])}
            (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if all(r["status"] == "completed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
