#!/usr/bin/env python3
"""Repeat 3 s and 5 s faults with strict tolerance, keeping other native settings."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from run_fault_cct import analyze_csv, names


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results/fault_cct_native"
OUTPUT = ROOT / "results/fault_precision"
IDS = [2772, 2336, 2376, 2457, 2417, 2537, 2497, 2164, 2577, 2256]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def paths(duration: int) -> tuple[Path, Path]:
    return SOURCE / f"d_{duration}p000", OUTPUT / f"d_{duration}p000_tol_1e-6"


def run_one(duration: int) -> dict:
    reference, target = paths(duration)
    old = json.loads((reference / "run.json").read_text())
    expected = {"status": "completed", "fault_on_s": 10, "fault_off_command_s": 10 + duration,
                "stop_s": 20, "output_interval_s": 0.001,
                "max_integrator_step_s": 0.0001, "relative_tolerance": 0.01}
    for key, value in expected.items():
        if old[key] != value:
            raise ValueError(f"{reference}: {key}={old[key]} instead of {value}")
    command = list(old["command"])
    if sha256(Path(command[0])) != old["source"]["binary_sha256"]:
        raise ValueError("Frozen native binary hash changed")
    if sha256(Path(command[1].removeprefix("-inputPath=")) / "VSG39.FaultCase_init.xml") != old["source"]["init_xml_sha256"]:
        raise ValueError("Frozen initialization XML hash changed")
    target.mkdir(parents=True, exist_ok=True)
    csv_path = target / "trajectory.csv"
    if csv_path.exists():
        raise FileExistsError(f"Refusing to overwrite {csv_path}")
    command[2] = f"-outputPath={target}"
    command[3] = f"-r={csv_path}"
    command[7] = "-tolerance=1e-6"
    if command[5:10] != ["-stopTime=20", "-stepSize=0.001", "-tolerance=1e-6",
                          "-maxStepSize=0.0001", f"-override=faultOff={10+duration:g}"]:
        raise ValueError("Unexpected native command layout")
    meta = {"status": "running", "duration_s": duration, "fault_on_s": 10,
            "fault_off_command_s": 10 + duration, "stop_s": 20,
            "output_interval_s": 0.001, "max_integrator_step_s": 0.0001,
            "relative_tolerance": 1e-6, "source_binary_sha256": old["source"]["binary_sha256"],
            "source_init_xml_sha256": old["source"]["init_xml_sha256"],
            "reference_run_json": str(reference / "run.json"), "command": command,
            "started_utc": datetime.now(timezone.utc).isoformat()}
    meta_path = target / "run.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    with (target / "native.log").open("w") as log:
        process = subprocess.run(command, cwd=target, stdout=log, stderr=subprocess.STDOUT)
    meta["elapsed_wall_s"] = time.monotonic() - start
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["native_exit_code"] = process.returncode
    log_text = (target / "native.log").read_text(errors="replace")
    match = re.search(r"faultOff=([0-9.eE+-]+),fault_2725.tOff=([0-9.eE+-]+)", log_text)
    if process.returncode == 0 and "The simulation finished successfully" in log_text and match:
        meta["override_observed"] = {"faultOff": float(match.group(1)),
                                     "fault_2725.tOff": float(match.group(2))}
        if all(abs(value - (10 + duration)) < 1e-9 for value in meta["override_observed"].values()):
            meta["status"] = "completed"
            meta["trajectory_sha256"] = sha256(csv_path)
    if meta["status"] != "completed":
        meta["status"] = "failed"
        meta["log_tail"] = "\n".join(log_text.splitlines()[-20:])
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    if meta["status"] != "completed":
        raise RuntimeError(f"{duration} s simulation failed: {meta['log_tail']}")
    return {"duration_s": duration, "elapsed_wall_s": meta["elapsed_wall_s"]}


def trajectory_windows(path: Path) -> dict:
    windows = {"15-20": [], "19-20": []}
    pair_indices = [(i, j) for i in range(10) for j in range(i + 1, 10)]
    pair_min = [math.inf] * len(pair_indices)
    pair_max = [-math.inf] * len(pair_indices)
    first_360_time_s = None
    first_360_pair = None
    prefault_relative = None
    first_prefault_360_time_s = None
    first_prefault_360_pair = None
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        positions = [header.index(f"control_{sid}.omega") for sid in IDS]
        theta_positions = [header.index(f"control_{sid}.theta") for sid in IDS]
        last_t = -math.inf
        last_row = None
        def collect(row: list[str]) -> None:
            nonlocal first_360_time_s, first_360_pair, prefault_relative
            nonlocal first_prefault_360_time_s, first_prefault_360_pair
            t = float(row[0])
            theta = [float(row[p]) for p in theta_positions]
            relative = [theta[i] - theta[j] for i, j in pair_indices]
            if abs(t - 9.9) < 1e-9:
                prefault_relative = relative
            if prefault_relative is not None and first_prefault_360_time_s is None:
                for i, value in enumerate(relative):
                    if abs(value - prefault_relative[i]) >= 2 * math.pi:
                        first_prefault_360_time_s = t
                        first_prefault_360_pair = f"{IDS[pair_indices[i][0]]}-{IDS[pair_indices[i][1]]}"
                        break
            for i, value in enumerate(relative):
                pair_min[i] = min(pair_min[i], value)
                pair_max[i] = max(pair_max[i], value)
                if first_360_time_s is None and pair_max[i] - pair_min[i] >= 2 * math.pi:
                    first_360_time_s = t
                    first_360_pair = f"{IDS[pair_indices[i][0]]}-{IDS[pair_indices[i][1]]}"
            if t < 15 - 1e-9:
                return
            f = [float(row[p]) / (2 * math.pi) for p in positions]
            windows["15-20"].append((t, f, relative))
            if t >= 19 - 1e-9:
                windows["19-20"].append((t, f, relative))
        for row in reader:
            t = float(row[0])
            if t < last_t:
                raise ValueError(f"Time decreased in {path}")
            if last_row is not None and t > last_t:
                collect(last_row)
            last_t, last_row = t, row
        if last_row:
            collect(last_row)
    if abs(last_t - 20) > 1e-8:
        raise ValueError(f"Incomplete result {path}")
    if prefault_relative is None:
        raise ValueError(f"No 9.9 s prefault reference in {path}")
    result = {"first_pairwise_360_span_time_s": first_360_time_s,
              "first_pairwise_360_span_pair": first_360_pair,
              "first_prefault_based_360_time_s": first_prefault_360_time_s,
              "first_prefault_based_360_pair": first_prefault_360_pair}
    for key, values in windows.items():
        means = [sum(f) / 10 for _, f, _ in values]
        gaps = [max(f) - min(f) for _, f, _ in values]
        relative_start = values[0][2]
        max_relative_change_deg = math.degrees(max(
            abs(value - reference)
            for _, _, relative in values
            for value, reference in zip(relative, relative_start)
        ))
        result[key] = {"samples": len(values), "mean_frequency_min_hz": min(means),
                       "mean_frequency_max_hz": max(means),
                       "mean_frequency_range_hz": max(means) - min(means),
                       "mean_frequency_time_average_hz": sum(means) / len(means),
                       "mean_frequency_endpoint_hz": means[-1],
                       "max_pairwise_frequency_gap_hz": max(gaps),
                       "max_relative_angle_change_from_window_start_deg": max_relative_change_deg}
        result[key]["meets_original_window_thresholds"] = (
            result[key]["max_pairwise_frequency_gap_hz"] < 0.01
            and result[key]["mean_frequency_range_hz"] < 0.005
            and max_relative_change_deg < 0.5
        )
    return result


def analyze_one(duration: int) -> dict:
    reference, target = paths(duration)
    columns, _ = names()
    result = {}
    for label, directory in (("loose_0p01", reference), ("strict_1e-6", target)):
        meta = json.loads((directory / "run.json").read_text())
        if meta["status"] != "completed":
            raise ValueError(f"Incomplete {label} {duration} s run")
        csv_path = directory / "trajectory.csv"
        common = analyze_csv(csv_path, columns, 10 + duration, 20)
        windows = trajectory_windows(csv_path)
        first_slip = windows.pop("first_pairwise_360_span_time_s")
        first_slip_pair = windows.pop("first_pairwise_360_span_pair")
        first_prefault_slip = windows.pop("first_prefault_based_360_time_s")
        first_prefault_slip_pair = windows.pop("first_prefault_based_360_pair")
        result[label] = {"status": meta["status"], "run_json": str(directory / "run.json"),
                         "csv_sha256": sha256(csv_path), "actual_open_time_s": common["actual_open_time_s"],
                         "relative_angle_span_max_deg": common["relative_angle_span_max_deg"],
                         "relative_slip_360deg": common["relative_slip_360deg"],
                         "first_pairwise_360_span_time_s": first_slip,
                         "first_pairwise_360_span_pair": first_slip_pair,
                         "first_prefault_based_360_time_s": first_prefault_slip,
                         "first_prefault_based_360_pair": first_prefault_slip_pair,
                         "relative_angle_span_by_pair_deg": common["relative_angle_span_deg_by_pair"],
                         "windows": windows,
                         "ever_lost_synchronism": first_prefault_slip is not None,
                         "last_second_meets_synchronism_thresholds": windows["19-20"]["meets_original_window_thresholds"]}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "analyze", "all"])
    args = parser.parse_args()
    if args.action in ("run", "all"):
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {pool.submit(run_one, duration): duration for duration in (3, 5)}
            for future in as_completed(futures):
                print(json.dumps(future.result()), flush=True)
    if args.action in ("analyze", "all"):
        result = {"comparison": "same binary, 0.001 s output, 0.0001 s max step, 20 s stop; tolerance 0.01 vs 1e-6",
                  "3s": analyze_one(3), "5s": analyze_one(5)}
        path = OUTPUT / "long_fault_summary.json"
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(path)


if __name__ == "__main__":
    main()
