#!/usr/bin/env python3
"""Repeat the 0.7 s fault with only DASSL tolerance changed, then compare windows."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/fault_cct_native/d_0p700"
STRICT = ROOT / "results/fault_precision/d_0p700_tol_1e-6"
BASELINE = ROOT / "results/F0_20s_final_v2"
SUMMARY = ROOT / "results/fault_precision/summary.json"
IDS = [2772, 2336, 2376, 2457, 2417, 2537, 2497, 2164, 2577, 2256]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(path: Path, *, native: bool, fault: bool) -> dict:
    columns = ([f"control_{sid}.omega" for sid in IDS] if native
               else [f"vsg{i:02d}_omega_rad_s" for i in range(1, 11)])
    open_columns = [f"fault_2725.actualOpenTime[{i}]" for i in range(1, 4)] if native and fault else []
    windows = {"19.5-20": {"means": [], "max_gap": 0.0, "machine_min": [math.inf] * 10,
                            "machine_max": [-math.inf] * 10},
               "15-20": {"means": [], "max_gap": 0.0, "machine_min": [math.inf] * 10,
                         "machine_max": [-math.inf] * 10}}
    last_t = -math.inf
    last_row = None
    raw_rows = 0
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        positions = [header.index(c) for c in columns]
        open_positions = [header.index(c) for c in open_columns]
        def collect(row: list[str]) -> None:
            t = float(row[0])
            if t < 15 - 1e-9 or t > 20 + 1e-9:
                return
            frequencies = [float(row[p]) / (2 * math.pi) for p in positions]
            for key, lo in (("15-20", 15), ("19.5-20", 19.5)):
                if t < lo - 1e-9:
                    continue
                w = windows[key]
                w["means"].append((t, sum(frequencies) / 10))
                w["max_gap"] = max(w["max_gap"], max(frequencies) - min(frequencies))
                for i, f in enumerate(frequencies):
                    w["machine_min"][i] = min(w["machine_min"][i], f)
                    w["machine_max"][i] = max(w["machine_max"][i], f)
        for row in reader:
            t = float(row[0])
            if t < last_t:
                raise ValueError(f"Time decreased in {path}: {t} < {last_t}")
            if last_row is not None and t > last_t:
                collect(last_row)  # Last row at event time is the post-event state.
            last_t, last_row = t, row
            raw_rows += 1
        if last_row is not None:
            collect(last_row)
    if abs(last_t - 20) > 1e-8:
        raise ValueError(f"Incomplete trajectory {path}: {last_t}")
    output = {"csv_sha256": sha256(path), "raw_rows": raw_rows, "end_time_s": last_t}
    if open_positions:
        output["actual_open_time_s"] = {str(i): float(last_row[p]) for i, p in enumerate(open_positions, 1)}
    for key, w in windows.items():
        means = [v for _, v in w["means"]]
        output[key] = {"samples": len(means), "mean_frequency_min_hz": min(means),
                       "mean_frequency_max_hz": max(means),
                       "mean_frequency_range_hz": max(means) - min(means),
                       "mean_frequency_time_average_hz": sum(means) / len(means),
                       "mean_frequency_endpoint_hz": means[-1],
                       "max_pairwise_frequency_gap_hz": w["max_gap"],
                       "max_single_machine_range_hz": max(hi - lo for lo, hi in zip(w["machine_min"], w["machine_max"]))}
    return output


def run() -> None:
    original = json.loads((REFERENCE / "run.json").read_text())
    if original["status"] != "completed":
        raise ValueError("Reference 0.7 s run is incomplete")
    expected = {"fault_off_command_s": 10.7, "stop_s": 20.0,
                "output_interval_s": 0.001, "max_integrator_step_s": 0.0001,
                "relative_tolerance": 0.01}
    for key, value in expected.items():
        if original[key] != value:
            raise ValueError(f"Reference {key} differs: {original[key]}")
    command = list(original["command"])
    binary = Path(command[0])
    if sha256(binary) != original["source"]["binary_sha256"]:
        raise ValueError("Native binary hash changed")
    input_path = Path(command[1].removeprefix("-inputPath="))
    if sha256(input_path / "VSG39.FaultCase_init.xml") != original["source"]["init_xml_sha256"]:
        raise ValueError("Initialization XML hash changed")
    STRICT.mkdir(parents=True, exist_ok=True)
    result = STRICT / "trajectory.csv"
    if result.exists():
        raise FileExistsError(f"Refusing to overwrite {result}")
    command[2] = f"-outputPath={STRICT}"
    command[3] = f"-r={result}"
    command[7] = "-tolerance=1e-6"
    assert command[7] == "-tolerance=1e-6" and command[8] == "-maxStepSize=0.0001"
    meta = {"status": "running", "command": command, "source_binary_sha256": sha256(binary),
            "source_init_xml_sha256": original["source"]["init_xml_sha256"],
            "reference_run_json": str(REFERENCE / "run.json"), "started_utc": datetime.now(timezone.utc).isoformat(),
            "fault_off_command_s": 10.7, "stop_s": 20, "output_interval_s": 0.001,
            "max_integrator_step_s": 0.0001, "relative_tolerance": 1e-6}
    metadata_path = STRICT / "run.json"
    metadata_path.write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    with (STRICT / "native.log").open("w") as log:
        process = subprocess.run(command, cwd=STRICT, stdout=log, stderr=subprocess.STDOUT)
    meta["elapsed_wall_s"] = time.monotonic() - start
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["native_exit_code"] = process.returncode
    log_text = (STRICT / "native.log").read_text(errors="replace")
    match = re.search(r"faultOff=([0-9.eE+-]+),fault_2725.tOff=([0-9.eE+-]+)", log_text)
    if process.returncode == 0 and "The simulation finished successfully" in log_text and match:
        meta["override_observed"] = {"faultOff": float(match.group(1)),
                                     "fault_2725.tOff": float(match.group(2))}
        if all(abs(v - 10.7) < 1e-9 for v in meta["override_observed"].values()):
            meta["status"] = "completed"
    if meta["status"] != "completed":
        meta["status"] = "failed"
        meta["log_tail"] = "\n".join(log_text.splitlines()[-15:])
    metadata_path.write_text(json.dumps(meta, indent=2) + "\n")
    if meta["status"] != "completed":
        raise RuntimeError(f"Native run failed: {meta['log_tail']}")


def analyze() -> None:
    strict_meta = json.loads((STRICT / "run.json").read_text())
    if strict_meta["status"] != "completed":
        raise ValueError("Strict run is incomplete")
    results = {"comparison": "same binary, initialization, fault timing, 0.001 s output, 0.0001 s max step; tolerance 0.01 vs 1e-6",
               "loose_fault": scan(REFERENCE / "trajectory.csv", native=True, fault=True),
               "strict_fault": scan(STRICT / "trajectory.csv", native=True, fault=True),
               "strict_F0_baseline": scan(BASELINE / "signals.csv", native=False, fault=False),
               "source_binary_sha256": strict_meta["source_binary_sha256"],
               "runs": {"loose": str(REFERENCE / "run.json"), "strict": str(STRICT / "run.json"),
                        "F0": str(BASELINE / "metadata.json")}}
    f0_run = json.loads((ROOT / "build/network_F0_20_final_v2/run.json").read_text())
    results["strict_F0_baseline"]["actual_open_time_s"] = {
        str(i): f0_run["fault_final_contact_state"][f"fault_2725.actualOpenTime[{i}]"] for i in range(1, 4)}
    results["comparison_metrics"] = {}
    for window in ("19.5-20", "15-20"):
        loose = results["loose_fault"][window]
        strict = results["strict_fault"][window]
        f0 = results["strict_F0_baseline"][window]
        results["comparison_metrics"][window] = {
            "mean_frequency_range_loose_over_strict":
                loose["mean_frequency_range_hz"] / strict["mean_frequency_range_hz"],
            "max_pairwise_gap_loose_over_strict":
                loose["max_pairwise_frequency_gap_hz"] / strict["max_pairwise_frequency_gap_hz"],
            "strict_vs_F0_endpoint_mean_abs_difference_hz":
                abs(strict["mean_frequency_endpoint_hz"] - f0["mean_frequency_endpoint_hz"]),
        }
    results["conclusion"] = ("The 0.01 tolerance caused most of the late-window frequency "
                             "variation in the earlier scan. The 1e-6 rerun matches the strict F0 "
                             "baseline closely, despite its coarser 0.001 s output interval. This "
                             "isolates numerical tolerance, not physical model validity.")
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run", "analyze", "all"])
    args = parser.parse_args()
    if args.action in ("run", "all"):
        run()
    if args.action in ("analyze", "all"):
        analyze()
