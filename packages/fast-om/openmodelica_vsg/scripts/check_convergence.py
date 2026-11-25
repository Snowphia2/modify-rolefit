"""Short B0 numerical refinement probe for one frozen model revision.

Runs three isolated 0.2 s cases with identical 100 us output grids. Results
are a short-startup discretization check, not 20 s or Simulink validation.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import subprocess
import sys
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_case.py"
REPORT = ROOT / "reports/convergence.json"
SETTINGS = (
    ("100us", 1e-4, 1e-6),
    ("50us", 5e-5, 1e-7),
    ("25us", 2.5e-5, 1e-8),
)
STOP = 0.2
INTERVAL = 1e-4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_signals(path: Path) -> tuple[list[str], list[dict[str, float]]]:
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        rows = [{name: float(value) for name, value in row.items()}
                for row in reader]
    aligned = {}
    for row in rows:
        index = round(row["time_s"]/INTERVAL)
        if 0 <= index <= 2000 and abs(row["time_s"]-index*INTERVAL) <= 1e-8:
            aligned[index] = row
    if len(aligned) != 2001:
        missing = sorted(set(range(2001))-set(aligned))
        raise AssertionError(f"output grid missing {len(missing)} points in {path}: {missing[:5]}")
    return names, [aligned[i] for i in range(2001)]


def compare(left: list[dict[str, float]], right: list[dict[str, float]], names: list[str]) -> dict:
    groups = {
        "frequency_Hz": [f"vsg{i:02d}_omega_rad_s" for i in range(1, 11)],
        "angle_rad": [f"vsg{i:02d}_theta_rad" for i in range(1, 11)],
        "bus_line_voltage_V": [f"bus{i:02d}_vllabc_v_{phase}"
                               for i in range(1, 40) for phase in "abc"],
    }
    if any(name not in names for group in groups.values() for name in group):
        raise AssertionError("canonical CSV missing convergence signals")
    result = {}
    for group_name, columns in groups.items():
        count = 0
        sum_squares = 0.0
        maximum = 0.0
        worst = None
        for index, (a, b) in enumerate(zip(left, right)):
            for column in columns:
                scale = 1/(2*math.pi) if group_name == "frequency_Hz" else 1
                error = abs(a[column]-b[column])*scale
                count += 1
                sum_squares += error*error
                if error > maximum:
                    maximum = error
                    worst = {"signal": column, "time_s": index*INTERVAL}
        result[group_name] = {"max_abs": maximum,
                              "rmse": math.sqrt(sum_squares/count),
                              "worst": worst, "points": count}
    result["angle_deg"] = {
        "max_abs": result["angle_rad"]["max_abs"]*180/math.pi,
        "rmse": result["angle_rad"]["rmse"]*180/math.pi,
    }
    return result


def main() -> None:
    batch = "conv_" + uuid.uuid4().hex[:10]
    runs = []
    for label, max_step, tolerance in SETTINGS:
        tag = f"{batch}_{label}"
        command = [sys.executable, str(RUNNER), "--case", "B0", "--stop", str(STOP),
                   "--interval", str(INTERVAL), "--max-step", str(max_step),
                   "--tolerance", str(tolerance), "--timeout", "180", "--tag", tag]
        completed = subprocess.run(command, cwd=ROOT, text=True,
                                   capture_output=True, timeout=210)
        build = ROOT / "build" / f"network_B0_{STOP:g}_{tag}"
        canonical = ROOT / "results" / f"B0_{STOP:g}s_{tag}"
        if completed.returncode:
            raise RuntimeError(f"{label} failed, build={build}:\n{completed.stdout}\n{completed.stderr}")
        run_meta = json.loads((build / "run.json").read_text(encoding="utf-8"))
        result_meta = json.loads((canonical / "metadata.json").read_text(encoding="utf-8"))
        if run_meta.get("status") != "completed" or result_meta.get("status") != "completed":
            raise AssertionError(f"{label} missing completed metadata")
        csv_path = canonical / "signals.csv"
        if digest(csv_path) != result_meta["csv_sha256"]:
            raise AssertionError(f"{label} canonical CSV hash mismatch")
        names, samples = read_signals(csv_path)
        runs.append({"label": label, "tag": tag, "max_step_s": max_step,
                     "tolerance": tolerance, "build": str(build.relative_to(ROOT)),
                     "canonical": str(canonical.relative_to(ROOT)),
                     "raw_csv_sha256": run_meta["result_csv_sha256"],
                     "canonical_csv_sha256": result_meta["csv_sha256"],
                     "source_file_sha256": run_meta["file_sha256"],
                     "names": names, "samples": samples})
        print(f"{label}: {len(samples)} canonical samples at {canonical}")
    frozen = runs[0]["source_file_sha256"]
    if any(run["source_file_sha256"] != frozen for run in runs[1:]):
        raise AssertionError("source file hashes changed between refinement runs")
    if any(run["names"] != runs[0]["names"] for run in runs[1:]):
        raise AssertionError("canonical columns differ between runs")
    pairwise = {}
    for i, j in ((0, 1), (1, 2), (0, 2)):
        pairwise[f"{runs[i]['label']}_vs_{runs[j]['label']}"] = compare(
            runs[i]["samples"], runs[j]["samples"], runs[i]["names"])
    summary = {"status": "completed", "scope": "B0 source-startup candidate, first 0.2 s only",
               "not_claimed": "no 20 s convergence or MATLAB agreement inferred",
               "output_interval_s": INTERVAL, "stop_s": STOP,
               "frozen_source_file_sha256": frozen,
               "runs": [{k: v for k, v in run.items() if k not in ("names", "samples")}
                        for run in runs], "pairwise": pairwise}
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
