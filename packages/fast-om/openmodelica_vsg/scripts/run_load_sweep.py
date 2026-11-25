#!/usr/bin/env python3
"""Compile one parameterized EMT model and run a bus-8 load-step sweep."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from generate_network import ROOT, OUTPUT, generate
from run_case import mo_string, sha256_file

CONFIG = ROOT / "data/cases/load_sweep.json"
REFINEMENT = ROOT / "data/cases/load_sweep_refinement.json"
EXTENDED_60 = ROOT / "data/cases/load_sweep_extended_60.json"
BUILD = ROOT / "build/load_sweep_source_precision"
RESULTS = ROOT / "results/load_sweep_source_precision"
MODEL = "VSG39.SweepCase"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    pending = path.with_suffix(path.suffix + ".pending")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(pending, path)


def source_snapshot() -> tuple[Path, dict[str, str], list[int]]:
    if not OUTPUT.exists() or OUTPUT.read_text() != generate():
        raise ValueError("Frozen Network.mo differs from generate_network output")
    cases = json.loads((ROOT / "data/cases/cases.json").read_text())
    originals = {
        "NE39bus.slx": ROOT.parent / "IEEEcase39_全VSG/NE39bus.slx",
        "NE39bus_data.m": ROOT.parent / "IEEEcase39_全VSG/NE39bus_data.m",
    }
    for name, path in originals.items():
        expected = cases["source_slx_sha256" if name.endswith("slx") else "source_data_sha256"]
        if sha256_file(path) != expected:
            raise ValueError(f"Source provenance mismatch: {path}")
    snapshot = BUILD / "source_snapshot"
    snapshot.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / "modelica/VSG39" / name for name in ("Components.mo", "Controls.mo", "Network.mo")]
    paths += [ROOT / "data/extracted" / name for name in ("topology.json", "components.json", "controls.json")]
    paths += [ROOT / "data/cases/cases.json", CONFIG, *originals.values()]
    for path in paths:
        target = snapshot / path.name
        shutil.copy2(path, target)
        if sha256_file(path) != sha256_file(target):
            raise RuntimeError(f"Snapshot copy changed: {path}")
    hashes = {str(path.relative_to(ROOT.parent)): sha256_file(path) for path in paths}
    loads = json.loads((snapshot / "components.json").read_text())["loads"]
    load_sids = sorted(int(x["sid"]) for x in loads)
    return snapshot, hashes, load_sids


def derived_model(load_sids: list[int]) -> str:
    terms = [f"sum(load_{sid}.p[k].v*load_{sid}.p[k].i for k in 1:3)" for sid in load_sids]
    machine_sids = [int(x["sid"]) for x in json.loads((ROOT / "data/extracted/controls.json").read_text())["machines"]]
    q_defs = [f'  Real measuredQ_{sid}(unit="var");' for sid in machine_sids]
    q_equations = [
        f"  measuredQ_{sid} = ((branch_{sid}.n[2].v-branch_{sid}.n[3].v)*branch_{sid}.i[1]"
        f" + (branch_{sid}.n[3].v-branch_{sid}.n[1].v)*branch_{sid}.i[2]"
        f" + (branch_{sid}.n[1].v-branch_{sid}.n[2].v)*branch_{sid}.i[3])/sqrt(3);"
        for sid in machine_sids]
    topology = json.loads((ROOT / "data/extracted/topology.json").read_text())["electrical"]
    net_number = {item["id"]: i for i, item in enumerate(topology["nets"], 1)}
    bus_defs = []
    bus_equations = []
    for bus_str, item in sorted(topology["bus_measurements"].items(), key=lambda pair: int(pair[0])):
        nodes = [net_number[topology["port_net_index"][item["phase_ports"][str(k)][0]]] for k in (1, 2, 3)]
        for suffix, a, b in (("ab", 0, 1), ("bc", 1, 2), ("ca", 2, 0)):
            name = f"bus{int(bus_str):02d}_vll_{suffix}_V"
            bus_defs.append(f'  Real {name}(unit="V");')
            bus_equations.append(f"  {name} = node[{nodes[a]}].v - node[{nodes[b]}].v;")
    return "\n".join([
        "within VSG39;",
        "model SweepCase",
        "  extends Network(loadStepFraction=0.05, loadStepTime=20);",
        '  Real originalLoadP_W(unit="W");',
        '  Real stepP_W(unit="W");',
        *q_defs,
        *bus_defs,
        "equation",
        "  originalLoadP_W = " + " +\n    ".join(terms) + ";",
        "  stepP_W = sum(stepLoad.p[k].v*stepLoad.p[k].i for k in 1:3);",
        *q_equations,
        *bus_equations,
        "end SweepCase;",
        "",
    ])


def compile_once(snapshot: Path, hashes: dict[str, str], load_sids: list[int], cfg: dict) -> Path:
    binary = BUILD / MODEL
    manifest = BUILD / "compile.json"
    (snapshot / "SweepCase.mo").write_text(derived_model(load_sids))
    hashes["build/load_sweep_source_precision/source_snapshot/SweepCase.mo"] = sha256_file(snapshot / "SweepCase.mo")
    if binary.exists() and manifest.exists():
        old = json.loads(manifest.read_text())
        if old.get("status") == "compiled" and old.get("source_hashes") == hashes and old.get("binary_sha256") == sha256_file(binary):
            return binary
    intervals = round(cfg["stop_s"] / cfg["output_interval_s"])
    assert abs(intervals * cfg["output_interval_s"] - cfg["stop_s"]) < 1e-10
    mos = ['loadModel(Modelica, {"4.1.0"});', 'loadString("package VSG39 end VSG39;");']
    for name in ("Components.mo", "Controls.mo", "Network.mo", "SweepCase.mo"):
        mos.append(f"loadFile({mo_string(str(snapshot / name))});")
    mos += [f"checkModel({MODEL});", "getErrorString();",
            f'buildModel({MODEL}, startTime=0, stopTime={cfg["stop_s"]:g}, '
            f'numberOfIntervals={intervals}, tolerance={cfg["tolerance"]:g}, method="dassl", '
            'outputFormat="csv", '
            'variableFilter="time|bus[0-9]+_vll_.*|control_.*\\.(omega|theta)|measuredP_.*|measuredQ_.*|originalLoadP_W|stepP_W|stepLoad\\.p.*");',
            "getErrorString();"]
    script = BUILD / "compile.mos"
    script.write_text("\n".join(mos) + "\n")
    started = time.monotonic()
    proc = subprocess.run(["omc", str(script)], cwd=BUILD, capture_output=True, text=True, timeout=1800)
    (BUILD / "compile.log").write_text(proc.stdout + "\nSTDERR\n" + proc.stderr)
    result = {"status": "failed", "started_utc": now(), "elapsed_wall_s": time.monotonic() - started,
              "exit_code": proc.returncode, "source_hashes": hashes,
              "compile_script_sha256": sha256_file(script)}
    if proc.returncode == 0 and binary.exists() and not re.search(r"\bError:|Failed to build model", proc.stdout + proc.stderr):
        result.update(status="compiled", binary_sha256=sha256_file(binary),
                      init_xml_sha256=sha256_file(BUILD / f"{MODEL}_init.xml"))
    atomic_json(manifest, result)
    if result["status"] != "compiled":
        raise RuntimeError(f"Model compilation failed; see {BUILD / 'compile.log'}")
    return binary


def run_one(binary: Path, fraction: float, step_time: float, stop: float, timeout: int,
            cfg: dict, mode: str, extra_flags: list[str] | None = None) -> dict:
    label = "control" if fraction == 0 else f"f{fraction:g}".replace(".", "p")
    directory = RESULTS / mode / label
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "signals.csv"
    command = [str(binary), f"-override=loadStepFraction={fraction:g},loadStepTime={step_time:g}",
               f"-stopTime={stop:g}", f"-stepSize={cfg['output_interval_s']:g}",
               f"-tolerance={cfg['tolerance']:g}", f"-maxStepSize={cfg['max_step_s']:g}",
               f"-r={raw}", *(extra_flags or [])]
    metadata = {"status": "running", "case_id": label, "fraction": fraction,
                "nominal_added_mw": fraction * cfg["source_load_nominal_mw"],
                "step_time_s": step_time, "stop_s": stop, "output_interval_s": cfg["output_interval_s"],
                "max_step_s": cfg["max_step_s"], "tolerance": cfg["tolerance"],
                "solver": cfg["solver"], "initialization": cfg["initialization"],
                "started_utc": now(), "binary_sha256": sha256_file(binary), "command": command,
                "raw_csv": str(raw)}
    atomic_json(directory / "metadata.json", metadata)
    started = time.monotonic()
    process = subprocess.Popen(command, cwd=BUILD, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        metadata.update(status="timeout", failure_class="runtime_timeout")
    (directory / "simulator.log").write_text(stdout + "\nSTDERR\n" + stderr)
    metadata.update(elapsed_wall_s=time.monotonic() - started, exit_code=process.returncode,
                    finished_utc=now(), log_sha256=sha256_file(directory / "simulator.log"))
    if metadata["status"] == "running":
        if process.returncode != 0:
            metadata.update(status="failed", failure_class="solver_or_runtime_failure")
        elif not raw.exists():
            metadata.update(status="failed", failure_class="missing_output")
        else:
            try:
                metadata.update(inspect_csv(raw, stop, cfg["output_interval_s"]))
                metadata["status"] = "completed"
            except Exception as exc:
                metadata.update(status="failed", failure_class="invalid_output", failure_detail=str(exc))
    if raw.exists():
        metadata["raw_csv_sha256"] = sha256_file(raw)
        metadata["raw_csv_bytes"] = raw.stat().st_size
    atomic_json(directory / "metadata.json", metadata)
    return metadata


def inspect_csv(path: Path, stop: float, interval: float) -> dict:
    with path.open(newline="") as stream:
        rows = csv.reader(stream)
        header = next(rows)
        required = {"time", "stepP_W", "originalLoadP_W", "bus08_vll_ab_V", "bus08_vll_bc_V", "bus08_vll_ca_V"}
        missing = required - set(header)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        indices = {name: header.index(name) for name in required}
        first = last = None
        previous = -math.inf
        count = 0
        grid_count = 0
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Incomplete row {count}")
            if not all(math.isfinite(float(value)) for value in row):
                raise ValueError(f"Nonfinite value at row {count}")
            t = float(row[0])
            if t < previous or not math.isfinite(t):
                raise ValueError(f"Invalid time at row {count}")
            previous = t
            count += 1
            if abs(t / interval - round(t / interval)) < 1e-6:
                grid_count += 1
            if first is None:
                first = row
            last = row
    if count < 2 or abs(previous - stop) > max(1e-8, stop*1e-8):
        raise ValueError(f"Incomplete time series: {count} rows, final {previous}, expected {stop}")
    expected_grid = round(stop / interval) + 1
    if grid_count < expected_grid:
        raise ValueError(f"Output grid too sparse: {grid_count} observed, {expected_grid} expected")
    assert first is not None and last is not None
    return {"rows": count, "columns": len(header), "first_time_s": float(first[0]),
            "last_time_s": previous, "grid_rows": grid_count,
            "final_stepP_W": float(last[indices["stepP_W"]]),
            "final_originalLoadP_W": float(last[indices["originalLoadP_W"]])}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--run-only", action="store_true")
    parser.add_argument("--refinement", action="store_true")
    parser.add_argument("--extended-60", action="store_true")
    parser.add_argument("--jobs", type=int, default=7)
    args = parser.parse_args()
    cfg = json.loads(CONFIG.read_text())
    BUILD.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    snapshot, hashes, load_sids = source_snapshot()
    binary = compile_once(snapshot, hashes, load_sids, cfg)
    if args.extended_60:
        ext = json.loads(EXTENDED_60.read_text())
        run_cfg = dict(cfg, tolerance=ext["tolerance"], max_step_s=ext["max_step_s"],
                       output_interval_s=ext["output_interval_s"])
        run = run_one(binary, ext["fraction"], ext["step_time_s"], ext["stop_s"],
                      ext["timeout_s"], run_cfg, "extended_60")
        atomic_json(RESULTS / "extended_60_run.json",
                    {"schema_version": 1, "run": run, "created_utc": now(),
                     "extended_config": str(EXTENDED_60),
                     "extended_config_sha256": sha256_file(EXTENDED_60),
                     "compile_manifest": str(BUILD / "compile.json")})
        print(f"extended f4: {run['status']} in {run['elapsed_wall_s']:.1f}s", flush=True)
        return 0 if run["status"] == "completed" else 1
    if args.refinement:
        ref = json.loads(REFINEMENT.read_text())
        if not args.run_only:
            smoke_cfg = dict(cfg, tolerance=1e-7, max_step_s=0.00005,
                             output_interval_s=ref["output_interval_s"])
            smoke = run_one(binary, 0.5, 0.02, 0.04, 300, smoke_cfg,
                            "refinement_smoke", ["-lv=LOG_SOLVER"])
            if smoke["status"] != "completed":
                raise RuntimeError("Refinement tolerance smoke failed")
            log = Path(smoke["raw_csv"]).parent / "simulator.log"
            print(f"Refinement smoke complete; inspect tolerance log: {log}", flush=True)
        if args.smoke_only:
            return 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.jobs, 3)) as pool:
            futures = {}
            for spec in ref["runs"]:
                run_cfg = dict(cfg, tolerance=spec["tolerance"], max_step_s=spec["max_step_s"],
                               output_interval_s=ref["output_interval_s"])
                futures[pool.submit(run_one, binary, spec["fraction"], ref["step_time_s"],
                                    ref["stop_s"], ref["per_run_timeout_s"], run_cfg,
                                    "refinement")] = spec
            runs = []
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                runs.append(result)
                print(f"{result['case_id']}: {result['status']} in {result['elapsed_wall_s']:.1f}s", flush=True)
        runs.sort(key=lambda x: x["fraction"])
        atomic_json(RESULTS / "refinement_runs.json",
                    {"schema_version": 1, "runs": runs, "created_utc": now(),
                     "refinement_config": str(REFINEMENT),
                     "refinement_config_sha256": sha256_file(REFINEMENT),
                     "compile_manifest": str(BUILD / "compile.json")})
        return 0 if all(x["status"] == "completed" for x in runs) else 1
    if not args.run_only:
        smoke = [run_one(binary, x, 0.02, 0.04, 300, cfg, "smoke") for x in (0, 0.05, 0.5)]
        atomic_json(RESULTS / "smoke.json", {"runs": smoke, "created_utc": now()})
        if any(x["status"] != "completed" for x in smoke):
            raise RuntimeError("Smoke simulation failed; inspect results/load_sweep_source_precision/smoke")
        if not (smoke[0]["final_stepP_W"] < smoke[1]["final_stepP_W"] < smoke[2]["final_stepP_W"]):
            raise RuntimeError("Step branch did not respond monotonically to smoke fractions")
        print("Smoke passed: runtime overrides and step branch power respond.", flush=True)
    if args.smoke_only:
        return 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(args.jobs, 7)) as pool:
        future_map = {pool.submit(run_one, binary, x, cfg["step_time_s"], cfg["stop_s"],
                                  cfg["per_run_timeout_s"], cfg, "full"): x for x in cfg["fractions"]}
        runs = []
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            runs.append(result)
            print(f"{result['case_id']}: {result['status']} in {result['elapsed_wall_s']:.1f}s", flush=True)
    runs.sort(key=lambda x: x["fraction"])
    atomic_json(RESULTS / "runs.json", {"schema_version": 1, "runs": runs, "created_utc": now(),
                                         "compile_manifest": str(BUILD / "compile.json")})
    return 0 if all(x["status"] == "completed" for x in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
