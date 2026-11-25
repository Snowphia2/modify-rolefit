#!/usr/bin/env python3
"""Compile and run the generated EMT network through the OpenModelica CLI."""

from __future__ import annotations

import argparse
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


def mo_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_csv(path: Path, stop: float) -> tuple[int, int, dict[str, float]]:
    previous, row_count = -math.inf, 0
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if not header or header[0] != "time":
            raise ValueError("Invalid result CSV header")
        final_row: list[float] = []
        for row in reader:
            numbers = [float(value) for value in row]
            if len(numbers) != len(header) or not all(map(math.isfinite, numbers)):
                raise ValueError("Nonfinite or incomplete result row")
            if numbers[0] < previous:
                raise ValueError("Nonmonotonic simulation time")
            previous = numbers[0]
            final_row = numbers
            row_count += 1
    if row_count < 2:
        raise ValueError("Fewer than two result rows")
    if abs(previous - stop) > max(1e-9, 1e-8*stop):
        raise ValueError(f"Simulation ended at {previous}, expected {stop}")
    diagnostic_names = {f"fault_2725.{field}[{phase}]"
                        for field in ("actualOpenTime", "closed", "opened")
                        for phase in range(1, 4)}
    final_diagnostics = {name: final_row[i] for i, name in enumerate(header)
                         if name in diagnostic_names}
    return row_count, len(header), final_diagnostics


def export_canonical(raw_path: Path, case: str, stop: float, metadata: dict, tag: str = "") -> Path:
    """Write reference-compatible observable names with explicit evidence limits."""
    snapshot = Path(metadata["snapshot_dir"])
    extracted = json.loads((snapshot / "topology.json").read_text())["electrical"]
    controls = json.loads((snapshot / "controls.json").read_text())
    net_number = {item["id"]: i for i, item in enumerate(extracted["nets"], 1)}
    port_net = extracted["port_net_index"]
    directory = ROOT / "results" / f"{case}_{stop:g}s{('_' + tag) if tag else ''}"
    directory.mkdir(parents=True, exist_ok=True)
    mapping: dict[str, str] = {}
    for machine in controls["machines"]:
        i, sid = machine["index"], machine["sid"]
        prefix = f"vsg{i:02d}_"
        mapping[prefix + "omega_rad_s"] = f"control_{sid}.omega"
        mapping[prefix + "theta_rad"] = f"control_{sid}.theta"
        mapping[prefix + "p_w"] = f"measuredP_{sid}"
        for phase, letter in enumerate("abc", 1):
            mapping[prefix + f"vabc_v_{letter}"] = f"branch_{sid}.n[{phase}].v"
            mapping[prefix + f"iabc_a_{letter}"] = f"branch_{sid}.i[{phase}]"
    for bus_str, item in extracted["bus_measurements"].items():
        bus = int(bus_str)
        for phase, letter in enumerate("abc", 1):
            port = item["phase_ports"][str(phase)][0]
            net = port_net[port]
            mapping[f"bus{bus:02d}_phase_{letter}"] = f"node[{net_number[net]}].v"
    if case.startswith("L"):
        for phase, letter in enumerate("abc", 1):
            mapping[f"step_branch_iabc_a_{letter}"] = f"stepLoad.p[{phase}].i"
    elif case == "F0":
        for phase, letter in enumerate("abc", 1):
            mapping[f"fault_branch_iabc_a_{letter}"] = f"fault_2725.iFault[{phase}]"
    units = {"time": "s", "omega": "rad/s", "theta": "rad",
             "frequency": "Hz", "bus_voltage": "V instantaneous line-to-line",
             "vsg_voltage": "V instantaneous phase-to-ground", "current": "A instantaneous phase",
             "power": "W instantaneous three-phase",
             "reactive_power": "var instantaneous three-phase",
             "fault_current": "A instantaneous phase"}
    out_file = directory / "signals.csv"
    pending_file = directory / "signals.csv.pending"
    output_names = ["time_s"]
    for i in range(1, 40):
        output_names.extend(f"bus{i:02d}_vllabc_v_{phase}" for phase in "abc")
    for i in range(1, 11):
        p = f"vsg{i:02d}_"
        output_names += [p + "omega_rad_s", p + "theta_rad"]
        output_names += [p + f"vabc_v_{phase}" for phase in "abc"]
        output_names += [p + f"iabc_a_{phase}" for phase in "abc"]
        output_names += [p + "p_w", p + "q_var"]
    if case.startswith("L"):
        output_names += [f"step_branch_iabc_a_{phase}" for phase in "abc"]
    elif case == "F0":
        output_names += [f"fault_branch_iabc_a_{phase}" for phase in "abc"]
    with raw_path.open(newline="") as source, pending_file.open("w", newline="") as output:
        reader = csv.DictReader(source)
        missing = sorted(set(mapping.values()) - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Missing raw outputs: {missing}")
        writer = csv.writer(output)
        writer.writerow(output_names)
        def write_sample(row: dict[str, str]) -> None:
            t = float(row["time"])
            values = {name: float(row[column]) for name, column in mapping.items()}
            output_row: list[float] = [t]
            for i in range(1, 40):
                p = f"bus{i:02d}_phase_"
                va, vb, vc = (values[p + x] for x in "abc")
                output_row += [va-vb, vb-vc, vc-va]
            for i in range(1, 11):
                p = f"vsg{i:02d}_"
                va, vb, vc = (values[p + f"vabc_v_{x}"] for x in "abc")
                ia, ib, ic = (values[p + f"iabc_a_{x}"] for x in "abc")
                q = ((vb-vc)*ia + (vc-va)*ib + (va-vb)*ic)/math.sqrt(3)
                output_row += [values[p + "omega_rad_s"], values[p + "theta_rad"],
                               va, vb, vc, ia, ib, ic, values[p + "p_w"], q]
            if case.startswith("L"):
                output_row += [values[f"step_branch_iabc_a_{phase}"] for phase in "abc"]
            elif case == "F0":
                output_row += [values[f"fault_branch_iabc_a_{phase}"] for phase in "abc"]
            writer.writerow(output_row)
        last = -math.inf
        pending_row = None
        for row in reader:
            t = float(row["time"])
            if t < last:
                raise ValueError("Raw CSV time decreased")
            if pending_row is not None and t > last:
                write_sample(pending_row)
            pending_row = row  # Same-time event rows use the final, right-continuous sample.
            last = t
        if pending_row is not None:
            write_sample(pending_row)
    os.replace(pending_file, out_file)
    canonical_meta = {"status": "completed", "case_id": case,
                      "initialization_mode": "source_startup_candidate",
                      "initialization_note": metadata["initialization_note"],
                      "source_slx_sha256": metadata["source_slx_sha256"],
                      "source_data_sha256": json.loads((snapshot / "cases.json").read_text())["source_data_sha256"],
                      "file_sha256": metadata["file_sha256"],
                      "units": units, "csv_sha256": sha256_file(out_file),
                      "source_raw_csv": str(raw_path), "solver": "dassl", "stop_s": stop,
                      "output_interval_s": metadata["output_interval_s"],
                      "max_step_s": metadata["max_step_s"],
                      "event_sample_selection": "last raw row at repeated timestamp (right-continuous)"}
    if case.startswith("L"):
        breaker = json.loads((snapshot / "cases.json").read_text())["load_step_breaker"]
        canonical_meta["load_step"] = {
            "source_load_sid": 1914, "switch_time_s": breaker["switch_time_s"],
            "breaker_initial_state": breaker["initial_state"],
            "breaker_ron_ohm": breaker["ron_ohm"],
            "breaker_rs_ohm": breaker["rs_ohm"],
            "breaker_cs_f": breaker["cs_f"],
            "breaker_closed_effective_ohm": breaker["closed_effective_ohm"],
            "breaker_open_effective_ohm": breaker["open_effective_ohm"],
            "equivalent": "series Rload plus Rs when open, Ron parallel Rs when closed",
        }
        canonical_meta["load_step_reference_status"] = (
            "MATLAB copy configured with matching explicit breaker parameters; "
            "actual reference trajectory and effective mask export pending")
    pending_meta = directory / "metadata.json.pending"
    pending_meta.write_text(json.dumps(canonical_meta, indent=2) + "\n")
    os.replace(pending_meta, directory / "metadata.json")
    return directory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("B0", "F0", "L5", "L10", "L20"), default="B0")
    parser.add_argument("--stop", type=float, default=None, help="Seconds; default from cases.json")
    parser.add_argument("--interval", type=float, default=1e-4, help="Output interval in seconds")
    precision = json.loads((ROOT / "environment/source_solver_settings.json").read_text())["openmodelica_reference_policy"]
    parser.add_argument("--max-step", type=float, default=precision["max_step_s"], help="Maximum integrator step in seconds; default from source electrical sample time")
    parser.add_argument("--tolerance", type=float, default=precision["relative_tolerance"], help="Relative tolerance; default from local SLX RelTol")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--full-output", action="store_true", help="Retain all internal variables for a short diagnostic run")
    parser.add_argument("--tag", default="", help="Artifact suffix for distinct model revisions")
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("tag may contain letters, digits, underscore and hyphen")
    cases = json.loads((ROOT / "data/cases/cases.json").read_text())
    source_files_original = {
        "slx": ROOT.parent / "IEEEcase39_全VSG/NE39bus.slx",
        "data_m": ROOT.parent / "IEEEcase39_全VSG/NE39bus_data.m",
    }
    source_digest = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                     for key, path in source_files_original.items()}
    if source_digest["slx"] != cases["source_slx_sha256"] or source_digest["data_m"] != cases["source_data_sha256"]:
        raise ValueError("Source files differ from cases.json SHA-256 provenance")
    stop = args.stop if args.stop is not None else cases["cases"][args.case]["duration_s"]
    if stop <= 0 or args.interval <= 0 or args.max_step <= 0 or args.tolerance <= 0:
        parser.error("stop, interval, max-step and tolerance must be positive")
    count = max(1, round(stop / args.interval))
    if abs(count * args.interval - stop) > 1e-10:
        parser.error("stop must be an integer multiple of interval")
    if not OUTPUT.exists() or OUTPUT.read_text() != generate():
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(generate())
    suffix = ("_full" if args.full_output else "") + (("_" + args.tag) if args.tag else "")
    build = ROOT / "build" / f"network_{args.case}_{stop:g}{suffix}{'_check' if args.check_only else ''}"
    build.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / "modelica/VSG39"
    source_files = [model_dir / n for n in ("Components.mo", "Controls.mo", "Network.mo")]
    for file in source_files:
        if not file.exists():
            raise FileNotFoundError(file)
    snapshot_dir = build / "source_snapshot"
    snapshot_dir.mkdir(exist_ok=True)
    loaded_files = []
    for file in source_files:
        target = snapshot_dir / file.name
        shutil.copy2(file, target)
        loaded_files.append(target)
    for name in ("topology.json", "components.json", "controls.json"):
        shutil.copy2(ROOT / "data/extracted" / name, snapshot_dir / name)
    shutil.copy2(ROOT / "data/cases/cases.json", snapshot_dir / "cases.json")
    for path in source_files_original.values():
        shutil.copy2(path, snapshot_dir / path.name)
    for key, path in source_files_original.items():
        if hashlib.sha256((snapshot_dir / path.name).read_bytes()).hexdigest() != source_digest[key]:
            raise RuntimeError(f"Source changed during snapshot: {path}")
    mos = ["loadModel(Modelica, {\"4.1.0\"});", "loadString(\"package VSG39 end VSG39;\");"]
    for file in loaded_files:
        mos.append(f"loadFile({mo_string(str(file))});")
    mos += ["checkModel(VSG39.Network);", "getErrorString();"]
    if not args.check_only:
        model = "VSG39.Network"
        if args.case == "F0":
            mos.append('loadString("within VSG39; model FaultCase extends Network(enableFault=true); end FaultCase;");')
            model = "VSG39.FaultCase"
        elif args.case.startswith("L"):
            fraction = cases["cases"][args.case]["fraction"]
            step_time = cases["cases"][args.case]["step_time_s"]
            mos.append(f'loadString("within VSG39; model LoadCase extends Network(loadStepFraction={fraction:g}, loadStepTime={step_time:g}); end LoadCase;");')
            model = "VSG39.LoadCase"
        variable_filter = ".*" if args.full_output else "control_.*|measuredP_.*|branch_.*|node.*|stepLoad.*|fault_.*"
        mos += [
            f"simulate({model}, startTime=0, stopTime={stop:g}, "
            f"numberOfIntervals={count}, tolerance={args.tolerance:g}, method=\"dassl\", "
            f"outputFormat=\"csv\", variableFilter=\"{variable_filter}\", "
            f"simflags=\"-maxStepSize={args.max_step:g}\");",
            "getErrorString();",
        ]
    script = build / "run.mos"
    script.write_text("\n".join(mos) + "\n")
    source_hashes = {str(file.relative_to(ROOT)): hashlib.sha256((snapshot_dir / file.name).read_bytes()).hexdigest()
                     for file in [*source_files, ROOT / "data/extracted/topology.json",
                                  ROOT / "data/extracted/components.json",
                                  ROOT / "data/extracted/controls.json",
                                  ROOT / "data/cases/cases.json"]}
    source_hashes.update({str(path.relative_to(ROOT.parent)): digest
                          for key, path in source_files_original.items()
                          for digest in [source_digest[key]]})
    canonical_dir = ROOT / "results" / f"{args.case}_{stop:g}s{('_' + args.tag) if args.tag else ''}"
    if not args.check_only:
        canonical_dir.mkdir(parents=True, exist_ok=True)
        (canonical_dir / "metadata.json").write_text(json.dumps({"status": "running", "case_id": args.case}) + "\n")
    started_wall = time.time()
    started_utc = datetime.now(timezone.utc).isoformat()
    started = time.monotonic()
    (build / "run.json").write_text(json.dumps({"status": "running", "case": args.case,
                                                "started_utc": started_utc, "file_sha256": source_hashes}, indent=2) + "\n")
    process = subprocess.Popen(["omc", str(script)], cwd=build, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = process.communicate(timeout=args.timeout)
    except subprocess.TimeoutExpired as exc:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        (build / "omc.log").write_text(stdout + "\nSTDERR\n" + stderr)
        (build / "run.json").write_text(json.dumps({"status": "timeout", "case": args.case,
                                                    "started_utc": started_utc, "file_sha256": source_hashes}, indent=2) + "\n")
        if not args.check_only:
            (canonical_dir / "metadata.json").write_text(json.dumps({"status": "timeout", "case_id": args.case}) + "\n")
        print(f"omc timed out after {args.timeout}s; see {build}", file=sys.stderr)
        return 124
    elapsed = time.monotonic() - started
    log = stdout + "\nSTDERR\n" + stderr
    (build / "omc.log").write_text(log)
    metadata = {"case": args.case, "stop_s": stop, "output_interval_s": args.interval,
                "max_step_s": args.max_step, "tolerance": args.tolerance,
                "elapsed_wall_s": elapsed, "omc_exit_code": process.returncode,
                "started_utc": started_utc,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
                "file_sha256": source_hashes,
                "initialization": "source_startup_candidate",
                "source_startup_limit": "SPS library internal initial states and unconnected Sum input unresolved",
                "steady_state": "not implemented; no periodic operating point available",
                "source_slx_sha256": cases["source_slx_sha256"]}
    metadata["full_output"] = args.full_output
    metadata["snapshot_dir"] = str(snapshot_dir)
    metadata["initialization_note"] = (
        "SPS hidden initial states not yet verified; OpenModelica reported incomplete initial conditions"
        if "The initial conditions are not fully specified" in log else
        "SPS hidden initial states not yet verified; no incomplete-initialization warning in this run")
    metadata["status"] = "omc_finished"
    (build / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    def fail(reason: str) -> int:
        metadata["status"] = "failed"
        metadata["failure_reason"] = reason
        (build / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if not args.check_only:
            (canonical_dir / "metadata.json").write_text(json.dumps({"status": "failed", "case_id": args.case,
                                                                        "failure_reason": reason}) + "\n")
        print(reason, file=sys.stderr)
        return 1
    print(f"build: {build}\nelapsed: {elapsed:.1f}s\nomc exit: {process.returncode}")
    print("\n".join(log.splitlines()[-35:]))
    if process.returncode or any(s in log for s in ("Error:", "Error occurred", "Failed to build model")):
        return fail("OpenModelica reported an error")
    if not args.check_only:
        model_name = ("VSG39.FaultCase" if args.case == "F0" else
                      "VSG39.LoadCase" if args.case.startswith("L") else "VSG39.Network")
        result_path = build / f"{model_name}_res.csv"
        if not result_path.is_file() or result_path.stat().st_mtime < started_wall:
            return fail("Missing or stale result CSV")
        try:
            row_count, column_count, final_diagnostics = validate_csv(result_path, stop)
        except Exception as exc:
            return fail(f"Result CSV validation failed: {exc}")
        metadata.update({"result_rows": row_count,
                         "result_columns": column_count, "result_csv": str(result_path),
                         "result_csv_sha256": sha256_file(result_path)})
        if args.case == "F0":
            metadata["fault_final_contact_state"] = final_diagnostics
        try:
            export_dir = export_canonical(result_path, args.case, stop, metadata, args.tag)
        except Exception as exc:
            return fail(f"Canonical export failed: {exc}")
        metadata["status"] = "completed"
        (build / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"canonical: {export_dir}")
    else:
        metadata["status"] = "check_passed"
        (build / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
