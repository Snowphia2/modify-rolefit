"""Synthetic protocol checks; no MATLAB result is implied."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "scripts" / "compare_reference.py"
LIMITS = ROOT / "data" / "cases" / "thresholds_candidate.json"


def write_run(directory: Path, *, frequency_shift: float = 0,
              units: str = "rad/s", initialization: str = "source_startup",
              case: str = "B0", breaker_ron: float = 0.001,
              event_selection: str = "last raw row at repeated timestamp (right-continuous)") -> None:
    directory.mkdir()
    csv_path = directory / "signals.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "vsg01_omega_rad_s", "vsg01_theta_rad",
                         "vsg01_p_w", "vsg01_q_var", "bus08_vllabc_v_a"])
        for index in range(1001):
            t = index / 10000
            writer.writerow([t, 2 * 3.141592653589793 * (60 + frequency_shift),
                             2 * 3.141592653589793 * 60 * t, 1e8, 0, 1000])
    meta = {
        "status": "completed", "case_id": case,
        "initialization_mode": initialization,
        "source_slx_sha256": "synthetic_slx", "source_data_sha256": "synthetic_data",
        "units": {"time": "s", "omega": units},
        "event_sample_selection": event_selection,
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    if case.startswith("L"):
        meta["load_step"] = {
            "source_load_sid": 1914, "switch_time_s": 1,
            "breaker_initial_state": "open", "breaker_ron_ohm": breaker_ron,
            "breaker_rs_ohm": 1e6, "breaker_cs_f": "inf",
            "breaker_open_effective_ohm": 1e6,
            "breaker_closed_effective_ohm": 1 / (1 / breaker_ron + 1 / 1e6),
        }
    (directory / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")


def invoke(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(COMPARE), "--reference", str(tmp_path / "reference"),
         "--candidate", str(tmp_path / "candidate"), "--thresholds", str(LIMITS),
         "--output", str(tmp_path / "comparison.json")],
        capture_output=True, text=True, check=False,
    )


def test_exceedance_is_reported_without_acceptance(tmp_path: Path) -> None:
    write_run(tmp_path / "reference")
    write_run(tmp_path / "candidate", frequency_shift=0.03)
    result = invoke(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["acceptance"] == "thresholds_not_frozen"
    check = report["threshold_observations"]["vsg01_frequency_hz/full"]
    assert check["exceeded"] is True
    assert check["observed"] > check["limit"] == 0.02


def test_mismatched_units_are_rejected(tmp_path: Path) -> None:
    write_run(tmp_path / "reference")
    write_run(tmp_path / "candidate", units="Hz")
    result = invoke(tmp_path)
    assert result.returncode != 0
    assert "units mismatch" in result.stderr
    assert not (tmp_path / "comparison.json").exists()


def test_mismatched_initialization_is_rejected(tmp_path: Path) -> None:
    write_run(tmp_path / "reference")
    write_run(tmp_path / "candidate", initialization="steady_state")
    result = invoke(tmp_path)
    assert result.returncode != 0
    assert "initialization_mode mismatch" in result.stderr


def test_mismatched_breaker_resistance_is_rejected(tmp_path: Path) -> None:
    write_run(tmp_path / "reference", case="L10")
    write_run(tmp_path / "candidate", case="L10", breaker_ron=0.01)
    result = invoke(tmp_path)
    assert result.returncode != 0
    assert "Load-step metadata mismatch: breaker_ron_ohm" in result.stderr


def test_mismatched_event_sample_selection_is_rejected(tmp_path: Path) -> None:
    write_run(tmp_path / "reference")
    write_run(tmp_path / "candidate", event_selection="first raw row at repeated timestamp")
    result = invoke(tmp_path)
    assert result.returncode != 0
    assert "event_sample_selection mismatch" in result.stderr


def test_candidate_export_keeps_last_same_time_row(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a minimal 39-bus/10-machine snapshot to exercise the real exporter."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import run_case
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(run_case, "ROOT", tmp_path)
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    nets = [{"id": f"net{i}"} for i in range(1, 118)]
    port_net = {}
    bus_measurements = {}
    for bus in range(1, 40):
        phase_ports = {}
        for phase in range(1, 4):
            n = (bus - 1) * 3 + phase
            port = f"port{n}"
            port_net[port] = f"net{n}"
            phase_ports[str(phase)] = [port]
        bus_measurements[str(bus)] = {"phase_ports": phase_ports}
    (snapshot / "topology.json").write_text(json.dumps({"electrical": {
        "nets": nets, "port_net_index": port_net,
        "bus_measurements": bus_measurements}}))
    machines = [{"index": i, "sid": 2000+i} for i in range(1, 11)]
    (snapshot / "controls.json").write_text(json.dumps({"machines": machines}))
    (snapshot / "cases.json").write_text(json.dumps({"source_data_sha256": "synthetic"}))
    raw = tmp_path / "raw.csv"
    fields = ["time"] + [f"node[{i}].v" for i in range(1, 118)]
    for machine in machines:
        sid = machine["sid"]
        fields.extend([f"control_{sid}.omega", f"control_{sid}.theta",
                       f"measuredP_{sid}"])
        fields.extend(f"branch_{sid}.n[{p}].v" for p in range(1, 4))
        fields.extend(f"branch_{sid}.i[{p}]" for p in range(1, 4))
    with raw.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for time, omega in [(0, 377), (0, 999), (0.0001, 378)]:
            row = {name: 0 for name in fields}
            row["time"] = time
            row["control_2001.omega"] = omega
            writer.writerow(row)
    metadata = {"snapshot_dir": str(snapshot), "initialization_note": "synthetic",
                "source_slx_sha256": "synthetic", "file_sha256": "synthetic",
                "output_interval_s": 0.0001, "max_step_s": 0.0001}
    directory = run_case.export_canonical(raw, "B0", 0.0001, metadata, tag="test")
    with (directory / "signals.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert float(rows[0]["time_s"]) == 0
    assert float(rows[0]["vsg01_omega_rad_s"]) == 999
    assert float(rows[1]["vsg01_omega_rad_s"]) == 378
    exported = json.loads((directory / "metadata.json").read_text())
    assert exported["event_sample_selection"] == (
        "last raw row at repeated timestamp (right-continuous)")
