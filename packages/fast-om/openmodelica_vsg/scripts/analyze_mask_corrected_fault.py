#!/usr/bin/env python3
"""Inspect the isolated 10.7 s fault replay and draw Scope1-style frequency plots."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/network_F0_20_mask_corrected_20261009"
RESULT = ROOT / "results/F0_20s_mask_corrected_20261009"
OMEGA_BASE = 2 * math.pi * 60
COLORS = ("#d4a017", "#1685e8", "#e47b38", "#6aaf44", "#9c69b9",
          "#b75871", "#30a79b", "#8a7049", "#708ca8", "#c66cb0")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw(time: np.ndarray, pu: np.ndarray, name: str, lo: float, hi: float,
         opening: dict[str, float]) -> None:
    selected = (time >= lo) & (time <= hi)
    fig, ax = plt.subplots(figsize=(13.5, 6.8))
    for i in range(10):
        ax.plot(time[selected], pu[selected, i], color=COLORS[i], lw=1.3 if i == 1 else 0.9,
                alpha=1 if i == 1 else 0.85, label=f"DG{i+1}", rasterized=True,
                zorder=5 if i == 1 else 2)
    if lo <= 10 <= hi:
        ax.axvline(10, color="#b63434", ls="--", lw=1, label="Fault on 10 s")
    if lo <= 10.7 <= hi:
        ax.axvline(10.7, color="#e48f20", ls="--", lw=1, label="Clear command 10.7 s")
        ax.axvspan(min(opening.values()), max(opening.values()), color="#e48f20", alpha=.18,
                   label="Actual phase openings")
    ax.set(xlim=(lo, hi), xlabel="Time (s)", ylabel="Frequency (pu)",
           title="OpenModelica VSG39 | corrected mask M/D | 10.7 s clear command")
    ax.grid(alpha=.25)
    ax.legend(ncol=6, fontsize=8, loc="upper right")
    fig.text(.5, .015, "Native candidate: frequency = omega / (2π × 60). MATLAB/SPS trajectory parity is unverified.",
             ha="center", fontsize=8, color="0.35")
    fig.subplots_adjust(left=.08, right=.98, top=.92, bottom=.14)
    fig.savefig(RESULT / name, dpi=170)
    plt.close(fig)


def main() -> None:
    run = json.loads((BUILD / "run.json").read_text())
    if run.get("status") != "completed":
        raise RuntimeError(f"Replay is {run.get('status')}; no metrics will be published")
    controls = json.loads((BUILD / "source_snapshot/controls.json").read_text())
    machines = sorted(controls["machines"], key=lambda item: item["index"])
    if [item["index"] for item in machines] != list(range(1, 11)):
        raise ValueError("Expected DG1..DG10 in source order")
    sids = [item["sid"] for item in machines]
    parameter_names = {f"control_{sid}.{field}" for sid in sids for field in ("M", "D", "Pset_W")}
    parameter_names |= {"faultOn", "faultOff", "enableFault"}
    compiled_parameters = {}
    for variable in ET.parse(BUILD / "VSG39.FaultCase_init.xml").iter("ScalarVariable"):
        name = variable.attrib.get("name")
        if name in parameter_names:
            value = next((child.attrib.get("start") for child in variable if child.tag in ("Real", "Boolean")), None)
            compiled_parameters[name] = value
    if set(compiled_parameters) != parameter_names:
        raise ValueError(f"Missing compiled runtime parameters: {sorted(parameter_names - set(compiled_parameters))}")
    for machine in machines:
        sid = machine["sid"]
        expected = {"M": machine["effective_M"], "D": machine["effective_D"],
                    "Pset_W": machine["parameters"]["Pset_W"]["value"]}
        for field, value in expected.items():
            if not math.isclose(float(compiled_parameters[f"control_{sid}.{field}"]), value, rel_tol=1e-12):
                raise ValueError(f"Compiled {field} disagrees with source extraction for DG{machine['index']}")
    cols = (["time"] + [f"control_{sid}.omega" for sid in sids]
            + [f"control_{sid}.theta" for sid in sids]
            + [f"fault_2725.actualOpenTime[{phase}]" for phase in (1, 2, 3)])
    csv_path = Path(run["result_csv"])
    frame = pd.read_csv(csv_path, usecols=cols).drop_duplicates("time", keep="last")
    time = frame.time.to_numpy(dtype=float)
    omega = frame[[f"control_{sid}.omega" for sid in sids]].to_numpy(dtype=float)
    theta = frame[[f"control_{sid}.theta" for sid in sids]].to_numpy(dtype=float)
    if (len(time) < 20001 or abs(time[0]) > 1e-8 or abs(time[-1] - 20) > 1e-7
            or np.any(np.diff(time) <= 0) or not np.isfinite(omega).all()
            or not np.isfinite(theta).all()):
        raise ValueError("Incomplete, nonmonotonic, or nonfinite trajectory")
    pu = omega / OMEGA_BASE
    opening = {str(i): float(frame[f"fault_2725.actualOpenTime[{i}]"].iloc[-1]) for i in (1, 2, 3)}
    if not all(10.7 <= value < 11 for value in opening.values()):
        raise ValueError(f"Unexpected actual phase openings: {opening}")
    baseline_index = int(np.argmin(abs(time - 9.9)))
    if abs(time[baseline_index] - 9.9) > 1e-6:
        raise ValueError("No 9.9 s prefault reference")
    last5 = time >= 15
    gap_hz = (omega[last5].max(axis=1) - omega[last5].min(axis=1)) / (2 * math.pi)
    pair_slip = {}
    for i in range(10):
        for j in range(i + 1, 10):
            relative = theta[:, i] - theta[:, j]
            displacement = relative - relative[baseline_index]
            positions = np.flatnonzero(abs(displacement) >= 2 * math.pi)
            if len(positions):
                pair_slip[f"DG{i+1}-DG{j+1}"] = float(time[positions[0]])
    output = {
        "status": "completed", "scope": "native Modelica candidate; MATLAB/SPS parity unverified",
        "build_run_json": str(BUILD / "run.json"), "source_hashes": run["file_sha256"],
        "compiled_init_xml_sha256": digest(BUILD / "VSG39.FaultCase_init.xml"),
        "compiled_runtime_parameters": compiled_parameters,
        "raw_csv_sha256": digest(csv_path), "actual_open_time_s": opening,
        "sample_count_unique": len(time), "last5_window_s": [15, 20],
        "DG2_last5_frequency_pu_min": float(pu[last5, 1].min()),
        "DG2_last5_frequency_pu_max": float(pu[last5, 1].max()),
        "DG2_last5_frequency_pu_start": float(pu[last5, 1][0]),
        "DG2_last5_frequency_pu_end": float(pu[last5, 1][-1]),
        "last5_max_pairwise_frequency_gap_hz": float(gap_hz.max()),
        "last5_pairwise_frequency_gap_hz_end": float(gap_hz[-1]),
        "first_360_degree_pairwise_slip_since_9p9_s": pair_slip,
        "any_pairwise_slip_since_9p9_s": bool(pair_slip),
        "criterion": "Pair slip means an unwrapped pairwise theta difference changes >= 2pi rad relative to t=9.9 s",
    }
    RESULT.mkdir(exist_ok=True)
    draw(time, pu, "frequency_pu_0_20s.png", 0, 20, opening)
    draw(time, pu, "frequency_pu_15_20s.png", 15, 20, opening)
    (RESULT / "fault_analysis.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
