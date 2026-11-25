"""P2 isolated composition check: VSG1 + actual T2812/line1067/load2701 values.

Run from any directory: python openmodelica_vsg/scripts/test_single_machine.py
The network is deliberately truncated at bus 9. Results are component checks,
not a source-grid startup or a MATLAB/Simulink equivalence claim.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "openmodelica_vsg/modelica/VSG39/package.mo"
BUILD = ROOT / "openmodelica_vsg/build/single_machine"
REPORT = ROOT / "openmodelica_vsg/reports/single_machine_validation.json"


def simulate(work: Path, name: str, step_fraction: float) -> list[dict[str, float]]:
    omc = shutil.which("omc")
    if omc is None:
        raise RuntimeError("omc not found on PATH")
    mos = work / f"{name}.mos"
    mos.write_text(
        f'loadFile("{PACKAGE.as_posix()}");\n'
        'getErrorString();\n'
        f'simulate(VSG39.SingleMachine, stopTime=0.2, numberOfIntervals=2000, '
        f'tolerance=1e-7, outputFormat="csv", fileNamePrefix="{name}", '
        f'simflags="-override=stepFraction={step_fraction}");\n'
        'getErrorString();\n', encoding="utf-8")
    result = subprocess.run([omc, str(mos)], cwd=work, text=True,
                            capture_output=True, timeout=120)
    (work / f"{name}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    path = work / f"{name}_res.csv"
    if result.returncode or not path.exists() or "LOG_SUCCESS" not in result.stdout:
        raise RuntimeError(f"{name} failed:\n{result.stdout}\n{result.stderr}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [{k: float(v) for k, v in row.items() if v}
                for row in csv.DictReader(stream)]
    assert len(rows) >= 2001
    return rows


def nearest(rows: list[dict[str, float]], t: float) -> dict[str, float]:
    return min(rows, key=lambda row: abs(row["time"] - t))


def check_trajectory(rows: list[dict[str, float]], name: str) -> dict:
    keys = ("measuredP", "sourcePower", "loadPower", "copperAndCoreLoss",
            "storedEnergy", "energyResidual", "control.deltaOmega",
            "phaseOrderIndicator", "control.vabc[1]", "control.vabc[2]",
            "control.vabc[3]")
    for row in rows:
        assert all(math.isfinite(row[key]) for key in keys), (name, row["time"])
        assert row["phaseOrderIndicator"] > 0, (name, row["time"])
        phase_sum = sum(row[f"control.vabc[{k}]"] for k in (1, 2, 3))
        assert abs(phase_sum) < 1e-6, (name, row["time"], phase_sum)
        assert abs(row["energyResidual"]) < 1e-2, (name, row["time"])
    # Independent integral balance on a smooth post-startup interval.
    segment = [r for r in rows if 0.12 <= r["time"] <= 0.2]
    supplied = [r["sourcePower"] - r["loadPower"] - r["copperAndCoreLoss"]
                for r in segment]
    integral = sum(0.5*(supplied[i]+supplied[i+1])*
                   (segment[i+1]["time"]-segment[i]["time"])
                   for i in range(len(segment)-1))
    delta_energy = segment[-1]["storedEnergy"] - segment[0]["storedEnergy"]
    assert abs(integral-delta_energy) < 200, (name, integral, delta_energy)
    summary = {"samples": len(rows),
               "max_abs_energy_residual_W": max(abs(r["energyResidual"]) for r in rows),
               "integrated_energy_error_J": abs(integral-delta_energy),
               "max_abs_phase_sum_V": max(abs(sum(r[f"control.vabc[{k}]"] for k in (1,2,3))) for r in rows),
               "min_phase_order_indicator": min(r["phaseOrderIndicator"] for r in rows),
               "csv": f"build/single_machine/single_{name}_res.csv",
               "log": f"build/single_machine/single_{name}.log"}
    print(f"PASS {name}: finite states, ABC phase order, energy residual <0.01 W; "
          f"integrated balance error {abs(integral-delta_energy):.3g} J")
    return summary


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    work = BUILD
    base = simulate(work, "single_base", 0.0)
    step = simulate(work, "single_step", 0.1)
    base_metrics = check_trajectory(base, "base")
    step_metrics = check_trajectory(step, "step")
    before_base, before_step = nearest(base, 0.09), nearest(step, 0.09)
    assert abs(before_base["loadPower"] - before_step["loadPower"]) < 1e-3
    assert abs(before_base["control.deltaOmega"] - before_step["control.deltaOmega"]) < 1e-7
    after_base, after_step = nearest(base, 0.2), nearest(step, 0.2)
    assert after_step["loadPower"] > after_base["loadPower"] + 5e5
    assert after_step["measuredP"] > after_base["measuredP"] + 5e5
    assert after_step["control.deltaOmega"] < after_base["control.deltaOmega"] - 1e-4
    print("PASS step: load and measured power rise; controller frequency falls relative to base")
    print(f"At 0.2 s: load ΔP={after_step['loadPower']-after_base['loadPower']:.1f} W, "
          f"measured ΔP={after_step['measuredP']-after_base['measuredP']:.1f} W, "
          f"Δomega={after_step['control.deltaOmega']-after_base['control.deltaOmega']:.6f} rad/s")
    summary = {"status": "passed", "omc_version": subprocess.run([shutil.which("omc"), "--version"],
               capture_output=True, text=True, check=True).stdout.strip(),
               "model": "VSG39.SingleMachine", "stop_time_s": 0.2,
               "intervals": 2000, "tolerance": 1e-7,
               "source_devices": {"vsg_sid": "2772", "transformer_sid": "2812",
                                  "line_sid": "1067", "load_sid": "2701"},
               "base": base_metrics, "step": step_metrics,
               "step_fraction": 0.1, "step_time_s": 0.1,
               "delta_load_power_at_0_2s_W": after_step["loadPower"]-after_base["loadPower"],
               "delta_measured_power_at_0_2s_W": after_step["measuredP"]-after_base["measuredP"],
               "delta_omega_at_0_2s_rad_s": after_step["control.deltaOmega"]-after_base["control.deltaOmega"]}
    REPORT.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
