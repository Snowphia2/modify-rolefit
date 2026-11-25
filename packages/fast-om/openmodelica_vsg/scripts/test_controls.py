"""Check SLX control extraction and the standalone Controls.mo analytic step.

Run: python openmodelica_vsg/scripts/test_controls.py [--require-omc]
If omc is installed, also simulate the Modelica package and compare its states
with the closed-form response. --require-omc makes missing omc a failure.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from pathlib import Path

from extract_controls import ROOT, SLX, extract


MODEL = ROOT / "openmodelica_vsg/modelica/VSG39/package.mo"
DATA = ROOT / "openmodelica_vsg/data/extracted/controls.json"
BUILD = ROOT / "openmodelica_vsg/build/controls"
REPORT = ROOT / "openmodelica_vsg/reports/control_validation.json"


def check_extraction() -> None:
    fresh = extract()
    saved = json.loads(DATA.read_text(encoding="utf-8"))
    assert fresh == saved, "controls.json is stale; run extract_controls.py"
    assert len(saved["machines"]) == 10
    assert saved["common_script_parameters"]["M"]["value"] == 0.02
    assert saved["common_script_parameters"]["D"]["value"] == 0.2
    assert saved["script_control_parameters"]["D2"]["expression"] == "M"
    assert saved["script_control_parameters"]["M3"]["expression"] == "D"
    expected = [100, 277.303, 750, 632, 508, 650, 560, 540, 530, 250]
    for machine, mw in zip(saved["machines"], expected):
        assert machine["parameters"]["Pset_W"]["value"] == mw * 1e6
        assert machine["parameters"]["power_gain"]["value"] == 1/1e9
        assert machine["parameters"]["voltage_peak_V"]["expression"] == "(22000/1.732)*1.414"
        assert machine["parameters"]["omega_base_rad_s"]["expression"] == "120*pi"
        assert machine["blocks"]["power_sum"]["inputs"] == "--+"
        assert machine["blocks"]["power_sum"]["incoming"]["1"] == []
        assert len(machine["external_connections"]) == 3
    by_index = {machine["index"]: machine for machine in saved["machines"]}
    assert by_index[2]["effective_D"] == 0.02
    assert by_index[1]["effective_M"] == by_index[3]["effective_M"] == 0.2
    with ZipFile(SLX) as archive:
        for machine in saved["machines"]:
            mask = machine["mask_parameters"]
            outer_xml = ET.fromstring(archive.read(f"simulink/systems/system_{machine['sid']}.xml"))
            for name in ("M", "D"):
                source = mask[name]["source"]
                inner_sid = source.split("#SID=", 1)[1].split("/", 1)[0]
                block = next(b for b in outer_xml.findall("Block") if b.attrib["SID"] == inner_sid)
                raw = block.findtext(f"Mask/MaskParameter[@Name='{name}']/Value")
                assert raw == mask[name]["expression"]
                assert machine[f"effective_{name}"] == mask[name]["value"]
    print("PASS: ten control circuits, parameters, and unconnected inputs trace to SLX")


def check_analytic_formula() -> None:
    # At t=0+ after a 100 MW power deficit: M*der(dw)=0.1 pu.
    m, d, delta_p_pu = 0.02, 0.2, 0.1
    assert math.isclose(delta_p_pu/m, 5.0)
    for tau in (0.0, 0.05, 0.1, 1.0):
        dw = delta_p_pu/d * (1 - math.exp(-d*tau/m))
        theta_offset = delta_p_pu/d * (tau - m/d*(1 - math.exp(-d*tau/m)))
        assert dw >= 0 and theta_offset >= 0
        assert dw <= delta_p_pu/d + 1e-12
    print("PASS: closed-form step has expected initial slope and equilibrium")


def check_omc(required: bool) -> dict:
    omc = shutil.which("omc")
    if omc is None:
        if required:
            raise RuntimeError("omc not on PATH")
        print("SKIP: omc not on PATH; Modelica simulation pending")
        return {"status": "skipped", "reason": "omc not on PATH"}
    BUILD.mkdir(parents=True, exist_ok=True)
    work = BUILD
    model_path = str(MODEL).replace("\\", "/")
    mos = work / "check.mos"
    mos.write_text(
        f'loadFile("{model_path}");\n'
        'getErrorString();\n'
        'simulate(VSG39.Controls.AnalyticStep, stopTime=2, numberOfIntervals=2000, '
        'tolerance=1e-9, outputFormat="csv");\n'
        'getErrorString();\n', encoding="utf-8")
    run = subprocess.run([omc, str(mos)], cwd=work, text=True,
                         capture_output=True, timeout=120)
    (work / "omc.log").write_text(run.stdout + run.stderr, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(f"omc failed:\n{run.stdout}\n{run.stderr}")
    csv_path = work / "VSG39.Controls.AnalyticStep_res.csv"
    if not csv_path.exists():
        raise RuntimeError(f"omc did not write expected CSV:\n{run.stdout}\n{run.stderr}")
    import csv
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    max_dw_error = 0.0
    max_theta_error = 0.0
    for row in rows:
        dw = float(row["controller.deltaOmega"])
        theta = float(row["controller.theta"])
        expected_dw = float(row["expectedDeltaOmega"])
        expected_theta = float(row["expectedTheta"])
        max_dw_error = max(max_dw_error, abs(dw-expected_dw))
        max_theta_error = max(max_theta_error, abs(theta-expected_theta))
    assert max_dw_error < 2e-4, max_dw_error
    assert max_theta_error < 2e-4, max_theta_error
    print(f"PASS: omc simulated {len(rows)} samples; controller matches analytic step")
    return {"status": "passed", "omc_version": subprocess.run([omc, "--version"],
            capture_output=True, text=True, check=True).stdout.strip(),
            "model": "VSG39.Controls.AnalyticStep", "stop_time_s": 2,
            "intervals": 2000, "tolerance": 1e-9, "samples": len(rows),
            "max_delta_omega_error_rad_s": max_dw_error,
            "max_theta_error_rad": max_theta_error,
            "csv": "build/controls/VSG39.Controls.AnalyticStep_res.csv",
            "log": "build/controls/omc.log"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-omc", action="store_true")
    args = parser.parse_args()
    check_extraction()
    check_analytic_formula()
    result = check_omc(args.require_omc)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
