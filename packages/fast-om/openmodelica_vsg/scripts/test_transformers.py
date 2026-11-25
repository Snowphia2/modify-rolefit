#!/usr/bin/env python3
"""用原 SLX SID 722 参数验证 Modelica 变压器功率符号及 D1 相移。"""

from __future__ import annotations

import cmath
import csv
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "modelica" / "VSG39"
COMPONENTS = ROOT / "data" / "extracted" / "components.json"
BUILD = ROOT / "build" / "transformer_probe"
REPORT = ROOT / "build" / "reports" / "transformer_probe.json"
FIELDS = ("time", "pPrimary", "pSecondary", "pLoad", "vPrimaryA", "vSecondaryA")


def source_parameter_check() -> dict:
    data = json.loads(COMPONENTS.read_text(encoding="utf-8"))
    item = next(x for x in data["transformers"] if x["sid"] == "722")
    p = item["resolved"]
    expected = {"Snom": 1000e6, "f": 60, "V1ll": 22000, "V2ll": 345000,
                "R1pu": 0.003, "X1pu": 0, "R2pu": 0.003, "X2pu": 0.232,
                "Rmpu": 500, "Xmpu": 500}
    actual = {"Snom": p["NominalPower"][0], "f": p["NominalPower"][1],
              "V1ll": p["Winding1"][0], "R1pu": p["Winding1"][1],
              "X1pu": p["Winding1"][2], "V2ll": p["Winding2"][0],
              "R2pu": p["Winding2"][1], "X2pu": p["Winding2"][2],
              "Rmpu": p["Rm"], "Xmpu": p["Lm"]}
    for name, value in expected.items():
        assert math.isclose(actual[name], value, rel_tol=1e-12, abs_tol=1e-12), (name, actual[name], value)
    assert item["raw"]["Winding1Connection"] == "Delta (D1)"
    assert item["raw"]["Winding2Connection"] == "Yg"
    return actual


def simulate(model: str) -> tuple[list[dict[str, float]], str]:
    script = BUILD / f"{model}.mos"
    model_name = f"VSG39.TransformerTests.{model}"
    result = BUILD / f"{model_name}_res.csv"
    if result.exists():
        result.unlink()
    statements = ["loadModel(Modelica);", 'loadString("package VSG39 end VSG39;");']
    for name in ("Components.mo", "TransformerTests.mo"):
        statements.append(f'loadFile("{(MODEL_DIR / name).as_posix()}");')
    statements += [f"checkModel({model_name});",
                   f'simulate({model_name}, startTime=0, stopTime=0.5, numberOfIntervals=5000, '
                   'tolerance=1e-6, method="dassl", outputFormat="csv");',
                   "getErrorString();"]
    script.write_text("\n".join(statements) + "\n", encoding="utf-8")
    completed = subprocess.run(["omc", str(script)], cwd=BUILD, capture_output=True, text=True, check=True)
    log = completed.stdout + completed.stderr
    (BUILD / f"{model}.log").write_text(log, encoding="utf-8")
    assert result.exists() and "simulation finished successfully" in log, log[-4000:]
    with result.open(newline="", encoding="utf-8") as stream:
        rows = [{key: float(value) for key, value in row.items() if key in FIELDS}
                for row in csv.DictReader(stream)]
    return rows, str(result.relative_to(ROOT))


def summary(rows: list[dict[str, float]]) -> dict[str, float]:
    # 末尾完整三周期，半开区间避免首尾同相采样点重复计权。
    window = [r for r in rows if 0.45 <= r["time"] < 0.5]
    assert len(window) == 500, len(window)
    mean = lambda key: sum(r[key] for r in window) / len(window)
    harmonic = lambda key: sum(r[key] * cmath.exp(-1j*2*math.pi*60*r["time"])
                               for r in window)
    v1, v2 = harmonic("vPrimaryA"), harmonic("vSecondaryA")
    phase = math.degrees(cmath.phase(v2 / v1))
    return {"window_start_s": window[0]["time"], "window_end_s": window[-1]["time"],
            "samples": len(window), "p_primary_mean_W": mean("pPrimary"),
            "p_secondary_mean_W": mean("pSecondary"),
            "v_primary_rms_V": math.sqrt(sum(r["vPrimaryA"]**2 for r in window)/len(window)),
            "v_secondary_rms_V": math.sqrt(sum(r["vSecondaryA"]**2 for r in window)/len(window)),
            "secondary_lead_deg": phase,
            **({"p_load_mean_W": mean("pLoad")} if "pLoad" in window[0] else {})}


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    params = source_parameter_check()
    open_rows, open_csv = simulate("OpenCircuit")
    loaded_rows, loaded_csv = simulate("Loaded")
    open_case, loaded = summary(open_rows), summary(loaded_rows)
    assert 29 <= open_case["secondary_lead_deg"] <= 31, open_case
    assert abs(open_case["p_secondary_mean_W"]) < 1e-5
    assert loaded["p_primary_mean_W"] > 0 and loaded["p_secondary_mean_W"] < 0
    assert abs(loaded["p_load_mean_W"] + loaded["p_secondary_mean_W"]) < 1e-5
    assert loaded["p_primary_mean_W"] + loaded["p_secondary_mean_W"] > 0
    report = {"generated_utc": datetime.now(timezone.utc).isoformat(),
              "source_sid": "722", "source_parameters": params,
              "source_slx_sha256": json.loads(COMPONENTS.read_text())["sources"]["slx"]["sha256"],
              "omc_version": subprocess.run(["omc", "--version"], capture_output=True, text=True,
                                             check=True).stdout.strip(),
              "simulation": {"stop_time_s": 0.5, "method": "dassl", "tolerance": 1e-6,
                             "number_of_intervals": 5000},
              "open_circuit": {"csv": open_csv, **open_case},
              "loaded_100MW_resistor": {"csv": loaded_csv, **loaded}}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(REPORT), "open_circuit": open_case,
                      "loaded_100MW_resistor": loaded}, ensure_ascii=False))


if __name__ == "__main__":
    main()
