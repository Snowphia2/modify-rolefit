#!/usr/bin/env python3
"""Export an RL-facing FMI 2.0 co-simulation copy of the full EMT model.

The source Modelica files remain untouched. This script creates a named package
snapshot, replaces only the controller M/D parameter declarations with inputs,
and adds a top-level wrapper for the agent interface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT
DEST = SOURCE / "build" / "marl_fmu"
PACKAGE = "VSG39RL"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_copy(destination: Path) -> tuple[list[dict], dict[str, str]]:
    source_package = SOURCE / "modelica" / "VSG39"
    target_package = destination / "snapshot" / PACKAGE
    target_package.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for name in ("package.mo", "Components.mo", "Controls.mo", "Network.mo"):
        source = source_package / name
        text = source.read_text()
        hashes[name] = digest(source)
        if name == "package.mo":
            text = text.replace("package VSG39\n", f"package {PACKAGE}\n", 1)
            text = text.replace("end VSG39;", f"end {PACKAGE};", 1)
        else:
            text = text.replace("within VSG39;", f"within {PACKAGE};", 1)
        if name == "Controls.mo":
            for variable, value in (("M", "0.02"), ("D", "0.2")):
                pattern = rf"    parameter Real {variable} = {re.escape(value)}\b"
                text, count = re.subn(pattern, f"    input Real {variable}", text, count=1)
                if count != 1:
                    raise ValueError(f"Cannot locate controller {variable} declaration")
        (target_package / name).write_text(text)

    controls = json.loads((SOURCE / "data" / "extracted" / "controls.json").read_text())
    machines = sorted(controls["machines"], key=lambda machine: machine["index"])
    if len(machines) != 10 or [m["index"] for m in machines] != list(range(1, 11)):
        raise ValueError("Expected exactly ten indexed controllers")

    topology = json.loads((SOURCE / "data" / "extracted" / "topology.json").read_text())["electrical"]
    number = {net["id"]: i for i, net in enumerate(topology["nets"], 1)}
    port_net = topology["port_net_index"]
    buses = topology["bus_measurements"]
    if set(map(int, buses)) != set(range(1, 40)):
        raise ValueError("Expected measurements for buses 1 through 39")

    lines = [
        f"within {PACKAGE};",
        "model MARLEnv",
        '  "Full three-phase EMT network with 10 dynamic M/D command pairs"',
        "  parameter Real fraction(min=0) = 0.20;",
        '  parameter Real stepTime(unit="s") = 20.0;',
        "  extends Network(loadStepFraction=fraction, loadStepTime=stepTime);",
        "  Modelica.Blocks.Interfaces.RealInput M_cmd[10](each start=0.02);",
        "  Modelica.Blocks.Interfaces.RealInput D_cmd[10](each start=0.2);",
        '  output Real omega[10](each unit="rad/s");',
        '  output Real theta[10](each unit="rad");',
        '  output Real P[10](each unit="W");',
        '  output Real busRms[39](each unit="V") "Instantaneous balanced line-voltage RMS proxy";',
        '  output Real loadP(unit="W");',
        '  output Real stepP(unit="W");',
        "equation",
    ]
    for machine in machines:
        i, sid = machine["index"], machine["sid"]
        lines += [
            f"  control_{sid}.M = M_cmd[{i}];",
            f"  control_{sid}.D = D_cmd[{i}];",
            f"  omega[{i}] = control_{sid}.omega;",
            f"  theta[{i}] = control_{sid}.theta;",
            f"  P[{i}] = measuredP_{sid};",
        ]
    for bus in range(1, 40):
        phases = []
        for phase in range(1, 4):
            port = buses[str(bus)]["phase_ports"][str(phase)][0]
            phases.append(f"node[{number[port_net[port]]}].v")
        a, b, c = phases
        lines.append(
            f"  busRms[{bus}] = sqrt((({a})-({b}))^2/3 + "
            f"(({b})-({c}))^2/3 + (({c})-({a}))^2/3);"
        )
    lines += [
        "  loadP = sum(load_1914.p[k].v*load_1914.p[k].i for k in 1:3);",
        "  stepP = sum(stepLoad.p[k].v*stepLoad.p[k].i for k in 1:3);",
        "  annotation(experiment(StartTime=0, StopTime=22, Tolerance=1e-2, Interval=1e-4));",
        "end MARLEnv;",
    ]
    (target_package / "MARLEnv.mo").write_text("\n".join(lines) + "\n")
    return machines, hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    machines, hashes = package_copy(output)
    package = output / "snapshot" / PACKAGE
    script = output / "build.mos"
    lines = [
        "loadModel(Modelica);",
        f"loadFile({json.dumps(str(package / 'package.mo'))});",
    ]
    lines += [f"loadFile({json.dumps(str(package / name))});" for name in
              ("Components.mo", "Controls.mo", "Network.mo", "MARLEnv.mo")]
    lines += [
        'setCommandLineOptions("--fmiFlags=s:cvode");',
        f"checkModel({PACKAGE}.MARLEnv);",
        "getErrorString();",
        f'buildModelFMU({PACKAGE}.MARLEnv, version="2.0", fmuType="cs");',
        "getErrorString();",
    ]
    script.write_text("\n".join(lines) + "\n")
    with (output / "omc.log").open("w") as log:
        result = subprocess.run(["omc", str(script)], cwd=output, stdout=log,
                                stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
    fmu = output / "MARLEnv.fmu"
    if result.returncode or not fmu.exists():
        raise RuntimeError(f"FMU export failed; inspect {output / 'omc.log'}")
    import zipfile
    with zipfile.ZipFile(fmu) as archive:
        description = ET.fromstring(archive.read("modelDescription.xml"))
        cs = description.find("CoSimulation")
        variables = {v.attrib["name"]: v.attrib for v in
                     description.find("ModelVariables").findall("ScalarVariable")}
        expected = [f"{name}[{i}]" for name in ("M_cmd", "D_cmd") for i in range(1, 11)]
        expected += [f"{name}[{i}]" for name, size in
                     (("omega", 10), ("theta", 10), ("P", 10), ("busRms", 39))
                     for i in range(1, size + 1)]
        expected += ["loadP", "stepP"]
        missing = sorted(set(expected) - variables.keys())
        if cs is None or missing:
            raise RuntimeError(f"Invalid FMU interface: CoSimulation={cs is not None}, missing={missing}")
        bad_inputs = [name for name in expected[:20] if variables[name].get("causality") != "input"]
        if bad_inputs:
            raise RuntimeError(f"M/D commands are not FMI inputs: {bad_inputs}")
        flags = [name for name in archive.namelist() if name.endswith("_flags.json")]
        flags_text = archive.read(flags[0]).decode() if flags else None
    metadata = {
        "fmu": str(fmu), "sha256": digest(fmu), "source_sha256": hashes,
        "machine_sids": [machine["sid"] for machine in machines],
        "fmi_version": description.attrib["fmiVersion"],
        "can_get_set_state": cs.attrib.get("canGetAndSetFMUstate"),
        "can_serialize_state": cs.attrib.get("canSerializeFMUstate"),
        "flags": flags_text,
        "input_names": expected[:20],
        "output_names": expected[20:],
        "busRms_note": "instantaneous balanced three-phase RMS proxy, not windowed RMS",
        "step_note": "CVODE BDF is adaptive; use doStep <=100us for source sample-scale bound",
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: metadata[key] for key in
                      ("fmu", "sha256", "can_get_set_state", "flags")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
