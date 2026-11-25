"""Export full three-phase EMT network matrices from the Modelica source.

Only the 10 nonlinear VSG controllers are detached. The source RL branches,
lines, transformers, loads, and fault element retain their Modelica equations.
Each scenario is linearized separately because the switched load changes the
network matrices. The exported measured power is computed externally as the
instantaneous dot product of source-node voltage and branch current.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "modelica" / "VSG39"
DEFAULT_OUT = ROOT / "build" / "marl_linear"


def make_wrapper(fraction: int, period: str) -> tuple[str, list[str]]:
    source = (MODEL / "Network.mo").read_text()
    model_name = f"NetworkLinearF{fraction}{period.title()}"
    source = source.replace("model Network\n", f"model {model_name}\n", 1)
    source = source.replace("end Network;", f"end {model_name};")
    ids = re.findall(r"Controls\.Original control_(\d+)\([^;]+;", source)
    if len(ids) != 10:
        raise ValueError(f"Expected ten VSG controllers; got {ids}")
    source = re.sub(r"^  Controls\.Original control_\d+\([^;]+;\n", "", source, flags=re.M)
    source = re.sub(r"^  control_\d+\.Pmeas_W = measuredP_\d+;\n", "", source, flags=re.M)
    source = re.sub(r"^  Real measuredP_\d+\(unit=\"W\"\);\n", "", source, flags=re.M)
    source = re.sub(r"^  measuredP_\d+ = .*;\n", "", source, flags=re.M)
    source = source.replace("loadStepFraction(min=0) = 0", f"loadStepFraction(min=0) = {fraction}")
    source = source.replace('loadStepTime(unit="s") = 1',
                            f'loadStepTime(unit="s") = {20 if period == "pre" else -1}')
    source = source.replace(
        "  Modelica.Electrical.Analog.Interfaces.Pin node[120];",
        "  Modelica.Electrical.Analog.Interfaces.Pin node[120];\n"
        "  Modelica.Blocks.Interfaces.RealInput u[30];\n"
        "  output Real sourceCurrent[30];\n"
        "  output Real sourceNodeVoltage[30];\n"
        "  output Real nodeVoltage[120];",
    )
    for j, machine_id in enumerate(ids):
        source = source.replace(
            f"source_{machine_id}.v[k] = control_{machine_id}.vabc[k];",
            f"source_{machine_id}.v[k] = u[{3*j}+k];",
        )
        marker = f"  for k in 1:3 loop\n    source_{machine_id}.v[k]"
        source = source.replace(
            marker,
            f"  for k in 1:3 loop\n"
            f"    sourceCurrent[{3*j}+k] = branch_{machine_id}.i[k];\n"
            f"    sourceNodeVoltage[{3*j}+k] = branch_{machine_id}.n[k].v;\n"
            f"    source_{machine_id}.v[k]",
        )
    # Only the final top-level equation block receives this loop.
    anchor = f"  for k in 1:3 loop\n    sourceCurrent[0+k]"
    source = source.replace(anchor, "  for j in 1:120 loop\n    nodeVoltage[j] = node[j].v;\n  end for;\n" + anchor, 1)
    return source, ids


def parse_vector(text: str, name: str, size: int) -> np.ndarray:
    match = re.search(rf"parameter Real {name}\[[^]]+\] = \{{([^}}]+)\}};", text)
    if not match:
        raise ValueError(f"Missing {name}")
    array = np.fromstring(match.group(1), sep=",")
    if array.shape != (size,):
        raise ValueError(f"Bad {name} shape: {array.shape}")
    return array


def parse_matrix(text: str, name: str, shape: tuple[int, int]) -> np.ndarray:
    match = re.search(rf"parameter Real {name}\[[^]]+\] =\s*\[([^]]+)\];", text)
    if not match:
        raise ValueError(f"Missing {name}")
    rows = [np.fromstring(row, sep=",") for row in match.group(1).split(";")]
    matrix = np.stack(rows)
    if matrix.shape != shape:
        raise ValueError(f"Bad {name} shape: {matrix.shape}, expected {shape}")
    return matrix


def parse_names(text: str, symbol: str, size: int) -> list[str]:
    names: list[str | None] = [None] * size
    for name, index in re.findall(rf"Real '{symbol}_(.*?)' = {symbol}\[(\d+)\];", text):
        names[int(index) - 1] = name
    if any(name is None for name in names):
        raise ValueError(f"Missing {symbol} names")
    return [str(name) for name in names]


def parse_linearized(path: Path) -> dict[str, np.ndarray | list[str]]:
    text = path.read_text()
    dims = [int(re.search(rf"parameter Integer {key} = (\d+)", text).group(1)) for key in "nmp"]
    n, m, p = dims
    return {
        "A": parse_matrix(text, "A", (n, n)),
        "B": parse_matrix(text, "B", (n, m)),
        "C": parse_matrix(text, "C", (p, n)),
        "D": parse_matrix(text, "D", (p, m)),
        "x0": parse_vector(text, "x0", n),
        "u0": parse_vector(text, "u0", m),
        "state_names": parse_names(text, "x", n),
        "input_names": parse_names(text, "u", m),
        "output_names": parse_names(text, "y", p),
    }


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    source_hashes = {name: hashlib.sha256((MODEL / name).read_bytes()).hexdigest()
                     for name in ("Network.mo", "Components.mo")}
    network_source = (MODEL / "Network.mo").read_text()
    topology = json.loads((ROOT / "data" / "extracted" / "topology.json").read_text())
    electrical = topology["electrical"]
    voltage_node_indices: list[int] = []
    for bus_id in range(1, 40):
        phase_ports = electrical["bus_measurements"][str(bus_id)]["phase_ports"]
        for phase_id in range(1, 4):
            port = phase_ports[str(phase_id)][0]
            net = electrical["port_net_index"][port]
            voltage_node_indices.append(int(net.removeprefix("net_")) - 1)
    if len(set(voltage_node_indices)) != 117:
        raise ValueError("Bus measurement mapping is not one-to-one")
    expected_names: tuple[list[str], list[str], list[str]] | None = None
    manifest: dict[str, object] = {"source_sha256": source_hashes, "scenarios": {},
                                   "description": "Full 3-phase EMT network; 30 source voltages in; 30 currents, 30 source-node voltages, 120 node voltages out.",
                                   "voltage_node_indices": voltage_node_indices}
    for fraction in (3, 4, 5):
        for period in ("pre", "post"):
            key = f"f{fraction}_{period}"
            work = out / key
            work.mkdir(exist_ok=True)
            wrapper, machine_ids = make_wrapper(fraction, period)
            (work / "NetworkLinear.mo").write_text(wrapper)
            (work / "linearize.mos").write_text(
                'setCommandLineOptions("--maxSizeLinearization=2000");\n'
                'loadModel(Modelica, {"4.1.0"});\n'
                'loadString("package VSG39 end VSG39;");\n'
                f'loadFile("{(MODEL / "Components.mo").resolve()}");\n'
                'loadFile("NetworkLinear.mo");\n'
                f'checkModel(VSG39.NetworkLinearF{fraction}{period.title()});\n'
                'getErrorString();\n'
                f'linearize(VSG39.NetworkLinearF{fraction}{period.title()}, startTime=0, stopTime=0.001, numberOfIntervals=1, tolerance=1e-6);\n'
                'getErrorString();\n'
            )
            result = subprocess.run(["omc", "linearize.mos"], cwd=work,
                                    capture_output=True, text=True, check=False)
            (work / "omc.log").write_text(result.stdout + result.stderr)
            matrix_path = work / "linearized_model.mo"
            if result.returncode or not matrix_path.exists() or matrix_path.stat().st_size == 0:
                raise RuntimeError(f"{key}: linearization failed; see {work / 'omc.log'}")
            data = parse_linearized(matrix_path)
            names = (data["state_names"], data["input_names"], data["output_names"])
            if expected_names is None:
                expected_names = names
            elif names != expected_names:
                raise ValueError(f"{key}: state/input/output order changed; refusing misaligned matrices")
            np.savez_compressed(out / f"{key}.npz", **data)
            manifest["scenarios"][key] = {"file": f"{key}.npz", "n": len(data["state_names"]),
                                           "m": len(data["input_names"]), "p": len(data["output_names"]),
                                           "loadStepFraction": fraction,
                                           "loadStepTime": 20 if period == "pre" else -1,
                                           "sha256": hashlib.sha256((out / f"{key}.npz").read_bytes()).hexdigest()}
            print(f"{key}: A{data['A'].shape} B{data['B'].shape} C{data['C'].shape} D{data['D'].shape}", flush=True)
    manifest["machine_ids"] = machine_ids
    manifest["pset_w"] = [float(re.search(
        rf"Controls\.Original control_{machine_id}\(Pset_W=([^,]+)", network_source
    ).group(1)) for machine_id in machine_ids]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(parser.parse_args().out)
