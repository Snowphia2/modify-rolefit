"""Extract the ten effective VSG control circuits from the original SLX.

Run from any directory: python openmodelica_vsg/scripts/extract_controls.py
Only the checked-in SLX and .m script are read. No MATLAB defaults are invented.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "IEEEcase39_全VSG"
SLX = SOURCE / "NE39bus.slx"
SCRIPT = SOURCE / "NE39bus_data.m"
OUTPUT = ROOT / "openmodelica_vsg/data/extracted/controls.json"


def properties(element: ET.Element | None) -> dict[str, str]:
    return {p.attrib["Name"]: p.text or "" for p in element.findall("P")} if element is not None else {}


def safe_number(expression: str) -> float:
    """Evaluate numeric MATLAB literals used by this model, without eval()."""
    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "pi":
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): return left + right
            if isinstance(node.op, ast.Sub): return left - right
            if isinstance(node.op, ast.Mult): return left * right
            if isinstance(node.op, ast.Div): return left / right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "sqrt" and len(node.args) == 1:
            return math.sqrt(visit(node.args[0]))
        raise ValueError(f"unsupported numeric expression: {expression}")
    return visit(ast.parse(expression, mode="eval").body)


def system(archive: ZipFile, sid: str) -> tuple[dict[str, dict], list[dict[str, str]]]:
    location = f"simulink/systems/system_{sid}.xml"
    root = ET.fromstring(archive.read(location))
    blocks = {}
    for block in root.findall("Block"):
        block_sid = block.attrib["SID"]
        blocks[block_sid] = {
            "sid": block_sid, "name": block.attrib["Name"],
            "type": block.attrib["BlockType"],
            "properties": properties(block),
            "instance": properties(block.find("InstanceData")),
            "source": f"{location}#SID={block_sid}",
        }
    edges = []
    for line in root.findall("Line"):
        def collect(element: ET.Element, inherited_src: str | None = None) -> None:
            p = properties(element)
            src = p.get("Src", inherited_src)
            if "Dst" in p and src is not None:
                edges.append({"src": src, "dst": p["Dst"]})
            for branch in element.findall("Branch"):
                collect(branch, src)
        collect(line)
    return blocks, edges


def block_by_name(blocks: dict[str, dict], name: str) -> dict:
    found = [b for b in blocks.values() if b["name"] == name]
    if len(found) != 1:
        raise ValueError(f"expected one block {name}; found {len(found)}")
    return found[0]


def incoming(edges: list[dict[str, str]], sid: str, port: str) -> list[str]:
    return [e["src"] for e in edges if e["dst"] == f"{sid}#{port}"]


def parameter(block: dict, key: str, unit: str, instance: bool = False) -> dict:
    expression = (block["instance"] if instance else block["properties"])[key]
    result = {"expression": expression, "unit": unit, "source": block["source"]}
    try:
        result["value"] = safe_number(expression)
    except ValueError:
        result["value"] = None
    return result


def script_control_parameters(script_text: str) -> dict[str, dict]:
    """Resolve the scalar M/D assignments in source order and retain provenance."""
    result: dict[str, dict] = {}
    for line_number, line in enumerate(script_text.splitlines(), 1):
        match = re.match(r"^\s*([MD](?:\d+)?)\s*=\s*([^;%]+)\s*;?\s*(?:%.*)?$", line)
        if not match:
            continue
        symbol, expression = match.group(1), match.group(2).strip()
        if re.fullmatch(r"[A-Za-z]\w*", expression) and expression != "pi":
            if expression not in result:
                raise ValueError(f"{symbol} references unresolved {expression} on line {line_number}")
            value = result[expression]["value"]
            referenced_assignment = result[expression]["source"]
        else:
            value = safe_number(expression)
            referenced_assignment = None
        result[symbol] = {
            "expression": expression, "value": value,
            "source": f"{SCRIPT.relative_to(ROOT)}:{line_number}",
            "referenced_assignment": referenced_assignment,
        }
    return result


def mask_control_parameters(archive: ZipFile, outer_sid: str, inner_sid: str,
                            script_parameters: dict[str, dict]) -> dict[str, dict]:
    location = f"simulink/systems/system_{outer_sid}.xml"
    root = ET.fromstring(archive.read(location))
    block = next((b for b in root.findall("Block") if b.attrib["SID"] == inner_sid), None)
    if block is None or block.find("Mask") is None:
        raise ValueError(f"missing VSG mask at {location}#SID={inner_sid}")
    parameters = {}
    for entry in block.findall("Mask/MaskParameter"):
        name = entry.attrib["Name"]
        expression = (entry.findtext("Value") or "").strip()
        if not expression:
            raise ValueError(f"empty mask {name} at {location}#SID={inner_sid}")
        if expression in script_parameters:
            assignment = script_parameters[expression]
            value = assignment["value"]
            assignment_source = assignment["source"]
        else:
            value = safe_number(expression)
            assignment_source = None
        parameters[name] = {
            "expression": expression, "value": value,
            "source": f"{location}#SID={inner_sid}/Mask/MaskParameter[@Name='{name}']/Value",
            "script_assignment_source": assignment_source,
        }
    if set(parameters) != {"M", "D"}:
        raise ValueError(f"unexpected VSG mask parameters at {location}#SID={inner_sid}: {sorted(parameters)}")
    return parameters


def extract() -> dict:
    script_text = SCRIPT.read_text(encoding="utf-8-sig")
    script_parameters = script_control_parameters(script_text)
    common = {symbol: {**script_parameters[symbol], "unit": "source model dimensionless gain"}
              for symbol in ("M", "D")}
    with ZipFile(SLX) as archive:
        config_xml = ET.fromstring(archive.read("simulink/configSet0.xml"))
        unconnected_diagnostic = next(
            (p.text for p in config_xml.iter("P") if p.attrib.get("Name") == "UnconnectedInputMsg"), None)
        load_initial_state = next(
            (p.text for p in config_xml.iter("P") if p.attrib.get("Name") == "LoadInitialState"), None)
        root_blocks, _ = system(archive, "root")
        root_xml = ET.fromstring(archive.read("simulink/systems/system_root.xml"))
        machines = []
        for top in root_blocks.values():
            if top["type"] != "SubSystem" or not re.match(r"VSG\d+,", top["name"]):
                continue
            index = int(re.match(r"VSG(\d+),", top["name"]).group(1))
            outer, edges = system(archive, top["sid"])
            inner_block = block_by_name(outer, "VSG")
            mask_parameters = mask_control_parameters(archive, top["sid"], inner_block["sid"], script_parameters)
            inner, inner_edges = system(archive, inner_block["sid"])
            add1 = block_by_name(outer, "Add1")
            setpoint = block_by_name(outer, "Constant1")
            power = block_by_name(outer, "Power\n(3ph, Instantaneous)1")
            gain = block_by_name(outer, "Gain1")
            magnitude = block_by_name(outer, "Constant4")
            phase_shift = block_by_name(outer, "Constant5")
            measurement = block_by_name(outer, "Three-Phase\nV-I Measurement1")
            angle_integrator = block_by_name(inner, " theta")
            speed_integrator = block_by_name(inner, " w")
            damping = block_by_name(inner, "D")
            inertia = block_by_name(inner, "M")
            omega_base = block_by_name(inner, "Constant1")
            sums = {name: block_by_name(inner, name) for name in ("Add", "Add2")}
            outside = []
            for line in root_xml.findall("Line"):
                # SPS electrical lines can have several Src and Dst terminals.
                # Their ConnectType tree must not be reduced to signal edges.
                terminals = [p.text for p in line.iter("P")
                             if p.attrib.get("Name") in ("Src", "Dst") and p.text]
                own = [t for t in terminals if t.startswith(f"{top['sid']}#")]
                if not own:
                    continue
                peers = []
                for terminal in terminals:
                    peer_sid = terminal.split("#")[0]
                    if peer_sid != top["sid"]:
                        peers.append({"terminal": terminal, "name": root_blocks[peer_sid]["name"], "sid": peer_sid})
                outside.append({"terminal": own[0], "peers_on_same_line": peers})
            data = {
                "index": index, "name": top["name"], "sid": top["sid"], "source": top["source"],
                "external_connections": outside,
                "mask_parameters": mask_parameters,
                "effective_M": mask_parameters["M"]["value"],
                "effective_D": mask_parameters["D"]["value"],
                "parameters": {
                    "Pset_W": parameter(setpoint, "Value", "W"),
                    "power_gain": parameter(gain, "Gain", "1/W"),
                    "voltage_peak_V": parameter(magnitude, "Value", "V"),
                    "phase_shift_rad": parameter(phase_shift, "Value", "rad"),
                    "omega_base_rad_s": parameter(omega_base, "Value", "rad/s"),
                    "inertia_gain": parameter(inertia, "Gain", "1/M"),
                    "damping_gain": parameter(damping, "Gain", "D"),
                },
                "blocks": {
                    "power": {"sid": power["sid"], "source": power["source"]},
                    "measurement": {"sid": measurement["sid"], "source": measurement["source"],
                                    "voltage_measurement": measurement["instance"].get("VoltageMeasurement"),
                                    "current_measurement": measurement["instance"].get("CurrentMeasurement")},
                    "power_sum": {"sid": add1["sid"], "inputs": add1["properties"]["Inputs"],
                                  "incoming": {str(port): incoming(edges, add1["sid"], f"in:{port}") for port in (1, 2, 3)}},
                    "inner_sums": {name: {"sid": b["sid"], "inputs": b["properties"].get("Inputs", "default ++")}
                                   for name, b in sums.items()},
                    "speed_integrator": {"sid": speed_integrator["sid"], "source": speed_integrator["source"],
                                         "numerator": speed_integrator["properties"].get("Numerator"),
                                         "denominator": speed_integrator["properties"].get("Denominator"),
                                         "initial_states": speed_integrator["properties"].get("InitialStates")},
                    "angle_integrator": {"sid": angle_integrator["sid"], "source": angle_integrator["source"],
                                         "numerator": angle_integrator["properties"].get("Numerator"),
                                         "denominator": angle_integrator["properties"].get("Denominator"),
                                         "initial_states": angle_integrator["properties"].get("InitialStates")},
                },
                "control_edges": [e for e in edges if "#out:" in e["src"] and "#in:" in e["dst"]],
                "inner_edges": inner_edges,
                "source_phases": {phase: {"sid": block_by_name(outer, phase)["sid"],
                                         "instance": {k: block_by_name(outer, phase)["instance"].get(k)
                                                      for k in ("Initialize", "Amplitude", "Phase", "Frequency")}}
                                  for phase in ("A1", "B1", "C1")},
                "output_branches": {phase: {k: block_by_name(outer, phase)["instance"].get(k)
                                            for k in ("BranchType", "Resistance", "Inductance", "SetiL0", "InitialCurrent")}
                                    for phase in ("Series RLC Branch15", "Series RLC Branch1", "Series RLC Branch2")},
            }
            assert data["blocks"]["power_sum"]["incoming"]["1"] == []
            assert data["blocks"]["power_sum"]["incoming"]["2"] == [f"{power['sid']}#out:1"]
            assert data["blocks"]["power_sum"]["incoming"]["3"] == [f"{setpoint['sid']}#out:1"]
            assert data["parameters"]["inertia_gain"]["expression"] == "1/M"
            assert data["parameters"]["damping_gain"]["expression"] == "D"
            machines.append(data)
    machines.sort(key=lambda item: item["index"])
    assert [m["index"] for m in machines] == list(range(1, 11))
    return {
        "schema": "controls-v2", "slx_sha256": hashlib.sha256(SLX.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        "common_script_parameters": common,
        "script_control_parameters": script_parameters,
        "source_config": {"UnconnectedInputMsg": unconnected_diagnostic,
                          "LoadInitialState": load_initial_state,
                          "source": "simulink/configSet0.xml"},
        "documented_defaults": {
            "TransferFcn_Numerator": "[1]",
            "TransferFcn_initial_conditions": 0,
            "evidence": "https://www.mathworks.com/help/releases/R2022a/simulink/slref/transferfcn.html",
        },
        "machines": machines,
        "equations_from_connections": [
            "power_error_pu=(Pset_W-Pmeas_W)/1e9, conditional on unconnected Add1 input contributing zero",
            "M*der(delta_omega)=power_error_pu-D*delta_omega",
            "omega=delta_omega+120*pi",
            "der(theta)=omega",
            "v_a=A*sin(theta); v_b=A*sin(theta-2*pi/3); v_c=A*sin(theta+2*pi/3)",
        ],
        "unresolved": [
            "Simulink execution semantics of unconnected Add1 input 1 (-) require compiled-model verification.",
            "TransferFcn numerator and initial states are absent in SLX; R2022a documented defaults used, compiled source values not exported.",
            "SPS instantaneous power sign and V-I measurement current direction require source test or library inspection.",
            "Voltage amplitude expression uses 1.732 and 1.414 literals; source labels do not establish exact RMS interpretation.",
            "Controlled Voltage Source Initialize=on with AC values may affect source_startup; verify in MATLAB.",
        ],
    }


def main() -> None:
    data = extract()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT}; {len(data['machines'])} controllers")


if __name__ == "__main__":
    main()
