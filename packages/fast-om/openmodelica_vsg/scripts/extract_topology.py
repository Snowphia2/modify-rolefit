#!/usr/bin/env python3
"""从原始 SLX XML 提取可追溯的端口级电气拓扑与完整块清单。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "IEEEcase39_全VSG" / "NE39bus.slx"
OUTPUT = ROOT / "openmodelica_vsg" / "data" / "extracted" / "topology.json"
PORT = re.compile(r"^(\d+)#(\w+):(\d+)$")
BUS = re.compile(r"^(?:[1-9]|[1-3]\d)$")
VSG = re.compile(r"^VSG(\d+),")


def props(element: ET.Element) -> dict[str, str]:
    return {p.attrib["Name"]: p.text or "" for p in element.findall("P")}


def parse_system(xml: bytes, archive_path: str) -> dict:
    root = ET.fromstring(xml)
    blocks = []
    for block in root.findall("Block"):
        sub = block.find("System")
        counts = block.find("PortCounts")
        blocks.append({
            "sid": block.attrib["SID"], "name": block.attrib["Name"],
            "type": block.attrib["BlockType"], "properties": props(block),
            "instance_data": props(block.find("InstanceData")) if block.find("InstanceData") is not None else {},
            "port_counts": counts.attrib if counts is not None else {},
            "child_system": sub.attrib.get("Ref") if sub is not None else None,
            "source_xml": archive_path,
        })
    lines = []
    for index, line in enumerate(root.findall("Line"), 1):
        # 分支上的 Src/Dst 都是同一根导线的接点。保留原始树以供审计。
        endpoints = [p.text for p in line.iter("P") if p.attrib.get("Name") in {"Src", "Dst"} and p.text]
        lines.append({"index": index, "type": line.attrib.get("LineType", "Signal"),
                      "endpoints": endpoints, "xml": ET.tostring(line, encoding="unicode")})
    return {"xml": archive_path, "properties": props(root), "blocks": blocks, "lines": lines}


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def root(self, x: str) -> str:
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.root(self.parent[x])
        return self.parent[x]

    def join(self, a: str, b: str) -> None:
        self.parent[self.root(b)] = self.root(a)


def electrical_topology(system: dict) -> dict:
    blocks = {b["sid"]: b for b in system["blocks"]}
    wires = UnionFind()
    evidence: dict[str, list[int]] = defaultdict(list)
    for line in system["lines"]:
        eps = [e for e in line["endpoints"] if PORT.fullmatch(e) and "conn:" in e]
        if not eps:
            continue
        for endpoint in eps:
            evidence[endpoint].append(line["index"])
            wires.join(eps[0], endpoint)

    # SPS V-I 测量块是串联的理想测量端口。对应三相左右端短接；
    # 保留桥接事实，以区分真实导线与测量模块的推断。
    bridges = []
    for b in system["blocks"]:
        if b["properties"].get("SourceType") != "Three-Phase VI Measurement":
            continue
        for phase in (1, 2, 3):
            left, right = f'{b["sid"]}#lconn:{phase}', f'{b["sid"]}#rconn:{phase}'
            if left in wires.parent and right in wires.parent:
                wires.join(left, right)
                bridges.append({"sid": b["sid"], "phase": phase, "ports": [left, right]})

    groups: dict[str, list[str]] = defaultdict(list)
    for port in wires.parent:
        groups[wires.root(port)].append(port)
    # 按每个测量块自己的相端子定位，避免凭邻近几何位置或图形标签认定母线。
    bus_nodes = {}
    for b in system["blocks"]:
        if b["properties"].get("SourceType") == "Three-Phase VI Measurement" and BUS.fullmatch(b["name"]):
            per_phase = {}
            for phase in (1, 2, 3):
                endpoint = f'{b["sid"]}#lconn:{phase}'
                if endpoint in wires.parent:
                    per_phase[str(phase)] = sorted(groups[wires.root(endpoint)])
            bus_nodes[b["name"]] = {"sid": b["sid"], "phase_ports": per_phase}

    port_to_bus = defaultdict(list)
    for bus, info in bus_nodes.items():
        for phase, ports in info["phase_ports"].items():
            for port in ports:
                port_to_bus[port].append({"bus": int(bus), "phase": int(phase)})

    ordered_groups = sorted((sorted(ports) for ports in groups.values()), key=lambda ports: ports[0])
    port_to_net = {port: f"net_{i:03d}" for i, ports in enumerate(ordered_groups, 1) for port in ports}

    devices = []
    target_types = {"Three-Phase PI Section Line", "Three-Phase Transformer (Two Windings)",
                    "Three-Phase Parallel RLC Load", "Three-Phase Fault"}
    for b in system["blocks"]:
        kind = b["properties"].get("SourceType", "")
        if kind not in target_types and not VSG.match(b["name"]):
            continue
        terminals = []
        for port in sorted([p for p in wires.parent if p.startswith(b["sid"] + "#")],
                           key=lambda p: (PORT.fullmatch(p).group(2), int(PORT.fullmatch(p).group(3)))):
            terminals.append({"port": port, "net": port_to_net[port], "buses": port_to_bus.get(port, []),
                              "wire_lines": sorted(set(evidence.get(port, [])))})
        devices.append({"sid": b["sid"], "name": b["name"], "kind": kind or "VSG subsystem",
                        "terminals": terminals, "instance_data": b["instance_data"]})

    issues = []
    if len(bus_nodes) != 39:
        issues.append(f"识别到 {len(bus_nodes)} 个数字命名测量母线，预期 39 个")
    for b in system["blocks"]:
        if b["properties"].get("SourceType") == "Three-Phase VI Measurement" and BUS.fullmatch(b["name"]):
            if len(bus_nodes[b["name"]]["phase_ports"]) != 3:
                issues.append(f'测量母线 {b["name"]} 未见三相完整端口')
    for device in devices:
        if device["kind"] in target_types | {"VSG subsystem"}:
            for terminal in device["terminals"]:
                labels = {x["bus"] for x in terminal["buses"]}
                if len(labels) > 1:
                    issues.append(f'{device["sid"]} {terminal["port"]} 同时对应多个母线: {sorted(labels)}')
    vsg_connections = []
    transformers = [d for d in devices if d["kind"] == "Three-Phase Transformer (Two Windings)"]
    for device in devices:
        match = VSG.match(device["name"])
        if not match:
            continue
        direct = sorted({x["bus"] for t in device["terminals"] for x in t["buses"]})
        source_nets = {t["net"] for t in device["terminals"]}
        via = []
        for transformer in transformers:
            shared = [t for t in transformer["terminals"] if t["net"] in source_nets]
            if not shared:
                continue
            opposite = [t for t in transformer["terminals"] if t["port"].split("#")[1].split(":")[0]
                        != shared[0]["port"].split("#")[1].split(":")[0]]
            via.append({"transformer_sid": transformer["sid"],
                        "source_side": shared[0]["port"].split("#")[1].split(":")[0],
                        "opposite_buses": sorted({x["bus"] for t in opposite for x in t["buses"]})})
        vsg_connections.append({"vsg": int(match.group(1)), "sid": device["sid"],
                                "direct_measurement_buses": direct, "adjacent_transformers": via,
                                "source_nets": sorted(source_nets)})
        if not direct and not via:
            issues.append(f'VSG {match.group(1)} 未找到直接测量母线或相邻变压器')
    return {"bus_measurements": dict(sorted(bus_nodes.items(), key=lambda kv: int(kv[0]))),
            "measurement_bridges": bridges, "devices": devices, "issues": issues,
            "port_bus_index": dict(port_to_bus), "port_net_index": port_to_net,
            "nets": [{"id": f"net_{i:03d}", "ports": ports} for i, ports in enumerate(ordered_groups, 1)],
            "vsg_connections": sorted(vsg_connections, key=lambda x: x["vsg"])}


def extract(source: Path) -> dict:
    with zipfile.ZipFile(source) as archive:
        names = sorted(n for n in archive.namelist() if re.fullmatch(r"simulink/systems/system_(?:root|\d+)\.xml", n))
        systems = {Path(n).stem: parse_system(archive.read(n), n) for n in names}
        ancillary_names = {"simulink/blockdiagram.xml", "simulink/configSetInfo.xml",
                           "simulink/configSet0.xml", "simulink/bddefaults.xml",
                           "simulink/modelDictionary.xml"}
        ancillary = {n: archive.read(n).decode("utf-8", errors="replace") for n in archive.namelist()
                     if n in ancillary_names}
    topology = electrical_topology(systems["system_root"])
    return {"schema_version": 1, "source": str(source.relative_to(ROOT)),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "systems": systems, "ancillary_xml": ancillary, "electrical": topology,
            "summary": {"systems": len(systems), "blocks": sum(len(s["blocks"]) for s in systems.values()),
                        "lines": sum(len(s["lines"]) for s in systems.values()),
                        "root_source_types": dict(Counter(b["properties"].get("SourceType", b["type"])
                                                          for b in systems["system_root"]["blocks"]))}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = extract(args.source.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "summary": result["summary"],
                      "issues": result["electrical"]["issues"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
