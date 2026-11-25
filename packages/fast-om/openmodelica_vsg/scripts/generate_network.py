#!/usr/bin/env python3
"""Generate the three-phase EMT network from traced SLX electrical nets."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY = ROOT / "data/extracted/topology.json"
COMPONENTS = ROOT / "data/extracted/components.json"
CONTROLS = ROOT / "data/extracted/controls.json"
OUTPUT = ROOT / "modelica/VSG39/Network.mo"


def literal(value: float | int) -> str:
    return format(float(value), ".17g")


def generate() -> str:
    topology = json.loads(TOPOLOGY.read_text())
    components = json.loads(COMPONENTS.read_text())
    controls = json.loads(CONTROLS.read_text())
    cases = json.loads((ROOT / "data/cases/cases.json").read_text())
    breaker = cases["load_step_breaker"]
    assert (breaker["ron_ohm"], breaker["rs_ohm"], breaker["cs_f"], breaker["initial_state"]) == (0.001, 1e6, "inf", "open")
    digest = topology["sha256"]
    assert digest == components["sources"]["slx"]["sha256"] == controls["slx_sha256"]
    devices = {item["sid"]: item for item in topology["electrical"]["devices"]}
    nets = topology["electrical"]["nets"]
    assert len(nets) == 120 and len(devices) == 77
    assert Counter(d["kind"] for d in devices.values()) == {
        "Three-Phase PI Section Line": 34,
        "Three-Phase Transformer (Two Windings)": 13,
        "Three-Phase Parallel RLC Load": 19,
        "VSG subsystem": 10,
        "Three-Phase Fault": 1,
    }
    port_net = {t["port"]: t["net"] for d in devices.values() for t in d["terminals"]}
    net_ids = {n["id"]: i for i, n in enumerate(nets, 1)}
    assert len(net_ids) == 120 and set(port_net.values()) == set(net_ids)
    for net in nets:
        for port in net["ports"]:
            sid = port.split("#", 1)[0]
            if sid in devices:
                assert port_net[port] == net["id"], port

    lines = {x["sid"]: x for x in components["lines"]}
    loads = {x["sid"]: x for x in components["loads"]}
    transformers = {x["sid"]: x for x in components["transformers"]}
    faults = {x["sid"]: x for x in components["faults"]}
    machines = {x["sid"]: x for x in controls["machines"]}
    assert len(lines) == 34 and len(loads) == 19 and len(transformers) == 13
    assert len(machines) == 10 and len(faults) == 1
    assert len(components["source_branches"]) == 30
    assert all(x["resolved"]["Resistance"] == 0.01 and
               x["resolved"]["Inductance"] == 0.001 for x in components["source_branches"])
    assert set(devices) == set(lines) | set(loads) | set(transformers) | set(machines) | set(faults)

    out = [
        "within VSG39;",
        "model Network",
        '  "SLX-traced three-phase EMT network; source_startup candidate"',
        f'  // Original SLX SHA-256: {digest}',
        "  parameter Boolean enableFault = false;",
        "  parameter Real faultOn(unit=\"s\") = 10;",
        "  parameter Real faultOff(unit=\"s\") = 10.7;",
        "  parameter Real loadStepFraction(min=0) = 0;",
        "  parameter Real loadStepTime(unit=\"s\") = 1;",
        f"  parameter Real loadStepRon(unit=\"Ohm\") = {literal(breaker['ron_ohm'])};",
        f"  parameter Real loadStepRs(unit=\"Ohm\") = {literal(breaker['rs_ohm'])};",
        "  Modelica.Electrical.Analog.Interfaces.Pin node[120];",
        "  model SwitchableResistiveLoad3",
        "    parameter Real G(unit=\"S\");",
        "    parameter Real fraction(min=0);",
        "    parameter Real t(unit=\"s\");",
        "    parameter Real Ron(unit=\"Ohm\");",
        "    parameter Real Rs(unit=\"Ohm\");",
        "    Modelica.Electrical.Analog.Interfaces.Pin p[3];",
        "  equation",
        "    for k in 1:3 loop",
        "      p[k].i = if fraction > 0 then p[k].v/(1/(fraction*G) +",
        "        (if time >= t then Ron*Rs/(Ron+Rs) else Rs)) else 0;",
        "    end for;",
        "  end SwitchableResistiveLoad3;",
    ]
    for sid, item in sorted(lines.items(), key=lambda kv: int(kv[0])):
        p = item["resolved"]
        r, l, c = (p[k] for k in ("Resistances", "Inductances", "Capacitances"))
        fields = ["R1=" + literal(r[0]), "R0=" + literal(r[1]), "L1=" + literal(l[0]),
                  "L0=" + literal(l[1]), "C1=" + literal(c[0]), "C0=" + literal(c[1]),
                  "length=" + literal(p["Length"])]
        out.append(f"  Components.MutualPiLine3 line_{sid}({', '.join(fields)});")
    for sid, item in sorted(loads.items(), key=lambda kv: int(kv[0])):
        p = item["resolved"]
        fields = ["Vll=" + literal(p["NominalVoltage"]), "P=" + literal(p["ActivePower"]),
                  "QL=" + literal(p["InductivePower"]), "QC=" + literal(p["CapacitivePower"]),
                  "f=" + literal(p["NominalFrequency"])]
        out.append(f"  Components.ParallelRLCLoad3 load_{sid}({', '.join(fields)});")
    for sid, item in sorted(transformers.items(), key=lambda kv: int(kv[0])):
        raw, p = item["raw"], item["resolved"]
        w1, w2 = p["Winding1"], p["Winding2"]
        primary = raw["Winding1Connection"]
        secondary = raw["Winding2Connection"]
        assert primary in {"Delta (D1)", "Y"} and secondary in {"Yg", "Y"}
        fields = [f"primaryDelta={'true' if primary == 'Delta (D1)' else 'false'}",
                  f"primaryGrounded={'true' if primary == 'Yg' else 'false'}",
                  f"secondaryGrounded={'true' if secondary == 'Yg' else 'false'}",
                  "Snom=" + literal(p["NominalPower"][0]),
                  "f=" + literal(p["NominalPower"][1]),
                  "V1ll=" + literal(w1[0]), "V2ll=" + literal(w2[0]),
                  "R1pu=" + literal(w1[1]), "X1pu=" + literal(w1[2]),
                  "R2pu=" + literal(w2[1]), "X2pu=" + literal(w2[2]),
                  "Rmpu=" + literal(p["Rm"]), "Xmpu=" + literal(p["Lm"])]
        out.append(f"  Components.TwoWindingTransformer3 transformer_{sid}({', '.join(fields)});")
    for sid, item in sorted(machines.items(), key=lambda kv: kv[1]["index"]):
        p = item["parameters"]
        fields = ["Pset_W=" + literal(p["Pset_W"]["value"]),
                  "M=" + literal(item["effective_M"]),
                  "D=" + literal(item["effective_D"]),
                  "A=" + literal(p["voltage_peak_V"]["value"]),
                  "phaseShift=" + literal(p["phase_shift_rad"]["value"]),
                  "omegaBase=" + literal(p["omega_base_rad_s"]["value"])]
        out += [f"  Controls.Original control_{sid}({', '.join(fields)});",
                f"  Components.ControlledVoltageSource3 source_{sid};",
                f"  Components.RLSourceBranch3 branch_{sid}(R=0.01, L=0.001);",
                f"  Real measuredP_{sid}(unit=\"W\");"]
    sid, item = next(iter(faults.items()))
    p = item["resolved"]
    out.append(f"  Components.ThreePhaseGroundFault fault_{sid}(tOn=if enableFault then faultOn else 1e9, "
               f"tOff=if enableFault then faultOff else 1e9 + 1, Rf={literal(p['FaultResistance'])}, "
               f"Rg={literal(p['GroundResistance'])}, Ropen={literal(p['SnubberResistance'])});")
    target = loads["1914"]["resolved"]
    assert target["InductivePower"] == target["CapacitivePower"] == 0
    conductance = target["ActivePower"] / target["NominalVoltage"]**2
    out.append(f"  SwitchableResistiveLoad3 stepLoad(G={literal(conductance)}, fraction=loadStepFraction, "
               "t=loadStepTime, Ron=loadStepRon, Rs=loadStepRs);")
    out.append("equation")
    for sid in sorted(machines, key=lambda x: machines[x]["index"]):
        out += [f"  control_{sid}.Pmeas_W = measuredP_{sid};",
                f"  measuredP_{sid} = sum(branch_{sid}.n[k].v*branch_{sid}.i[k] for k in 1:3);",
                f"  for k in 1:3 loop",
                f"    source_{sid}.v[k] = control_{sid}.vabc[k];",
                f"    connect(source_{sid}.p[k], branch_{sid}.p[k]);",
                "  end for;"]
    for sid, item in sorted(devices.items(), key=lambda kv: int(kv[0])):
        kind = item["kind"]
        for terminal in item["terminals"]:
            side_phase = terminal["port"].split("#", 1)[1]
            side, phase_str = side_phase.split(":")
            phase = int(phase_str)
            net_i = net_ids[terminal["net"]]
            if kind == "Three-Phase PI Section Line":
                endpoint = f"line_{sid}.{'a' if side == 'lconn' else 'b'}[{phase}]"
            elif kind == "Three-Phase Transformer (Two Windings)":
                endpoint = f"transformer_{sid}.{'p1' if side == 'lconn' else 'p2'}[{phase}]"
            elif kind == "Three-Phase Parallel RLC Load":
                assert side == "lconn"
                endpoint = f"load_{sid}.p[{phase}]"
            elif kind == "VSG subsystem":
                assert side == "rconn"
                endpoint = f"branch_{sid}.n[{phase}]"
            else:
                assert kind == "Three-Phase Fault" and side == "lconn"
                endpoint = f"fault_{sid}.p[{phase}]"
            out.append(f"  connect(node[{net_i}], {endpoint}); // {terminal['port']} {terminal['net']}")
    for phase in range(1, 4):
        net = port_net[f"1914#lconn:{phase}"]
        out.append(f"  connect(node[{net_ids[net]}], stepLoad.p[{phase}]); // added constant-Z branch at load SID 1914")
    out.append("end Network;")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    source = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source)
    print(f"generated {args.output} ({len(source.splitlines())} lines)")
