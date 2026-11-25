"""Independent OpenModelica reference for 118-grid electrical event sequences.

Model sources/builds are generated under the requested output directory. The
existing model, binary and training files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from openmodelica_vsg.ieee118.native import generate
from openmodelica_vsg.ieee118.network import Circuit, BASE, ZREF, VREF, ROOT as GRID_ROOT
from .controllers import FixedController
from .termination import terminate_trace, censor_contacts
from .metrics import Trace, score
from .provenance import save_provenance
from .specs import ScenarioSpec
from .native_sampling import read_native_csv


def gate(event) -> str:
    condition = f"time >= {event.on_s:.17g}"
    if event.off_s is not None:
        condition += f" and time < {event.off_s:.17g}"
    return f"(if {condition} then 1 else 0)"


def generate_reference(spec: ScenarioSpec, controller: FixedController) -> tuple[str, Circuit]:
    if spec.map_id != "GRID118-A54" or spec.initialization != "map_default":
        raise ValueError("Native generator currently supports the steady 118 map")
    faults = [e for e in spec.events if e.kind == "three_phase_ground_fault"]
    if len(faults) > 1 or any(e.kind not in {"load_z", "source_power", "three_phase_ground_fault", "line_trip", "source_trip"} for e in spec.events):
        raise ValueError("Unsupported native event sequence")
    fault = faults[0] if faults else None
    if fault and (fault.clear_mode != "remove_fault_keep_lines" or fault.phase_resistance_ohm != .001 or fault.ground_resistance_ohm != .01):
        raise ValueError("Unsupported native fault impedance/clear mode")
    circuit = Circuit((fault.target if fault else 69,))
    source = generate(circuit).replace("within VSG118;", "within VSGGridBench;")
    params = controller.parameters(np.stack([circuit.baseline_M, circuit.baseline_D], axis=-1), 1)[0]
    for label, column in (("M", 0), ("D", 1)):
        vector = "{"+",".join(format(v, ".17g") for v in params[:, column])+"}"
        source = re.sub(rf"  parameter Real {label}\[\d+\]=[^;]+;", f"  parameter Real {label}[{circuit.ng}]={vector};", source)
    lines = source.splitlines()
    for event in spec.events:
        if event.kind == "load_z":
            g = event.amplitude*1e6/BASE/abs(circuit.v0[event.target-1])**2
            if not 1 <= event.target <= 118 or circuit.case["bus"][event.target-1, 2]+event.amplitude < -1e-10:
                raise ValueError("Invalid native nominal load change")
            for phase in range(3):
                row = 3*(event.target-1)+phase+1
                matches = [i for i, line in enumerate(lines) if f"*der(x[{row}])=" in line]
                if len(matches) != 1:
                    raise ValueError("Native descriptor row could not be identified")
                i = matches[0]
                lines[i] = lines[i][:-1]+f"-({g:.17g})*{gate(event)}*x[{row}];"
        elif event.kind == "source_power":
            matches = np.flatnonzero(circuit.gen_buses == event.target-1)
            if len(matches) != 1:
                raise ValueError("Native source event must target a VSG bus")
            machine = int(matches[0])+1
            for i, line in enumerate(lines):
                if f"*der(deltaOmega[{machine}])=" in line:
                    lines[i] = line.replace(f"-power[{machine}]", f"+({event.amplitude*1e6:.17g})*{gate(event)}-power[{machine}]")
        elif event.kind == "line_trip":
            if not 1 <= event.target <= circuit.nl:
                raise ValueError("Native line event is outside the branch table")
            delta_r = event.open_resistance_ohm/ZREF-circuit.case["branch"][event.target-1, 2]
            if delta_r <= 0:
                raise ValueError("Open resistance must exceed original line resistance")
            for phase in range(3):
                row = 3*(118+event.target-1)+phase+1
                matches = [i for i, line in enumerate(lines) if f"*der(x[{row}])=" in line]
                if len(matches) != 1:
                    raise ValueError("Native line current row cannot be identified")
                i = matches[0]
                lines[i] = lines[i][:-1]+f"-({delta_r:.17g})*{gate(event)}*x[{row}];"
        elif event.kind == "source_trip":
            matches = np.flatnonzero(circuit.gen_buses == event.target-1)
            if len(matches) != 1 or event.off_s is not None or event.open_resistance_ohm <= .01:
                raise ValueError("Native source exit requires an existing source, permanent opening and positive contact resistance")
            delta_r = (event.open_resistance_ohm-.01)/ZREF
            for phase in range(3):
                row = 3*int(circuit.gen_index[matches[0]])+phase+1
                rows = [i for i, line in enumerate(lines) if f"*der(x[{row}])=" in line]
                if len(rows) != 1:
                    raise ValueError("Native source current row cannot be identified")
                i = rows[0]
                lines[i] = lines[i][:-1]+f"-({delta_r:.17g})*{gate(event)}*x[{row}];"
    # Compose source commands before the exit gate. Exit overrides any command
    # on the same source regardless of the order in the scenario list.
    for machine, bus in enumerate(circuit.gen_buses, 1):
        trips = [e for e in spec.events if e.kind == "source_trip" and e.target == bus+1]
        commands = [e for e in spec.events if e.kind == "source_power" and e.target == bus+1]
        if not trips:
            continue
        commanded = f"{circuit.pset_w[machine-1]:.17g}"+"".join(f"+({e.amplitude*1e6:.17g})*{gate(e)}" for e in commands)
        exited = " or ".join(f"time >= {e.on_s:.17g}" for e in trips)
        for i, line in enumerate(lines):
            if f"*der(deltaOmega[{machine}])=" in line:
                # Retired actuators revert to the same baseline used by the
                # fast backend, even when the fixed candidate used a multiplier.
                m = f"(if {exited} then {circuit.baseline_M[machine-1]:.17g} else M[{machine}])"
                d = f"(if {exited} then {circuit.baseline_D[machine-1]:.17g} else D[{machine}])"
                lines[i] = f"  {m}*der(deltaOmega[{machine}])=((if {exited} then 0 else {commanded})-power[{machine}])/1e9-{d}*deltaOmega[{machine}];"
    # Capture the first relative displacement crossing inside IDA's electrical
    # integration. Retired oscillators retain physical states but are excluded
    # from the operating grid's angle range.
    equation = lines.index("equation")
    lines[equation:equation] = [
        '  discrete Real firstSlip(start=-1,fixed=true);',
        f'  output Boolean operating[{circuit.ng}];',
        f'  Real operatingMaxDisplacement[{circuit.ng}];',
        f'  Real operatingMinDisplacement[{circuit.ng}];']
    equation=lines.index('equation')
    lines[equation:equation]=[f'  output Real voltage[118];',
        f'  output Real sourceCurrentRms[{circuit.ng}];',f'  output Real sourceCurrentPeak[{circuit.ng}];',
        '  output Real faultActive;']
    monitor = []
    for bus in range(118):
        differences='+'.join(f'(x[{3*bus+p+1}]-x[{3*bus+(p+1)%3+1}])^2' for p in range(3))
        monitor.append(f'  voltage[{bus+1}]={VREF:.17g}*sqrt((2.0/9.0)*({differences}));')
    scale=np.sqrt(2/3)*BASE/VREF
    for j,index in enumerate(circuit.gen_index):
        phases=[f'x[{3*index+p+1}]' for p in range(3)]
        monitor.append(f'  sourceCurrentRms[{j+1}]={scale:.17g}*sqrt(('+ '+'.join(f'{v}^2' for v in phases)+')/3);')
        monitor.append(f'  sourceCurrentPeak[{j+1}]={scale:.17g}*max({{'+','.join(f'abs({v})' for v in phases)+'});')
    monitor.append('  faultActive=if fault1.closed[1] or fault1.closed[2] or fault1.closed[3] then 1 else 0;')
    for machine, bus in enumerate(circuit.gen_buses, 1):
        trips = [e for e in spec.events if e.kind == "source_trip" and e.target == bus+1]
        exited = " or ".join(f"time >= {e.on_s:.17g}" for e in trips) or "false"
        displacement = f'theta[{machine}]-({np.angle(circuit.emf[machine-1]):.17g})'
        monitor.extend([f'  operating[{machine}]=not ({exited});',
            f'  operatingMaxDisplacement[{machine}]=if operating[{machine}] then {displacement} else -Modelica.Constants.inf;',
            f'  operatingMinDisplacement[{machine}]=if operating[{machine}] then {displacement} else Modelica.Constants.inf;'])
    monitor.extend([
        '  assert(sum(if operating[i] then 1 else 0 for i in 1:size(operating,1))>0,"No operating source remains");',
        '  when max(operatingMaxDisplacement)-min(operatingMinDisplacement)>=2*Modelica.Constants.pi then firstSlip=if pre(firstSlip)<0 then time else pre(firstSlip); end when;'])
    end = lines.index("end Network;")
    lines[end:end] = monitor
    source = "\n".join(lines)+"\n"
    source = source.replace("parameter Boolean enableFault=true;", f"parameter Boolean enableFault={'true' if fault else 'false'};")
    if fault:
        source = source.replace("parameter Real faultOn=10;", f"parameter Real faultOn={fault.on_s:.17g};")
        source = source.replace("parameter Real faultDuration=0.5;", f"parameter Real faultDuration={fault.off_s-fault.on_s:.17g};")
    return source, circuit


def run_native(spec: ScenarioSpec, output: Path, controller: FixedController = FixedController()) -> dict:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_provenance(output, spec.digest)
    source, circuit = generate_reference(spec, controller)
    work = output/"build"
    work.mkdir()
    (work/"Network.mo").write_text(source)
    components = (GRID_ROOT/"modelica/Components.mo").read_text().replace("within VSG118;", "within VSGGridBench;")
    (work/"Components.mo").write_text(components)
    script = f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSGGridBench end VSGGridBench;");
loadFile("Components.mo");
loadFile("Network.mo");
getErrorString();
buildModel(VSGGridBench.Network, stopTime={spec.task.end_s:.17g}, numberOfIntervals={round(spec.task.end_s/spec.decision_s)}, tolerance=1e-8, outputFormat="csv", variableFilter="time|frequency.*|theta.*|power.*|voltage.*|sourceCurrent.*|faultActive|firstSlip|operating.*|fault.*actualOpenTime.*");
getErrorString();
'''
    (work/"build.mos").write_text(script)
    print(f"Compiling OpenModelica reference in {work}", flush=True)
    build = subprocess.run(["omc", "build.mos"], cwd=work, capture_output=True, text=True)
    (work/"build.log").write_text(build.stdout+build.stderr)
    binary = work/"VSGGridBench.Network"
    if build.returncode or not binary.exists() or 'Error:' in build.stdout+build.stderr:
        raise RuntimeError(f"Native build failed: {work/'build.log'}")
    path = output/"native.csv"
    print("Running independent native electrical reference", flush=True)
    simulation = subprocess.run([str(binary), f"-stopTime={spec.task.end_s:.17g}",
        f"-stepSize={spec.decision_s:.17g}", "-maxStepSize=0.0001", "-s=ida", "-idaLS=klu", "-r="+str(path)],
        cwd=work, capture_output=True, text=True)
    (output/"native.log").write_text(simulation.stdout+simulation.stderr)
    if simulation.returncode or not path.exists():
        raise RuntimeError(f"Native simulation failed: {output/'native.log'}")
    data, alignment = read_native_csv(path, spec)
    return score_reference(spec,output,data,source,circuit,controller,alignment)


def score_reference(spec,output,data,source,circuit,controller,alignment):
    if abs(data["time"].iloc[-1]-spec.task.end_s) > 1e-7:
        raise RuntimeError("Native simulation did not reach the requested horizon")
    t = np.linspace(0, spec.task.end_s, round(spec.task.end_s/spec.decision_s)+1)
    arrays = {name: np.stack([np.interp(t, data["time"], data[f"{name}[{i+1}]"])
                             for i in range(circuit.ng)], axis=-1) for name in ("frequency", "theta", "power")}
    positions = np.clip(np.searchsorted(data["time"].to_numpy(), t+1e-10, side="right")-1, 0, len(data)-1)
    for key,label,count in [('voltage','voltage',118),('source_current_rms_a','sourceCurrentRms',circuit.ng),
        ('source_current_peak_a','sourceCurrentPeak',circuit.ng)]:
        arrays[key]=np.stack([np.interp(t,data['time'],data[f'{label}[{j+1}]']) for j in range(count)],axis=-1)
    arrays['fault_active']=data['faultActive'].to_numpy()[positions]>.5
    active = np.stack([data[f"operating[{i+1}]"].to_numpy()[positions] > .5
                       for i in range(circuit.ng)], axis=-1)
    declared_active = np.ones_like(active)
    for event in spec.events:
        if event.kind == "source_trip":
            declared_active[:, circuit.gen_buses == event.target-1] &= (t < event.on_s-1e-9)[:, None]
    if not np.array_equal(active, declared_active):
        raise ValueError("Native operating-source outputs differ from the electrical event schedule")
    np.savez_compressed(output/"full_horizon_signals.npz", time=t, active_agents=active, **arrays)
    tr = Trace(t, arrays["frequency"], arrays["theta"], arrays["power"], active_agents=active,
        voltage_v=arrays['voltage'],current_rms_a=arrays['source_current_rms_a'],fault_active=arrays['fault_active'])
    fault = next((e for e in spec.events if e.kind == "three_phase_ground_fault"), None)
    opened = [float(data[f"fault1.actualOpenTime[{p}]"] .iloc[-1]) for p in range(1, 4)] if fault else []
    if "firstSlip" not in data:
        raise ValueError("Native118 output lacks the required substep first-slip monitor")
    slip = float(data["firstSlip"].iloc[-1])
    tr, termination = terminate_trace(tr, spec.task, slip if slip >= 0 else None)
    if slip < 0 and termination["first_slip_s"] is not None:
        raise ValueError("Native118 substep monitor missed a sampled angle crossing")
    termination["slip_detection"] = "native_substep"
    count = len(tr.time)
    np.savez_compressed(output/"signals.npz", time=tr.time, active_agents=active[:count], **{k:v[:count] for k,v in arrays.items()})
    opened = censor_contacts(opened, float(tr.time[-1]))
    cleared = not fault or min(opened) >= 0
    start = max(opened) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events), default=0.)
    before_event_failure = start >= tr.time[-1]
    if before_event_failure: start = float(tr.time[0])
    result = score(tr, spec.task, start_s=start, cleared=cleared, first_slip_s=termination['first_slip_s'])
    result.update(termination_report=termination, failed_before_metric_event=bool(before_event_failure))
    result.update(scenario_id=spec.scenario_id, scenario_hash=spec.digest, native_open_s=opened,
                  model_sha256=hashlib.sha256(source.encode()).hexdigest(),
                  backend="OpenModelica_IDA_KLU_100us_maxstep", controller=vars(controller),
                  event_time_alignment=alignment, sampling="right_limit_event_groups_with_1e-8s_root_time_tolerance")
    (output/"scenario.json").write_text(json.dumps(spec.to_dict(), indent=2))
    (output/"result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_native(ScenarioSpec.read(args.scenario), args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
