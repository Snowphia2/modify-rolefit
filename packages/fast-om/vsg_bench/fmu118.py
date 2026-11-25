"""OpenModelica FMI2 co-simulation: genuine Python-policy/native-plant feedback."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
from fmpy import extract, read_model_description
from fmpy.fmi2 import FMU2Slave

from openmodelica_vsg.ieee118.network import ROOT as GRID_ROOT, VREF, BASE
from .controllers import FixedController
from .native118 import generate_reference
from .provenance import save_provenance
from .specs import ScenarioSpec


def validate_manifest_scenario(spec: ScenarioSpec, metadata: dict) -> None:
    """Verify the recorded hash before normalizing older optional defaults.

    Old exports did not serialize contact resistance on unrelated load events.
    Canonical parsing supplies the default without altering saved artifacts.
    """
    recorded = dict(metadata["scenario"])
    for field in ("scenario_id", "provenance", "assumptions", "integration_s", "decision_s"):
        recorded.pop(field)
    digest = hashlib.sha256(json.dumps(recorded, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if digest != metadata["physical_sha256"]:
        raise ValueError("FMU manifest scenario hash differs")
    if ScenarioSpec.from_dict(metadata["scenario"]).physical_digest != spec.physical_digest:
        raise ValueError("FMU physical scenario differs")


def generate_feedback_reference(spec: ScenarioSpec):
    if any(e.kind == "source_trip" for e in spec.events):
        raise ValueError("FMI source exit requires native operating-source slip outputs; use IDA reference until qualified")
    source, circuit = generate_reference(spec, FixedController())
    # Eliminate only ideal-pin algebraic aliases for FMI state selection. The
    # three contact conductances and shared ground are the same nodal equations.
    node_fault = '''  model NodeFault
    parameter Real tOn;
    parameter Real tOff;
    input Real v[3];
    output Real i[3];
    output Boolean closed[3];
    discrete Real actualOpenTime[3](each start=-1, each fixed=true);
    discrete Boolean opened[3](each start=false, each fixed=true);
    discrete Integer signAtCommand[3](each start=0, each fixed=true);
    discrete Real nextCheckTime[3](each start=tOff, each fixed=true);
    Real g[3];
    Real neutral;
    Real breakerCurrent[3];
  equation
    neutral=0.01*sum(g[p]*v[p] for p in 1:3)/(1+0.01*sum(g));
    for p in 1:3 loop
      closed[p]=time>=tOn and not opened[p];
      g[p]=1e-6+(if closed[p] then 1000 else 0);
      breakerCurrent[p]=if closed[p] then 1000*(v[p]-neutral) else 0;
      i[p]=g[p]*(v[p]-neutral);
      when time >= pre(nextCheckTime[p]) then
        signAtCommand[p]=if time>=tOff and pre(signAtCommand[p])==0 then
          (if pre(breakerCurrent[p])>=0 then 1 else -1) else pre(signAtCommand[p]);
        opened[p]=pre(opened[p]) or (time>=tOff and
          ((pre(signAtCommand[p])==0 and pre(breakerCurrent[p])==0) or
           (pre(signAtCommand[p])<>0 and pre(signAtCommand[p])*pre(breakerCurrent[p])<=0)));
        actualOpenTime[p]=if not pre(opened[p]) and opened[p] then time else pre(actualOpenTime[p]);
        nextCheckTime[p]=if opened[p] then Modelica.Constants.inf else time+0.0001;
      end when;
    end for;
  end NodeFault;
'''
    source = source.replace("  Components.ControlledVoltageSource3 faultTerminal[1];", node_fault)
    source = source.replace("Components.ThreePhaseGroundFault fault1(", "NodeFault fault1(")
    source = re.sub(r"  connect\(fault1\.p\[\d+\],faultTerminal\[1\]\.p\[\d+\]\);\n", "", source)
    source = re.sub(r"faultTerminal\[1\]\.v\[(\d+)\]", r"fault1.v[\1]", source)
    source = re.sub(r"fault1\.p\[(\d+)\]\.i", r"fault1.i[\1]", source)
    for key, baseline in (("M", circuit.baseline_M), ("D", circuit.baseline_D)):
        start = "{"+",".join(format(v, ".17g") for v in baseline)+"}"
        source = re.sub(rf"  parameter Real {key}\[\d+\]=[^;]+;",
                        f"  input Real {key}[54](start={start});", source)
    # Explicit swing acceleration keeps dynamic input coefficients out of the
    # descriptor derivative matrix used by FMU state selection.
    source = re.sub(r"  M\[(\d+)\]\*der\(deltaOmega\[\1\]\)=([^;]+);",
                    lambda match: f"  der(deltaOmega[{match[1]}])=({match[2]})/M[{match[1]}];", source)
    source = source.replace("  Real theta[", "  output Real theta[")
    declarations = '''  output Real sourceVoltage[54];
  output Real openTime[3];
  output Real faultMask;
'''
    source = source.replace("\nequation\n", "\n"+declarations+"equation\n")
    equations = []
    for machine, bus in enumerate(circuit.gen_buses):
        equations.append(f"  sourceVoltage[{machine+1}]=voltage[{bus+1}];")
    for p in range(1, 4):
        equations.append(f"  openTime[{p}]=fault1.actualOpenTime[{p}];")
    equations.append("  faultMask=sum(if fault1.closed[p] then 2^(p-1) else 0 for p in 1:3);")
    source = source.replace("end Network;", "\n".join(equations)+"\nend Network;")
    # OpenModelica's FMI output-alias state selection differentiates measurement
    # equations in this descriptor model. Export those public measurements as
    # readable FMI locals instead; the physical equations are unchanged.
    source = source.replace("  output Real ", "  Real ")
    source = source.replace("  discrete output Real ", "  discrete Real ")
    return source,circuit


def export(spec: ScenarioSpec, output: Path) -> Path:
    source,circuit=generate_feedback_reference(spec)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    save_provenance(output, spec.digest)
    (output/"Network.mo").write_text(source)
    (output/"Components.mo").write_text((GRID_ROOT/"modelica/Components.mo").read_text().replace("within VSG118;", "within VSGGridBench;"))
    script = '''loadModel(Modelica, {"4.1.0"});
loadString("package VSGGridBench end VSGGridBench;");
loadFile("Components.mo");
loadFile("Network.mo");
setCommandLineOptions("--fmiFlags=s:cvode --fmiFilter=none --preOptModules-=introduceOutputAliases");
buildModelFMU(VSGGridBench.Network, version="2.0", fmuType="cs");
getErrorString();
'''
    (output/"export.mos").write_text(script)
    print("Exporting native FMI2 reference", flush=True)
    result = subprocess.run(["omc", "export.mos"], cwd=output, capture_output=True, text=True)
    (output/"export.log").write_text(result.stdout+result.stderr)
    fmu = output/"VSGGridBench_Network.fmu"
    if not fmu.exists():
        matches = list(output.glob("*.fmu"))
        if len(matches) == 1:
            fmu = matches[0]
    if result.returncode or not fmu.exists() or 'Error:' in result.stdout+result.stderr:
        raise RuntimeError(f"FMU export failed: {output/'export.log'}")
    metadata = dict(scenario=spec.to_dict(), physical_sha256=spec.physical_digest,
                    fmu=fmu.name, fmu_sha256=hashlib.sha256(fmu.read_bytes()).hexdigest(),
                    baseline_M=circuit.baseline_M.tolist(), baseline_D=circuit.baseline_D.tolist(),
                    gen_buses=(circuit.gen_buses+1).tolist(), controller_step_s=spec.decision_s,
                    communication_step_s=.0001, internal_solver="OpenModelica_CVODE_BDF",
                    fault_representation="exact_nodal_conductance_algebraic_pin_elimination",
                    measurement_interface="FMI_readable_public_locals_to_avoid_output_alias_state_selection")
    (output/"fmu_manifest.json").write_text(json.dumps(metadata, indent=2))
    return fmu


class FMUBackend118:
    def __init__(self, spec: ScenarioSpec, directory: Path, communication_step_s: float = .0001):
        if any(e.kind == "source_trip" for e in spec.events):
            raise ValueError("FMI source exit is not yet qualified; use the native IDA reference")
        self.scenario = spec
        self.directory = directory.resolve()
        self.metadata = json.loads((self.directory/"fmu_manifest.json").read_text())
        if not np.isfinite(communication_step_s) or not 0 < communication_step_s <= spec.decision_s:
            raise ValueError("Invalid FMI communication interval")
        self.communication_step_s = communication_step_s
        validate_manifest_scenario(spec, self.metadata)
        self.fmu_path = self.directory/self.metadata["fmu"]
        if hashlib.sha256(self.fmu_path.read_bytes()).hexdigest() != self.metadata["fmu_sha256"]:
            raise ValueError("FMU hash differs")
        self.description = read_model_description(self.fmu_path)
        self.references = {v.name: v.valueReference for v in self.description.modelVariables}
        self.baseline = np.stack([self.metadata["baseline_M"], self.metadata["baseline_D"]], axis=-1)
        self.n_agents = 54
        self.n_sources = 54
        self.control_indices = np.arange(54)
        self.active_agents = np.ones(54, bool)
        self.n_envs = 1
        self.plant = self
        self.initialization = "power_flow_steady_all_vsg_Z0_equals_Z1_native_FMU"
        self.power_events = tuple(e for e in spec.events if e.kind in {"load_z", "source_power"})
        self.active_events: set[str] = set()
        self.slave = None
        self.resource_directory = None
        self.last_parameters = None
        self.reset()

    def _read(self, name: str, count: int) -> np.ndarray:
        return np.asarray(self.slave.getReal([self.references[f"{name}[{i}]"] for i in range(1, count+1)]))[None]

    def reset(self) -> dict:
        self.close()
        # Each FMU instance receives independent resources; no cross-instance state.
        self.resource_directory = tempfile.TemporaryDirectory(prefix="vsg-bench-fmu-")
        unpack = Path(self.resource_directory.name)
        extract(self.fmu_path, unzipdir=unpack)
        self.slave = FMU2Slave(guid=self.description.guid, unzipDirectory=str(unpack),
            modelIdentifier=self.description.coSimulation.modelIdentifier, instanceName="benchmark")
        self.slave.instantiate()
        self.slave.setupExperiment(startTime=0., stopTime=self.scenario.task.end_s, tolerance=1e-8)
        self.slave.enterInitializationMode()
        self.last_parameters = None
        self._set_parameters(self.baseline[None])
        self.slave.exitInitializationMode()
        self.time = np.array([0.])
        self.active_events.clear()
        return self.observe()

    def _set_parameters(self, parameters: np.ndarray) -> None:
        if parameters.shape != (1, 54, 2) or not np.isfinite(parameters).all() or np.any(parameters[..., 0] <= 0) or np.any(parameters[..., 1] < 0):
            raise ValueError("Invalid native physical parameters")
        if self.last_parameters is not None and np.array_equal(parameters, self.last_parameters):
            return
        refs = [self.references[f"{key}[{i}]"] for key in ("M", "D") for i in range(1, 55)]
        self.slave.setReal(refs, np.r_[parameters[0, :, 0], parameters[0, :, 1]].tolist())
        self.last_parameters = parameters.copy()
        self.applied_parameters = parameters.copy()

    def observe(self) -> dict:
        self.mask = np.array([int(round(self.slave.getReal([self.references["faultMask"]])[0]))])
        self.first_slip = np.array(self.slave.getReal([self.references["firstSlip"]]))
        self.actual_open = self._read("openTime", 3)
        self.active_events = {e.event_id for e in self.power_events if self.time[0] >= e.on_s-1e-9
                              and (e.off_s is None or self.time[0] < e.off_s-1e-9)}
        indices = [f"x[{3*(118+186+j)+p+1}]" for j in range(54) for p in range(3)]
        current = np.asarray(self.slave.getReal([self.references[name] for name in indices])).reshape(1, 54, 3)
        current *= np.sqrt(2/3)*BASE/VREF
        return dict(time=self.time.copy(), frequency=self._read("frequency", 54), theta=self._read("theta", 54),
                    power=self._read("power", 54), voltage=self._read("voltage", 118),
                    source_voltage=self._read("sourceVoltage", 54),
                    source_current_rms_a=np.sqrt(np.mean(current**2, axis=-1)),
                    source_current_peak_a=np.abs(current).max(axis=-1), fault_active=self.mask != 0,
                    active_agents=np.ones((1,54),bool),control_indices=self.control_indices.copy())

    def advance(self, parameters: np.ndarray) -> dict:
        self._set_parameters(parameters)
        finish = round(float(self.time[0])+self.scenario.decision_s, 12)
        while self.time[0] < finish-1e-10:
            maximum = min(self.communication_step_s, .0001) if self.mask[0] else self.communication_step_s
            h = min(maximum, finish-float(self.time[0]))
            for event in self.scenario.events:
                for boundary in (event.on_s, event.off_s):
                    if boundary is not None and self.time[0]+1e-10 < boundary < self.time[0]+h-1e-10:
                        h = boundary-float(self.time[0])
            self.slave.doStep(currentCommunicationPoint=float(self.time[0]), communicationStepSize=h)
            self.time[0] = round(float(self.time[0])+h, 12)
            # Actual contacts, not a planned fault-duration oracle, govern the
            # fine opening communication interval.
            self.mask = np.array([int(round(self.slave.getReal([self.references["faultMask"]])[0]))])
        signals = self.observe()
        if any(not np.isfinite(v).all() for v in signals.values()):
            raise FloatingPointError("Nonfinite native transition")
        return signals

    def event_log(self) -> list[dict]:
        return [dict(event_id=e.event_id, on_s=e.on_s, clear_command_s=e.off_s,
                     actual_open_s=self.actual_open[0].tolist()) for e in self.scenario.events
                if e.kind == "three_phase_ground_fault"]

    def close(self) -> None:
        try:
            if self.slave is not None:
                try:
                    self.slave.terminate()
                finally:
                    self.slave.freeInstance()
                    self.slave = None
        finally:
            if self.resource_directory is not None:
                self.resource_directory.cleanup()
                self.resource_directory = None


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("scenario", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(export(ScenarioSpec.read(args.scenario), args.output), flush=True)


if __name__ == "__main__":
    main()
