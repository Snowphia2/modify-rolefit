"""Independent FMI2 feedback reference for declared mixed/weak VSG grids.

Only policy inputs are shared with the benchmark. Electrical integration and
events execute inside the OpenModelica FMU, with no EnvPool/Python fallback.
"""
from __future__ import annotations
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile
import numpy as np
from fmpy import extract,read_model_description
from fmpy.fmi2 import FMU2Slave
from .specs import ScenarioSpec
from .mixed39_plant import Mixed39Plant
from .native_action_replay import replay_model
from .experiment import digest,write_json
from .provenance import save_provenance
from .fmu118 import validate_manifest_scenario


def generate(spec: ScenarioSpec):
    plant=Mixed39Plant(spec.events,h=spec.integration_s,dt=spec.decision_s,initialization=spec.initialization,map_id=spec.map_id)
    c=plant.circuit;source=replay_model(plant,Path('unused_fmi_table'))
    source=re.sub(r'  Modelica.Blocks.Sources.CombiTimeTable replay\([^;]+;\n','',source)
    vector=lambda values:'{'+','.join(format(float(value),'.17g') for value in values)+'}'
    inputs=(f'  input Real commandM[{len(c.control_indices)}](start={vector(c.baseline_M[c.control_indices])});\n'
        f'  input Real commandD[{len(c.control_indices)}](start={vector(c.baseline_D[c.control_indices])});\n')
    source=source.replace('\nequation\n','\n'+inputs+'equation\n',1)
    for slot,index in enumerate(c.control_indices):
        source=source.replace(f'replay.y[{2*slot+1}]',f'commandM[{slot+1}]').replace(f'replay.y[{2*slot+2}]',f'commandD[{slot+1}]')
        # Keep input coefficients out of the FMU descriptor derivative matrix.
        pattern=rf'  (.+)\*der\(deltaOmega\[{index+1}\]\)=([^;]+);'
        source,count=re.subn(pattern,lambda match:f'  der(deltaOmega[{index+1}])=({match[2]})/({match[1]});',source)
        if count!=1:raise ValueError('FMU VSG acceleration equation changed')
    if 'replay.' in source:raise ValueError('Unexpected recorded-action dependency in feedback FMU')
    return source,c


def export(spec: ScenarioSpec,output: Path):
    source,c=generate(spec);output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,spec.digest);(output/'Network.mo').write_text(source)
    (output/'export.mos').write_text('''loadModel(Modelica, {"4.1.0"});
loadString("package Mixed39Bench end Mixed39Bench;");loadFile("Network.mo");getErrorString();
setCommandLineOptions("--fmiFlags=s:cvode --fmiFilter=none --preOptModules-=introduceOutputAliases");
buildModelFMU(Mixed39Bench.Network,version="2.0",fmuType="cs");getErrorString();''')
    try:
        completed=subprocess.run(['omc','export.mos'],cwd=output,capture_output=True,text=True)
        (output/'export.log').write_text(completed.stdout+completed.stderr)
        candidates=list(output.glob('*.fmu'))
        if completed.returncode or len(candidates)!=1 or 'Error:' in completed.stdout+completed.stderr:
            raise RuntimeError('Mixed feedback FMU export failed or options rejected')
        fmu=candidates[0]
        with zipfile.ZipFile(fmu) as archive:
            flags=[json.loads(archive.read(name)) for name in archive.namelist() if name.endswith('_flags.json')]
        if len(flags)!=1 or flags[0].get('s')!='cvode':raise ValueError('FMU archive does not contain the registered CVODE solver flag')
        write_json(output/'fmu_manifest.json',dict(scenario=spec.to_dict(),physical_sha256=spec.physical_digest,
            fmu=fmu.name,fmu_sha256=digest(fmu),model_sha256=digest(output/'Network.mo'),
            control_indices=c.control_indices.tolist(),n_sources=c.ng,n_agents=len(c.control_indices),
            baseline_M=c.baseline_M[c.control_indices].tolist(),baseline_D=c.baseline_D[c.control_indices].tolist(),
            internal_solver='OpenModelica_FMI2_CVODE',map=c.metadata(),
            export_options='fmiFlags=s:cvode_fmiFilter=none_preOptModules_without_introduceOutputAliases',
            solver_flags=flags[0],solver_flag_verified_in_archive=True,
            scope='independent_native_feedback_reference_not_training_backend_or_physical_capacity_qualification'))
        return fmu
    except BaseException as error:
        write_json(output/'invalid.json',dict(error_type=type(error).__name__,error=str(error)));raise


def validate_export_source(directory: Path, metadata: dict) -> None:
    """Bind the archived model to both its manifest and current equations."""
    model=directory/'Network.mo'
    if digest(model)!=metadata['model_sha256']:
        raise ValueError('Mixed FMU archived Modelica source changed')
    source,_=generate(ScenarioSpec.from_dict(metadata['scenario']))
    if model.read_text()!=source:
        raise ValueError('Mixed FMU equations differ from current reference generator')


def native_clock_step(now: float, maximum: float, clocks) -> float:
    """Visit the native event clock with a 1ns floating-point crossing margin."""
    step=maximum
    for clock in clocks:
        distance=float(clock)-now
        if np.isfinite(distance) and distance>=-1e-10 and distance<step:
            step=min(step,max(1e-9,distance+1e-9))
    return step


class FMUMixedBackend:
    def __init__(self,spec: ScenarioSpec,directory: Path,communication_step_s: float=.0001):
        if not np.isfinite(communication_step_s) or not 0<communication_step_s<=min(.0001,spec.decision_s):
            raise ValueError('Mixed reference communication interval must be positive and at most100us')
        self.scenario=spec;self.directory=directory.resolve();self.communication_step_s=communication_step_s
        self.metadata=json.loads((self.directory/'fmu_manifest.json').read_text());validate_manifest_scenario(spec,self.metadata)
        validate_export_source(self.directory,self.metadata)
        self.fmu_path=self.directory/self.metadata['fmu']
        if digest(self.fmu_path)!=self.metadata['fmu_sha256']:raise ValueError('Mixed FMU binary changed')
        self.circuit=Mixed39Plant(spec.events,h=spec.integration_s,dt=spec.decision_s,initialization=spec.initialization,map_id=spec.map_id).circuit
        self.n_sources=self.circuit.ng;self.control_indices=self.circuit.control_indices;self.n_agents=len(self.control_indices)
        if self.metadata['control_indices']!=self.control_indices.tolist() or self.metadata['n_sources']!=self.n_sources:
            raise ValueError('Mixed FMU source roles differ')
        self.baseline=np.stack([self.circuit.baseline_M[self.control_indices],self.circuit.baseline_D[self.control_indices]],axis=-1)
        self.voltage_base_v=self.circuit.vref;self.initialization=spec.initialization+'_independent_native_FMU'
        self.map_manifest=self.circuit.metadata();self.plant=self;self.n_envs=1
        self.power_events=tuple(e for e in spec.events if e.kind in {'load_z','source_power'})
        self.switch_events=tuple(e for e in spec.events if e.kind in {'line_trip','source_trip'})
        self.active_events=set();self.active_agents=np.ones(self.n_agents,bool)
        self.description=read_model_description(self.fmu_path)
        self.references={v.name:v.valueReference for v in self.description.modelVariables}
        self.contact_clock_references=[self.references[f'fault.nextCheckTime[{p}]'] for p in range(1,4)] if any(
            e.kind=='three_phase_ground_fault' for e in spec.events) else []
        self.slave=None;self.resources=None;self.initialized=False;self.last_parameters=None

    def _read(self,name,count):
        if not count:return np.empty((1,0))
        return np.asarray(self.slave.getReal([self.references[f'{name}[{i+1}]'] for i in range(count)]))[None]

    def _set_parameters(self,parameters):
        parameters=np.asarray(parameters,float)
        if parameters.shape!=(1,self.n_agents,2) or not np.isfinite(parameters).all() or np.any(parameters[...,0]<=0) or np.any(parameters[...,1]<0):
            raise ValueError('FMU commands cover only the declared VSG M/D slots')
        parameters=np.where(self.active_agents[None,:,None],parameters,self.baseline[None])
        if self.last_parameters is None or not np.array_equal(parameters,self.last_parameters):
            refs=[self.references[f'{name}[{i+1}]'] for name in ('commandM','commandD') for i in range(self.n_agents)]
            self.slave.setReal(refs,np.r_[parameters[0,:,0],parameters[0,:,1]].tolist())
        self.last_parameters=parameters.copy();self.applied_parameters=parameters.copy()

    def reset(self):
        self.close();self.resources=tempfile.TemporaryDirectory(prefix='vsg-mixed-fmu-')
        directory=Path(self.resources.name);extract(self.fmu_path,unzipdir=directory)
        self.slave=FMU2Slave(guid=self.description.guid,unzipDirectory=str(directory),
            modelIdentifier=self.description.coSimulation.modelIdentifier,instanceName='mixed_reference')
        self.slave.instantiate();self.slave.setupExperiment(startTime=0.,stopTime=self.scenario.task.end_s,tolerance=1e-9)
        self.slave.enterInitializationMode();self.last_parameters=None;self.active_agents[:]=True
        self._set_parameters(self.baseline[None]);self.slave.exitInitializationMode();self.initialized=True
        self.time=np.array([0.]);self.active_events.clear();return self.observe()

    def operating_mask(self):return self._operating_sources.copy()

    def observe(self):
        self.first_slip=np.array(self.slave.getReal([self.references['firstSlip']]))
        fault=any(e.kind=='three_phase_ground_fault' for e in self.scenario.events)
        self.actual_open=self._read('fault.actualOpenTime',3) if fault else np.full((1,3),-1.)
        fault_active=bool(self.slave.getReal([self.references['faultActive']])[0]>.5)
        self.mask=np.array([7 if fault_active else 0])
        now=float(self.time[0]);self.active_events={e.event_id for e in self.power_events+self.switch_events
            if now>=e.on_s-1e-9 and (e.off_s is None or now<e.off_s-1e-9)}
        self._operating_sources=np.ones(self.n_sources,bool)
        for e in self.switch_events:
            if e.kind=='source_trip' and e.event_id in self.active_events:self._operating_sources[self.circuit.gen_buses==e.target-1]=False
        self.active_agents=self._operating_sources[self.control_indices].copy()
        voltage=self._read('voltage',self.circuit.nb)
        result=dict(time=self.time.copy(),frequency=self._read('frequency',self.n_sources),theta=self._read('theta',self.n_sources),
            power=self._read('power',self.n_sources),voltage=voltage,source_voltage=voltage[:,self.circuit.gen_buses],
            source_current_rms_a=self._read('sourceCurrentRms',self.n_sources),source_current_peak_a=self._read('sourceCurrentPeak',self.n_sources),
            sg_mechanical_power_w=self._read('mechanicalPower',len(self.circuit.sg_indices)),
            fault_active=np.array([fault_active]),active_agents=self._operating_sources[None].copy(),control_indices=self.control_indices.copy())
        if any(not np.isfinite(value).all() for value in result.values()):raise FloatingPointError('Native FMU signals nonfinite')
        return result

    def advance(self,parameters):
        self._set_parameters(parameters);finish=round(float(self.time[0])+self.scenario.decision_s,12)
        while self.time[0]<finish-1e-10:
            step=min(self.communication_step_s,finish-float(self.time[0]))
            for event in self.scenario.events:
                for boundary in (event.on_s,event.off_s):
                    distance=boundary-float(self.time[0]) if boundary is not None else -1.
                    if 1e-10<distance<step-1e-10:step=distance
            if self.contact_clock_references:
                step=native_clock_step(float(self.time[0]),step,self.slave.getReal(self.contact_clock_references))
            self.slave.doStep(currentCommunicationPoint=float(self.time[0]),communicationStepSize=step)
            self.time[0]=round(float(self.time[0])+step,12)
        return self.observe()

    def event_log(self):
        rows=[]
        for e in self.scenario.events:
            if e.kind=='three_phase_ground_fault':
                rows.append(dict(event_id=e.event_id,on_s=e.on_s,clear_command_s=e.off_s,actual_open_s=self.actual_open[0].tolist()))
            else:
                for time,active in ((e.on_s,True),(e.off_s,False)):
                    if time is not None and self.time[0]>=time-1e-9:rows.append(dict(event_id=e.event_id,kind=e.kind,target=e.target,time_s=time,active=active,
                        timing='native_scheduled_equation_boundary_fine_communication_not_independent_event_timestamp'))
        return rows

    def close(self):
        try:
            if self.slave is not None:
                try:
                    if self.initialized:self.slave.terminate()
                finally:self.slave.freeInstance();self.slave=None;self.initialized=False
        finally:
            if self.resources is not None:self.resources.cleanup();self.resources=None


def main():
    import argparse
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('scenario',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(export(ScenarioSpec.read(args.scenario),args.output))


if __name__=='__main__':main()
