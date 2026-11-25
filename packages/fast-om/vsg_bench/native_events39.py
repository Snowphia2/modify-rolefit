"""Independent original Modelica circuit reference for39 source-command scenarios."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd
from .probe39_periodic import native_source
from .envpool39 import Native39Backend,validate_scenario,source_slots
from .operating39 import ROOT,read_circuit
from .experiment import write_json
from .specs import ScenarioSpec


def model_source(spec):
    validate_scenario(spec)
    if spec.initialization!='periodic_original39':raise ValueError('Native39 event reference requires its explicit periodic initial state')
    source,point=native_source();manifest,_,_,_=read_circuit()
    faults=[e for e in spec.events if e.kind=='three_phase_ground_fault']
    if faults:
        fault=faults[0]
        for name,value in [('enableFault','true'),('faultOn',f'{fault.on_s:.17g}'),('faultOff',f'{fault.off_s:.17g}')]:
            source,count=re.subn(rf'(parameter (?:Boolean|Real) {name}(?:\([^;]*?\))?\s*=\s*)[^;]+;',rf'\g<1>{value};',source,count=1)
            if count!=1:raise ValueError('Original39 fault parameter declaration changed')
    for slot,machine in enumerate(manifest['machine_ids']):
        events=[e for e in spec.events if e.kind=='source_power' and source_slots()[e.target]==slot]
        if not events:continue
        expression=f'{manifest["pset_w"][slot]:.17g}'
        for e in events:
            condition=f'time >= {e.on_s:.17g}'+(f' and time < {e.off_s:.17g}' if e.off_s is not None else '')
            expression+=f'+(if {condition} then {e.amplitude*1e6:.17g} else 0)'
        pattern=rf'(Controls\.Original control_{machine}\([^;]*?Pset_W=)[^,]+,'
        source,count=re.subn(pattern,rf'\g<1>({expression}),',source,count=1)
        if count!=1:raise ValueError('Original39 source command binding changed')
    loads=[e for e in spec.events if e.kind=='load_z']
    if loads:
        from .export39_load import generate
        _,calibration,_=generate({e.target:1. for e in loads})
        buses={row['bus']:row for row in calibration}
        declarations='''  model TimedNominalLoad3
    parameter Real G;
    parameter Real tOn;
    parameter Real tOff;
    Modelica.Electrical.Analog.Interfaces.Pin p[3];
  equation
    for k in 1:3 loop p[k].i=(if time>=tOn and time<tOff then G*p[k].v else 0); end for;
  end TimedNominalLoad3;
'''
        connections=[]
        negative=[e for e in loads if e.amplitude<0]
        if negative:
            from .load39_reduction import load_inventory
            inventory=load_inventory()
            declarations+='''  model RetainedResistiveLoad3
    input Real G;
    Modelica.Electrical.Analog.Interfaces.Pin p[3];
  equation
    for k in 1:3 loop p[k].i=G*p[k].v; end for;
  end RetainedResistiveLoad3;
'''
            for bus in sorted({e.target for e in negative}):
                row=buses[bus];vll=row['reference_line_voltage_rms_v']
                original=inventory[bus]
                baseline=sum(load['g_s'] for load in original)
                for load in original:
                    expression=format(load['g_s'],'.17g')
                    for event in negative:
                        if event.target!=bus:continue
                        condition=f'time>={event.on_s:.17g}'+(f' and time<{event.off_s:.17g}' if event.off_s is not None else '')
                        delta=event.amplitude*1e6/vll**2*load['g_s']/baseline
                        expression+=f'+(if {condition} then {delta:.17g} else 0)'
                    pattern=rf'Components\.ParallelRLCLoad3 {load["name"]}\([^;]+;'
                    source,count=re.subn(pattern,f'RetainedResistiveLoad3 {load["name"]}(G={expression});',source)
                    if count!=1:raise ValueError('Native original resistive demand changed')
        for i,e in enumerate(loads):
            if e.amplitude<0:continue
            row=buses[e.target];g=row['added_phase_conductance_s']*e.amplitude
            off=f'{e.off_s:.17g}' if e.off_s is not None else 'Modelica.Constants.inf'
            declarations+=f'  TimedNominalLoad3 addedLoad{i}(G={g:.17g},tOn={e.on_s:.17g},tOff={off});\n'
            for phase,node in enumerate(row['phase_node_indices_one_based'],1):
                connections.append(f'  connect(node[{node}],addedLoad{i}.p[{phase}]);')
        source=source.replace('\nequation\n','\n'+declarations+'equation\n',1)
        source=source.replace('\ninitial equation\n','\n'+'\n'.join(connections)+'\ninitial equation\n',1)
    return source,point


def run(spec: ScenarioSpec,output: Path):
    source,point=model_source(spec);output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    from .provenance import save_provenance
    save_provenance(output,spec.digest)
    work=output/'build';work.mkdir();model=ROOT/'openmodelica_vsg/modelica/VSG39'
    for name in ('Components.mo','Controls.mo'):
        body=(model/name).read_text().replace('within VSG39;','within VSG39Periodic;')
        if name=='Controls.mo':body=body.replace('parameter Real Pset_W(unit="W") = 100e6','input Real Pset_W(unit="W") = 100e6')
        (work/name).write_text(body)
    (work/'Network.mo').write_text(source);write_json(output/'scenario.json',spec.to_dict())
    write_json(output/'operating_point.json',point.metadata())
    (work/'build.mos').write_text(f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG39Periodic end VSG39Periodic;");
loadFile("Components.mo");loadFile("Controls.mo");loadFile("Network.mo");
buildModel(VSG39Periodic.Network,stopTime={spec.task.end_s:.17g},numberOfIntervals={round(spec.task.end_s/spec.decision_s)},tolerance=1e-10,outputFormat="csv",variableFilter="time|benchFrequency.*|benchTheta.*|benchPower.*|fault_2725.actualOpenTime.*");
getErrorString();''')
    try:
        compiled=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(compiled.stdout+compiled.stderr)
        binary=work/'VSG39Periodic.Network'
        if compiled.returncode or not binary.exists():raise RuntimeError('Native39 source-event build failed')
        simulation=subprocess.run([str(binary),'-s=ida','-idaLS=klu','-maxStepSize=0.0001',
            f'-stopTime={spec.task.end_s:.17g}',f'-stepSize={spec.decision_s:.17g}','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(simulation.stdout+simulation.stderr)
        if simulation.returncode:raise RuntimeError('Native39 source-event simulation failed')
        raw=pd.read_csv(output/'native.csv').groupby('time',sort=True).last().reset_index()
        t=np.arange(round(spec.task.end_s/spec.decision_s)+1)*spec.decision_s
        if abs(raw['time'].iloc[-1]-spec.task.end_s)>1e-7:raise ValueError('Native39 source-event horizon incomplete')
        native={k:np.stack([np.interp(t,raw['time'],raw[f'{label}[{j+1}]']) for j in range(10)],axis=-1)
            for k,label in [('frequency','benchFrequency'),('theta','benchTheta'),('power','benchPower')]}
        backend=Native39Backend(spec,num_threads=2)
        try:
            history=[backend.reset()]
            for _ in t[1:]:history.append(backend.advance(backend.baseline[None]))
            fast={k:np.concatenate([s[k] for s in history]) for k in ('frequency','theta','power')}
            fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
            opened=np.array([raw[f'fault_2725.actualOpenTime[{j+1}]'].iloc[-1] for j in range(3)]) if fault else np.array([])
            contacts_equal=not fault or np.array_equal(opened>=0,backend.plant.actual_open[0]>=0)
            contact_error=float(abs(opened-backend.plant.actual_open[0]).max()) if fault else 0.
            events=backend.event_log()
        finally:backend.close()
        np.savez_compressed(output/'native.npz',time=t,**native);np.savez_compressed(output/'envpool.npz',time=t,**fast)
        errors=dict(frequency_hz=float(abs(native['frequency']-fast['frequency']).max()),
            relative_angle_deg=float(abs((native['theta']-native['theta'][:,:1])-(fast['theta']-fast['theta'][:,:1])).max()*180/np.pi),
            power_w=float(abs(native['power']-fast['power']).max()),contact_s=contact_error)
        report=dict(passed=errors['frequency_hz']<.001 and errors['relative_angle_deg']<.1 and contacts_equal and contact_error<.00011,
            errors=errors,contact_status_equal=contacts_equal,event_log=events,
            scope='fixed_original_controller_recorded_frequency_angle_and_contacts_power_discrepancy_reported',
            exclusions=['unobserved_current_peaks','formal_effectiveness','arbitrary_learned_actions'])
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('scenario',type=Path);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=run(ScenarioSpec.read(args.scenario),args.output);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
