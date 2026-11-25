"""Independent Modelica replay of recorded applied VSG M/D commands.

The policy is not queried against native observations. This verifies one recorded
open-loop action trajectory, not a closed-loop policy or its full action envelope.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from .specs import ScenarioSpec
from .mixed39_plant import Mixed39Plant
from .native_mixed39 import model,score_reference
from .native_sampling import read_native_csv
from .controllers import FixedController
from .experiment import digest,write_json
from .provenance import save_provenance
from .validate import compare


def replay_model(plant,table: Path):
    c=plant.circuit;source=model(plant)
    declaration=('  Modelica.Blocks.Sources.CombiTimeTable replay(tableOnFile=true,tableName="controls",'
        f'fileName={json.dumps(str(table.resolve()))},columns=2:{1+2*len(c.control_indices)},'
        'smoothness=Modelica.Blocks.Types.Smoothness.ConstantSegments,'
        'extrapolation=Modelica.Blocks.Types.Extrapolation.HoldLastPoint,'
        'timeEvents=Modelica.Blocks.Types.TimeEvents.Always);\n')
    source=source.replace('\nequation\n','\n'+declaration+'equation\n',1)
    literal=lambda value:format(float(value),'.17g')
    for slot,index in enumerate(c.control_indices):
        old_m,old_d=literal(c.baseline_M[index]),literal(c.baseline_D[index])
        new_m,new_d=f'replay.y[{2*slot+1}]',f'replay.y[{2*slot+2}]'
        trips=[e for e in plant.switch_events if e.kind=='source_trip' and e.target-1==c.gen_buses[index]]
        if trips:
            condition=' or '.join(f'time>={literal(e.on_s)}' for e in trips)
            new_m=f'(if {condition} then {old_m} else {new_m})';new_d=f'(if {condition} then {old_d} else {new_d})'
            old_m=f'(if {condition} then {old_m} else {old_m})';old_d=f'(if {condition} then {old_d} else {old_d})'
        prefix=f'  {old_m}*der(deltaOmega[{index+1}])='
        suffix=f'-{old_d}*deltaOmega[{index+1}];'
        if source.count(prefix)!=1 or source.count(suffix)!=1:raise ValueError('Native VSG equation layout changed')
        source=source.replace(prefix,f'  {new_m}*der(deltaOmega[{index+1}])=',1)
        source=source.replace(suffix,f'-{new_d}*deltaOmega[{index+1}];',1)
    return source


def run(recorded: Path,output: Path):
    recorded=recorded.resolve();output=output.resolve();spec=ScenarioSpec.read(recorded/'scenario.json')
    if spec.map_id not in {'GRID39-K5','GRID9-G4'} and not spec.map_id.startswith('WEAKGRID'):
        raise ValueError('Action replay currently supports declared mixed and weak maps')
    result=json.loads((recorded/'result.json').read_text())
    with np.load(recorded/'signals.npz') as data:prior={name:data[name].copy() for name in data.files}
    plant=Mixed39Plant(spec.events,h=spec.integration_s,dt=spec.decision_s,initialization=spec.initialization,map_id=spec.map_id);c=plant.circuit
    time=prior['time'];parameters=prior['applied_parameters'];command_time=prior['parameter_time']
    if (time.ndim!=1 or len(time)<2 or parameters.shape!=(len(time)-1,len(c.control_indices),2) or
        command_time.shape!=(len(time)-1,) or not np.isfinite(parameters).all() or np.any(parameters[...,0]<=0) or
        np.any(parameters[...,1]<0) or not np.allclose(command_time,time[:-1],rtol=0,atol=1e-9) or
        abs(time[0])>1e-9 or not np.allclose(np.diff(time),spec.decision_s,rtol=0,atol=1e-8)):
        raise ValueError('Recorded applied commands must cover each exact decision transition')
    if not np.array_equal(prior['control_source_indices'],c.control_indices):raise ValueError('Recorded action-to-source mapping differs')
    if not np.allclose(prior['theta'][0],np.angle(c.emf),rtol=0,atol=1e-9):raise ValueError('Recorded initial source phases differ')
    output.mkdir(parents=True,exist_ok=False);save_provenance(output,spec.digest)
    work=output/'build';work.mkdir();table=work/'controls.txt'
    rows=np.c_[time,np.r_[parameters.reshape(len(parameters),-1),parameters[-1].reshape(1,-1)]]
    with table.open('w') as handle:
        handle.write(f'#1\ndouble controls({len(rows)},{rows.shape[1]})\n')
        np.savetxt(handle,rows,fmt='%.17g')
    source=replay_model(plant,table);(work/'Network.mo').write_text(source)
    write_json(output/'registration.json',dict(recorded=str(recorded),
        recorded_sha256={name:digest(recorded/name) for name in ('scenario.json','signals.npz','result.json')},
        controls_sha256=digest(table),model_sha256=digest(work/'Network.mo'),map=c.metadata(),
        recorded_controller=result['controller'],checkpoint_sha256=result.get('checkpoint_sha256'),
        horizon_s=float(time[-1]),command_hold='constant_segments_recorded_applied_absolute_M_D',
        scope='one_recorded_open_loop_trajectory_not_native_policy_feedback_or_action_envelope'))
    (work/'build.mos').write_text(f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package Mixed39Bench end Mixed39Bench;");loadFile("Network.mo");getErrorString();
buildModel(Mixed39Bench.Network,stopTime={time[-1]:.17g},numberOfIntervals={len(time)-1},tolerance=1e-9,outputFormat="csv",variableFilter="time|frequency.*|theta.*|power.*|mechanicalPower.*|voltage.*|sourceCurrent.*|faultActive|fault.actualOpenTime.*|firstSlip");getErrorString();''')
    try:
        built=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(built.stdout+built.stderr);binary=work/'Mixed39Bench.Network'
        if built.returncode or not binary.exists():raise RuntimeError('Native action replay build failed')
        completed=subprocess.run([str(binary),'-s=ida','-idaLS=klu','-maxStepSize=0.0001',
            f'-stopTime={time[-1]:.17g}',f'-stepSize={spec.decision_s:.17g}','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(completed.stdout+completed.stderr)
        if completed.returncode:raise RuntimeError('Native applied-command integration failed')
        raw,alignment=read_native_csv(output/'native.csv',spec)
        if abs(raw['time'].iloc[-1]-time[-1])>1e-7:raise ValueError('Native action replay did not reach recorded horizon')
        arrays={key:(np.stack([np.interp(time,raw['time'],raw[f'{label}[{i+1}]']) for i in range(count)],axis=-1)
            if count else np.empty((len(time),0))) for key,label,count in
            [('frequency','frequency',c.ng),('theta','theta',c.ng),('power','power',c.ng),
            ('sg_mechanical_power_w','mechanicalPower',len(c.sg_indices)),('voltage','voltage',c.nb),
            ('source_current_rms_a','sourceCurrentRms',c.ng),('source_current_peak_a','sourceCurrentPeak',c.ng)]}
        positions=np.clip(np.searchsorted(raw['time'].to_numpy(),time+1e-10,side='right')-1,0,len(raw)-1)
        arrays['fault_active']=raw['faultActive'].to_numpy()[positions]>.5;arrays['active_agents']=np.ones_like(arrays['frequency'],bool)
        for event in spec.events:
            if event.kind=='source_trip':arrays['active_agents'][:,c.gen_buses==event.target-1]&=(time<event.on_s-1e-9)[:,None]
        contacts=[float(raw[f'fault.actualOpenTime[{i+1}]'].iloc[-1]) for i in range(3)] if plant.faults else None
        np.savez_compressed(output/'native.npz',time=time,**arrays)
        reference=score_reference(spec,output,FixedController(),dict(actual_open_s=contacts,
            native_first_slip_s=float(raw['firstSlip'].iloc[-1]),event_time_alignment=alignment))
        reference.update(controller=result['controller'],checkpoint_sha256=result.get('checkpoint_sha256'),
            controller_execution='recorded_applied_parameters_open_loop_not_policy_feedback')
        write_json(output/'result.json',reference)
        gate=compare(output,recorded,output/'gate.json')
        errors={key:float(abs(arrays[key]-prior[key]).max(initial=0)) for key in
            ('power','voltage','source_current_rms_a','source_current_peak_a','sg_mechanical_power_w') if key in prior}
        report=dict(gate=gate,full_recorded_electrical_errors=errors,
            scope='only_recorded_applied_parameter_trajectory',exclusions=['native_policy_feedback','full_action_envelope','unobserved_EMT_peak_current'])
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(error_type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('recorded',type=Path);parser.add_argument('--output',type=Path,required=True)
    report=run(**vars(parser.parse_args()));print(json.dumps(dict(passed=report['gate']['passed'],scope=report['scope'])))


if __name__=='__main__':main()
