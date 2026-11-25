"""Independent IDA replay of an actually recorded piecewise-constant M/D input.

This qualifies one recorded input trajectory. The policy is not executed inside
the reference simulator; closed-loop policy robustness is a separate question.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from .experiment import digest,write_json
from .metrics import Trace,score
from .native33 import generate_reference
from .native_sampling import read_native_csv
from .specs import ScenarioSpec
from .termination import terminate_trace,censor_contacts
from .validate import compare


def controlled_source(spec: ScenarioSpec,times: np.ndarray,parameters: np.ndarray):
    source,circuit=generate_reference(spec)
    times=np.asarray(times,float);parameters=np.asarray(parameters,float)
    if (times.ndim!=1 or not len(times) or abs(times[0])>1e-12 or not np.isfinite(times).all()
            or np.any(np.diff(times)<=0) or times[-1]>=spec.task.end_s
            or parameters.shape!=(len(times),len(circuit.control_indices),2)
            or not np.isfinite(parameters).all() or np.any(parameters[...,0]<=0) or np.any(parameters[...,1]<0)):
        raise ValueError('Recorded input requires finite increasing decision times and positive inertia')
    expected=np.arange(len(times))*spec.decision_s
    if not np.allclose(times,expected,rtol=0,atol=1e-9):raise ValueError('Recorded control timestamps differ from decision clock')
    # Append the final held row, so no control extrapolation is needed at stop.
    table=np.concatenate([times[:,None],parameters.reshape(len(times),-1)],axis=1)
    table=np.vstack([table,np.r_[spec.task.end_s,table[-1,1:]]])
    literal='['+';'.join(','.join(format(x,'.17g') for x in row) for row in table)+']'
    columns='{'+','.join(str(i) for i in range(2,2+2*len(circuit.control_indices)))+'}'
    block=f'  Modelica.Blocks.Sources.CombiTimeTable controls(table={literal},columns={columns},smoothness=Modelica.Blocks.Types.Smoothness.ConstantSegments,extrapolation=Modelica.Blocks.Types.Extrapolation.HoldLastPoint);\n'
    source=source.replace('\nequation\n','\n'+block+'equation\n',1)
    for label in ('M','D'):
        source,count=re.subn(rf'  parameter Real {label}\[3\]=[^;]+;',f'  Real {label}[3];',source,count=1)
        if count!=1:raise ValueError('Native reference parameter declaration changed')
    equations=[]
    controls={int(j):i for i,j in enumerate(circuit.control_indices)}
    for j in range(circuit.ng):
        for offset,label in enumerate(('M','D')):
            value=(f'controls.y[{2*controls[j]+offset+1}]' if j in controls else
                format((circuit.baseline_M if offset==0 else circuit.baseline_D)[j],'.17g'))
            equations.append(f'  {label}[{j+1}]={value};')
    source=source.replace('end Network;','\n'.join(equations)+'\nend Network;')
    return source,circuit


def replay(candidate: Path,output: Path) -> dict:
    candidate=candidate.resolve();output=output.resolve()
    spec=ScenarioSpec.read(candidate/'scenario.json')
    result=json.loads((candidate/'result.json').read_text())
    with np.load(candidate/'signals.npz') as saved:data={key:saved[key].copy() for key in saved.files}
    params=data['applied_parameters'];times=data['parameter_time']
    if (not len(times) or params.shape[0]!=len(times) or len(data['time'])!=len(times)+1
            or not np.allclose(times,data['time'][:-1],rtol=0,atol=1e-9)):
        raise ValueError('Recorded input and successor trace lengths differ')
    source,c=controlled_source(spec,times,params)
    if not np.array_equal(data['control_source_indices'],c.control_indices):raise ValueError('Recorded control source slots differ')
    stop=float(data['time'][-1])
    if stop>spec.task.end_s+1e-9:raise ValueError('Recorded trace exceeds registered horizon')
    output.mkdir(parents=True,exist_ok=False);work=output/'build';work.mkdir()
    write_json(output/'registration.json',dict(candidate=str(candidate),
        input_sha256={n:digest(candidate/n) for n in ('scenario.json','result.json','signals.npz')},
        scope='independent_IDA_replay_of_recorded_controls_no_policy_feedback',recorded_horizon_s=stop))
    (output/'scenario.json').write_text((candidate/'scenario.json').read_text())
    (work/'Network.mo').write_text(source)
    (work/'build.mos').write_text(f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG33Bench end VSG33Bench;");
loadFile("Network.mo");
buildModel(VSG33Bench.Network,stopTime={stop:.17g},numberOfIntervals={len(times)},tolerance=1e-8,outputFormat="csv",variableFilter="time|frequency.*|theta.*|power.*|voltage.*|sourceCurrent.*|firstSlip|faultActive|fault.actualOpenTime.*");
getErrorString();''')
    try:
        build=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(build.stdout+build.stderr)
        binary=work/'VSG33Bench.Network'
        if build.returncode or not binary.exists():raise RuntimeError('Recorded control reference build failed')
        raw=output/'native.csv'
        run=subprocess.run([str(binary),f'-stopTime={stop:.17g}',f'-stepSize={spec.decision_s:.17g}',
            '-maxStepSize=0.0001','-s=ida','-idaLS=klu','-r='+str(raw)],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(run.stdout+run.stderr)
        if run.returncode or not raw.exists():raise RuntimeError('Recorded control reference execution failed')
        native,alignment=read_native_csv(raw,spec)
        t=data['time'];arrays={}
        if abs(native['time'].iloc[-1]-stop)>1e-7:raise ValueError('Native replay did not cover recorded horizon')
        for name,count in [('frequency',3),('theta',3),('power',3),('voltage',33),('sourceCurrentRms',3),('sourceCurrentPeak',3)]:
            key={'sourceCurrentRms':'source_current_rms_a','sourceCurrentPeak':'source_current_peak_a'}.get(name,name)
            arrays[key]=np.stack([np.interp(t,native['time'],native[f'{name}[{j+1}]']) for j in range(count)],axis=-1)
        active=np.ones_like(arrays['frequency'],bool)
        for event in spec.events:
            if event.kind=='source_trip':active[:,c.gen_buses==event.target-1]&=(t<event.on_s-1e-9)[:,None]
        positions=np.clip(np.searchsorted(native['time'].to_numpy(),t+1e-10,side='right')-1,0,len(native)-1)
        arrays['fault_active']=native['faultActive'].to_numpy()[positions]>.5
        trace=Trace(t,arrays['frequency'],arrays['theta'],arrays['power'],arrays['voltage'],arrays['source_current_rms_a'],arrays['fault_active'],active)
        slip=float(native['firstSlip'].iloc[-1]);trace,termination=terminate_trace(trace,spec.task,slip if slip>=0 else None)
        count=len(trace.time)
        np.savez_compressed(output/'signals.npz',time=trace.time,active_agents=active[:count],
            control_source_indices=c.control_indices,applied_parameters=params[:count-1],parameter_time=times[:count-1],
            **{key:value[:count] for key,value in arrays.items()})
        fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
        opened=[float(native[f'fault.actualOpenTime[{p+1}]'].iloc[-1]) for p in range(3)] if fault else []
        opened=censor_contacts(opened,float(trace.time[-1]));cleared=not fault or min(opened)>=0
        start=max(opened) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events),default=0.)
        if start>=trace.time[-1]:start=float(trace.time[0])
        scored=score(trace,spec.task,start_s=start,first_slip_s=termination['first_slip_s'],cleared=bool(cleared))
        scored.update(controller=result['controller'],checkpoint_sha256=result.get('checkpoint_sha256'),native_open_s=opened,
            backend='OpenModelica33_IDA_recorded_input_replay',termination_report=termination,event_time_alignment=alignment)
        write_json(output/'result.json',scored)
        gate=compare(output,candidate,output/'gate.json')
        write_json(output/'report.json',dict(gate=gate,scope='one_recorded_control_sequence',
            no_claim_about='closed_loop_policy_feedback_in_IDA_or_arbitrary_action_envelope'))
        return gate
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('candidate',type=Path);parser.add_argument('--output',type=Path,required=True)
    result=replay(**vars(parser.parse_args()));print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
