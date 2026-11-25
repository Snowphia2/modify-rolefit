"""Independent original39 Modelica reference with common qualification outputs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from .controllers import FixedController
from .native_events39 import model_source
from .operating39 import ROOT,read_circuit
from .native_sampling import read_native_csv
from .metrics import Trace,score
from .termination import terminate_trace,censor_contacts
from .provenance import save_provenance
from .experiment import write_json
from .specs import ScenarioSpec


def generate_reference(spec: ScenarioSpec,controller=FixedController()):
    source,point=model_source(spec);manifest,_,_,_=read_circuit()
    # Validate factors without substituting a different operating point.
    controller.parameters(np.ones((10,2)),1)
    declarations=['  output Real voltage[39];','  output Real sourceCurrentRms[10];',
        '  output Real sourceCurrentPeak[10];','  output Real faultActive;',
        '  discrete Real firstSlip(start=-1,fixed=true);','  Real displacement[10];']
    equations=[]
    for j,machine in enumerate(manifest['machine_ids']):
        for field,factor in [('M',controller.m_factor),('D',controller.d_factor)]:
            pattern=rf'(Controls\.Original control_{machine}\([^;]*?\b{field}=)([0-9.eE+-]+)'
            source,count=re.subn(pattern,lambda m:m[1]+format(float(m[2])*factor,'.17g'),source)
            if count!=1:raise ValueError('Original39 controller binding changed')
        currents=[f'branch_{machine}.i[{p}]' for p in range(1,4)]
        equations.extend([f'  sourceCurrentRms[{j+1}]=sqrt(('+ '+'.join(f'{v}^2' for v in currents)+')/3);',
            f'  sourceCurrentPeak[{j+1}]=max({{'+','.join(f'abs({v})' for v in currents)+'});',
            f'  displacement[{j+1}]=benchTheta[{j+1}]-{point.theta[j]:.17g};'])
    for bus in range(39):
        nodes=np.asarray(manifest['voltage_node_indices'][3*bus:3*bus+3])+1
        differences='+'.join(f'(node[{nodes[p]}].v-node[{nodes[(p+1)%3]}].v)^2' for p in range(3))
        equations.append(f'  voltage[{bus+1}]=sqrt(({differences})/3);')
    equations.extend(['  faultActive=if fault_2725.closed[1] or fault_2725.closed[2] or fault_2725.closed[3] then 1 else 0;',
        '  when max(displacement)-min(displacement)>=2*Modelica.Constants.pi then firstSlip=if pre(firstSlip)<0 then time else pre(firstSlip); end when;'])
    source=source.replace('\nequation\n','\n'+'\n'.join(declarations)+'\nequation\n',1)
    source=source.replace('\ninitial equation\n','\n'+'\n'.join(equations)+'\ninitial equation\n',1)
    return source,point


def score_reference(spec: ScenarioSpec,output: Path,raw,source: str,controller=FixedController(),alignment=()):
    times=raw['time'].to_numpy()
    if times[0]>1e-8 or abs(times[-1]-spec.task.end_s)>1e-7:
        raise ValueError('Original39 native horizon incomplete')
    t=np.arange(round(spec.task.end_s/spec.decision_s)+1)*spec.decision_s
    arrays={key:np.stack([np.interp(t,times,raw[f'{label}[{j+1}]']) for j in range(count)],axis=-1)
        for key,label,count in [('frequency','benchFrequency',10),('theta','benchTheta',10),('power','benchPower',10),
            ('voltage','voltage',39),('source_current_rms_a','sourceCurrentRms',10),('source_current_peak_a','sourceCurrentPeak',10)]}
    positions=np.clip(np.searchsorted(times,t+1e-10,side='right')-1,0,len(raw)-1)
    arrays['fault_active']=raw['faultActive'].to_numpy()[positions]>.5
    active=np.ones(arrays['frequency'].shape,bool)
    tr=Trace(t,arrays['frequency'],arrays['theta'],arrays['power'],voltage_v=arrays['voltage'],
        current_rms_a=arrays['source_current_rms_a'],fault_active=arrays['fault_active'],active_agents=active)
    slip=float(raw['firstSlip'].iloc[-1])
    np.savez_compressed(output/'full_horizon_signals.npz',time=t,active_agents=active,**arrays)
    tr,termination=terminate_trace(tr,spec.task,slip if slip>=0 else None)
    count=len(tr.time)
    np.savez_compressed(output/'signals.npz',time=tr.time,active_agents=active[:count],**{k:v[:count] for k,v in arrays.items()})
    fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
    opened=[float(raw[f'fault_2725.actualOpenTime[{p}]'].iloc[-1]) for p in range(1,4)] if fault else []
    opened=censor_contacts(opened,float(tr.time[-1]));cleared=not fault or min(opened)>=0
    start=max(opened) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events),default=0.)
    before=start>=tr.time[-1]
    if before:start=float(tr.time[0])
    result=score(tr,spec.task,start_s=start,cleared=cleared,first_slip_s=termination['first_slip_s'])
    result.update(scenario_id=spec.scenario_id,scenario_sha256=spec.digest,controller=vars(controller),
        backend='OpenModelica_original39_IDA_KLU_100us_maxstep',n_agents=10,n_monitored_sources=10,
        native_open_s=opened,termination_report=termination,failed_before_metric_event=bool(before),
        model_sha256=hashlib.sha256(source.encode()).hexdigest(),event_time_alignment=list(alignment),
        sampling='right_limit_event_groups_with_1e-8s_root_time_tolerance')
    write_json(output/'scenario.json',spec.to_dict());write_json(output/'result.json',result)
    return result


def run_native(spec: ScenarioSpec,output: Path,controller=FixedController()):
    source,point=generate_reference(spec,controller)
    output=output.resolve();output.mkdir(parents=True,exist_ok=False);save_provenance(output,spec.digest)
    work=output/'build';work.mkdir();(work/'Network.mo').write_text(source)
    write_json(output/'map_manifest.json',point.metadata())
    for name in ('Components.mo','Controls.mo'):
        body=(ROOT/'openmodelica_vsg/modelica/VSG39'/name).read_text().replace('within VSG39;','within VSG39Periodic;')
        if name=='Controls.mo':body=body.replace('parameter Real Pset_W(unit="W") = 100e6','input Real Pset_W(unit="W") = 100e6')
        (work/name).write_text(body)
    (work/'build.mos').write_text(f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG39Periodic end VSG39Periodic;");
loadFile("Components.mo");loadFile("Controls.mo");loadFile("Network.mo");getErrorString();
buildModel(VSG39Periodic.Network,stopTime={spec.task.end_s:.17g},numberOfIntervals={round(spec.task.end_s/spec.decision_s)},tolerance=1e-10,outputFormat="csv",variableFilter="time|benchFrequency.*|benchTheta.*|benchPower.*|voltage.*|sourceCurrent.*|faultActive|firstSlip|fault_2725.actualOpenTime.*");getErrorString();''')
    try:
        built=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(built.stdout+built.stderr);binary=work/'VSG39Periodic.Network'
        if built.returncode or not binary.exists() or 'Error:' in built.stdout+built.stderr:
            raise RuntimeError('Original39 native qualification build failed')
        executed=subprocess.run([str(binary),'-s=ida','-idaLS=klu','-maxStepSize=0.0001',
            f'-stopTime={spec.task.end_s:.17g}',f'-stepSize={spec.decision_s:.17g}','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(executed.stdout+executed.stderr)
        if executed.returncode:raise RuntimeError('Original39 native qualification integration failed')
        raw,alignment=read_native_csv(output/'native.csv',spec)
        return score_reference(spec,output,raw,source,controller,alignment)
    except BaseException as error:
        write_json(output/'invalid.json',dict(error_type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('scenario',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--m-factor',type=float,default=1.);parser.add_argument('--d-factor',type=float,default=1.)
    args=parser.parse_args();print(json.dumps(run_native(ScenarioSpec.read(args.scenario),args.output,FixedController(args.m_factor,args.d_factor)),indent=2))


if __name__=='__main__':main()
