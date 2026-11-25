"""Independent native and Python no-disturbance gate for original39 periodic initialization."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd
from .operating39 import ROOT,solve_periodic_point,read_circuit,PeriodicFaultPlant39
from .experiment import write_json


def native_source():
    point=solve_periodic_point();manifest,data,_,_=read_circuit()
    model=ROOT/'openmodelica_vsg/modelica/VSG39'
    source=(model/'Network.mo').read_text().replace('within VSG39;','within VSG39Periodic;')
    for j,machine in enumerate(manifest['machine_ids']):
        pattern=rf'(  Controls\.Original control_{machine}\()'
        replacement=rf'\g<1>thetaStart={point.theta[j]:.17g},deltaOmegaStart={point.delta_omega:.17g},'
        source,count=re.subn(pattern,replacement,source,count=1)
        if count!=1:raise ValueError('Original39 controller declaration changed')
    declarations=['  output Real benchFrequency[10];','  output Real benchTheta[10];','  output Real benchPower[10];']
    source=source.replace('\nequation\n','\n'+'\n'.join(declarations)+'\nequation\n',1)
    equations=[]
    for j,machine in enumerate(manifest['machine_ids'],1):
        equations.extend([f'  benchFrequency[{j}]=60+control_{machine}.deltaOmega/(2*Modelica.Constants.pi);',
            f'  benchTheta[{j}]=control_{machine}.theta;',f'  benchPower[{j}]=control_{machine}.Pmeas_W;'])
    initial=['initial equation']+[f'  {name}={value:.17g};' for name,value in zip(data['state_names'],point.state_phasor.imag,strict=True)]
    source=source.replace('end Network;','\n'.join(equations+initial)+'\nend Network;')
    return source,point


def probe(output: Path,end_s: float=2.,integration_s: float=.0001):
    if end_s<=0 or abs(end_s/.01-round(end_s/.01))>1e-9:raise ValueError('Probe horizon requires decision-clock alignment')
    output=output.resolve();output.mkdir(parents=True,exist_ok=False);work=output/'build';work.mkdir()
    source,point=native_source();write_json(output/'operating_point.json',point.metadata())
    model=ROOT/'openmodelica_vsg/modelica/VSG39'
    for name in ('Components.mo','Controls.mo'):
        (work/name).write_text((model/name).read_text().replace('within VSG39;','within VSG39Periodic;'))
    (work/'Network.mo').write_text(source)
    (work/'build.mos').write_text(f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG39Periodic end VSG39Periodic;");
loadFile("Components.mo");loadFile("Controls.mo");loadFile("Network.mo");
buildModel(VSG39Periodic.Network,stopTime={end_s:.17g},numberOfIntervals={round(end_s/.01)},tolerance=1e-8,outputFormat="csv",variableFilter="time|benchFrequency.*|benchTheta.*|benchPower.*");
getErrorString();''')
    try:
        build=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(build.stdout+build.stderr)
        binary=work/'VSG39Periodic.Network'
        if build.returncode or not binary.exists():raise RuntimeError('Periodic39 native build failed')
        run=subprocess.run([str(binary),'-s=ida','-idaLS=klu','-maxStepSize=0.0001',
            f'-stopTime={end_s:.17g}','-stepSize=0.01','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(run.stdout+run.stderr)
        if run.returncode:raise RuntimeError('Periodic39 native integration failed')
        raw=pd.read_csv(output/'native.csv');raw=raw.groupby('time',sort=True).last().reset_index()
        t=np.arange(round(end_s/.01)+1)*.01
        if abs(raw['time'].iloc[-1]-end_s)>1e-7:raise ValueError('Native39 horizon incomplete')
        native={key:np.stack([np.interp(t,raw['time'],raw[f'{label}[{j+1}]']) for j in range(10)],axis=-1)
            for key,label in [('frequency','benchFrequency'),('theta','benchTheta'),('power','benchPower')]}
        plant=PeriodicFaultPlant39(1,h=integration_s)
        signals=[plant.reset(durations=0)]
        m,d=plant.baseline_M[None],plant.baseline_D[None]
        for _ in range(round(end_s/.01)):signals.append(plant.step(m,d))
        fast={key:np.concatenate([row[key] for row in signals]) for key in ('frequency','theta','power')}
        np.savez_compressed(output/'native.npz',time=t,**native)
        np.savez_compressed(output/'fast.npz',time=t,**fast)
        errors=dict(frequency_hz=float(abs(native['frequency']-fast['frequency']).max()),
            relative_angle_deg=float(abs((native['theta']-native['theta'][:,:1])-(fast['theta']-fast['theta'][:,:1])).max()*180/np.pi),
            power_w=float(abs(native['power']-fast['power']).max()),
            native_frequency_drift_hz=float(abs(native['frequency']-point.frequency_hz).max()),
            fast_frequency_drift_hz=float(abs(fast['frequency']-point.frequency_hz).max()))
        passed=errors['frequency_hz']<.001 and errors['relative_angle_deg']<.1 and max(errors['native_frequency_drift_hz'],errors['fast_frequency_drift_hz'])<.001
        report=dict(passed=passed,horizon_s=end_s,integration_s=integration_s,errors=errors,operating_point=point.metadata(),
            scope='no_disturbance_periodic_initialization_original39_not_event_or_EnvPool_gate')
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end-s',type=float,default=2.);parser.add_argument('--integration-s',type=float,default=.0001)
    report=probe(**vars(parser.parse_args()));print(json.dumps(report,indent=2))
    if not report['passed']:raise SystemExit(1)


if __name__=='__main__':main()
