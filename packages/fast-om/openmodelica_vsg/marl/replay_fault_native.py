"""Replay held M/D commands in the original nonlinear Modelica network."""
from __future__ import annotations
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .build_fault import ROOT,MODEL,OUT
from .fault_env import recovery_metrics, recovered,FaultConfig

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trajectory',type=Path,required=True)
    p.add_argument('--survival-only',action='store_true');p.add_argument('--task-horizon',type=float,default=20.);
    p.add_argument('--duration',type=float,default=.7); p.add_argument('--output',type=Path,required=True)
    args=p.parse_args(); work=args.output.resolve(); work.mkdir(parents=True,exist_ok=True)
    with np.load(args.trajectory) as archive: arrays={k:archive[k].copy() for k in archive.files}
    manifest=json.loads((OUT/'manifest.json').read_text()); ids=manifest['machine_ids']
    time=arrays['time']; stop=float(time[-1]); dt=float(time[0])
    # Each recorded parameter is held over [sample time-dt, sample time).
    table=np.column_stack([np.r_[0,time[:-1],stop],np.vstack([arrays['M'],arrays['M'][-1]]),np.vstack([arrays['D'],arrays['D'][-1]])])
    with (work/'commands.txt').open('w') as file:
        file.write(f'#1\ndouble commands({len(table)},21)\n'); np.savetxt(file,table,fmt='%.16g')
    controls=(MODEL/'Controls.mo').read_text()
    controls=re.sub(r'parameter Real M = [^;]+;', 'input Real M;',controls)
    controls=re.sub(r'parameter Real D = [^;]+;', 'input Real D;',controls)
    source=(MODEL/'Network.mo').read_text().replace('model Network\n','model Replay\n',1).replace('end Network;','end Replay;')
    source=source.replace('parameter Boolean enableFault = false;',f'parameter Boolean enableFault = {"true" if args.duration>0 else "false"};')
    source=source.replace('faultOff(unit="s") = 10.7',f'faultOff(unit="s") = {10+args.duration:.16g}')
    table_decl=f'''  Modelica.Blocks.Sources.CombiTimeTable commands(tableOnFile=true,tableName="commands",fileName="{work/'commands.txt'}",columns=2:21,smoothness=Modelica.Blocks.Types.Smoothness.ConstantSegments);
'''
    source=source.replace('  parameter Boolean enableFault',table_decl+'  parameter Boolean enableFault',1)
    for j,sid in enumerate(ids):
        pattern=rf'(Controls\.Original control_{sid}\([^;]+)'
        match=re.search(pattern,source); old=match.group(1)
        new=re.sub(r'\bM=[^,)]+',f'M=commands.y[{j+1}]',old)
        new=re.sub(r'\bD=[^,)]+',f'D=commands.y[{j+11}]',new)
        source=source.replace(old,new)
    (work/'Controls.mo').write_text(controls); (work/'Replay.mo').write_text(source)
    filter_pattern='time|control_.*\\.(omega|theta)|fault_2725\\.actualOpenTime.*'
    mos=f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG39 end VSG39;");
loadFile("{MODEL/'Components.mo'}");
loadFile("Controls.mo");
loadFile("Replay.mo");
simulate(VSG39.Replay,startTime=0,stopTime={stop:.16g},numberOfIntervals={round(stop/.001)},method="dassl",tolerance=1e-7,outputFormat="csv",variableFilter={json.dumps(filter_pattern)},simflags="-maxStepSize=0.0001");
getErrorString();
'''
    (work/'replay.mos').write_text(mos)
    run=subprocess.run(['omc','replay.mos'],cwd=work,capture_output=True,text=True)
    (work/'omc.log').write_text(run.stdout+run.stderr)
    path=work/'VSG39.Replay_res.csv'
    if run.returncode or not path.exists() or 'simulation finished successfully' not in run.stdout: raise RuntimeError(f'Native replay failed: {work}/omc.log')
    frame=pd.read_csv(path).drop_duplicates('time',keep='last')
    native_f=np.stack([frame[f'control_{sid}.omega']/(2*np.pi) for sid in ids],axis=1)
    native_theta=np.stack([frame[f'control_{sid}.theta'] for sid in ids],axis=1)
    if abs(frame.time.iloc[-1]-stop)>1e-7 or not np.isfinite(native_f).all() or not np.isfinite(native_theta).all(): raise ValueError('Incomplete native trajectory')
    final=frame.time.to_numpy()>=stop-2
    metrics=recovery_metrics(native_f[final],native_theta[final])
    slip=np.flatnonzero(np.ptp(native_theta-native_theta[0],axis=1)>=2*np.pi)
    interpolated=np.stack([np.interp(time,frame.time,native_f[:,i]) for i in range(10)],axis=1)
    rel_native=native_theta-native_theta[:,:1]
    interp_angle=np.stack([np.interp(time,frame.time,rel_native[:,i]) for i in range(10)],axis=1)
    result=dict(duration_s=args.duration,end_s=stop,metrics=metrics,success=bool(not len(slip) and stop>=args.task_horizon-1e-7 and (args.survival_only or recovered(metrics,FaultConfig()))),
                survival_only=args.survival_only,task_horizon_s=args.task_horizon,
                first_slip_s=float(frame.time.iloc[slip[0]]) if len(slip) else None,
                actual_open_s=[float(frame[f'fault_2725.actualOpenTime[{i}]'].iloc[-1]) for i in (1,2,3)],
                frequency_max_error_hz=float(np.abs(interpolated-arrays['frequency']).max()),
                relative_angle_max_error_deg=float(np.abs(interp_angle-(arrays['theta']-arrays['theta'][:,:1])).max()*180/np.pi),
                trajectory_sha256=hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
                source_sha256={n:hashlib.sha256((MODEL/n).read_bytes()).hexdigest() for n in ('Network.mo','Components.mo','Controls.mo')},
                native_csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                scope='Open-loop held-command replay; online closed-loop native evaluation and MATLAB/SPS parity unverified')
    (work/'comparison.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__':main()
