"""Audit an original-parameter native fault run without a recovery success gate."""
from __future__ import annotations
import argparse
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import pandas as pd
from .build_fault import ROOT,MODEL,OUT
from .fault_env import recovery_metrics

def digest(path:Path)->str:return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--duration',type=float,required=True);p.add_argument('--stop',type=float,default=40.)
    args=p.parse_args();folder=args.folder
    build=ROOT/'build/network_F0_20_mask_corrected_20261009'
    prior=json.loads((build/'run.json').read_text());manifest=json.loads((OUT/'manifest.json').read_text())
    for name in ('Network.mo','Components.mo','Controls.mo'):
        if prior['file_sha256'][f'modelica/VSG39/{name}']!=digest(MODEL/name):raise ValueError('Native build source differs')
    variables={v.attrib['name']:v for v in ET.parse(build/'VSG39.FaultCase_init.xml').iter('ScalarVariable')}
    parameters={}
    for i,sid in enumerate(manifest['machine_ids']):
        for key,expected in [('M',manifest['baseline_M'][i]),('D',manifest['baseline_D'][i]),('Pset_W',manifest['pset_w'][i])]:
            name=f'control_{sid}.{key}';value=float(variables[name].find('Real').attrib['start'])
            if not np.isclose(value,expected,rtol=1e-12,atol=0):raise ValueError('Native M/D mismatch')
            parameters[name]=value
    log=(folder/'simulation.log').read_text()
    if 'simulation finished successfully' not in log:raise RuntimeError('Native simulation has not finished successfully')
    path=folder/'signals.csv';frame=pd.read_csv(path).drop_duplicates('time',keep='last')
    t=frame.time.to_numpy();ids=manifest['machine_ids']
    f=np.stack([frame[f'control_{sid}.omega'].to_numpy()/(2*np.pi) for sid in ids],axis=1)
    theta=np.stack([frame[f'control_{sid}.theta'].to_numpy() for sid in ids],axis=1)
    if abs(t[0])>1e-8 or abs(t[-1]-args.stop)>1e-7 or not np.isfinite(f).all() or not np.isfinite(theta).all() or np.any(np.diff(t)<=0):raise ValueError('Incomplete native output')
    slip=np.flatnonzero(np.ptp(theta-theta[0],axis=1)>=2*np.pi)
    opening=[float(frame[f'fault_2725.actualOpenTime[{k}]'].iloc[-1]) for k in (1,2,3)]
    if not all(10+args.duration<=time<10+args.duration+.05 for time in opening):raise ValueError('Unexpected fault opening times')
    windows={str(end):recovery_metrics(f[(t>=end-2)&(t<=end)],theta[(t>=end-2)&(t<=end)]) for end in (20.,30.,40.) if t[-1]>=end-1e-7}
    command_path=folder/'command.json'
    command=json.loads(command_path.read_text()) if command_path.exists() else None
    result=dict(status='completed',duration_s=args.duration,fault_on_s=10.,fault_off_command_s=10+args.duration,
                end_s=float(t[-1]),first_slip_s=float(t[slip[0]]) if len(slip) else None,actual_open_s=opening,
                physical_survival=bool(not len(slip)),diagnostic_windows=windows,
                source_sha256={name:digest(MODEL/name) for name in ('Network.mo','Components.mo','Controls.mo')},
                native_executable_sha256=digest(build/'VSG39.FaultCase'),init_xml_sha256=digest(build/'VSG39.FaultCase_init.xml'),
                csv_sha256=digest(path),compiled_parameters=parameters,
                command_overrides=command['effective_parameter_override'] if command else {'faultOff':10+args.duration},
                command=command,
                solver='dassl',tolerance=prior['tolerance'],max_step_s=.0001,
                scope='Original fixed-parameter native Modelica; MATLAB numerical parity unverified; windows are diagnostics, not reward gates')
    np.savez_compressed(folder/'observations.npz',time=t,frequency=f,theta=theta)
    (folder/'analysis.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
