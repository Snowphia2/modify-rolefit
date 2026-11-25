"""Independent Modelica/C++ GFL component probe; no coupled-grid claim."""
from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace
import numpy as np
from .gfl_current import GFLCurrentConfig,NativeGFLCurrent
from .native_sampling import read_native_csv
from .experiment import write_json,digest
from .provenance import save_provenance


def inputs(time: float,config):
    t=round(float(time),12)
    ratio=.05 if .05<=t<.12 else 0. if .12<=t<.13 else 1.
    voltage=np.sqrt(2/3)*config.voltage_ll_rms_v*ratio*np.cos(120*np.pi*t+np.array([0.,-2*np.pi/3,2*np.pi/3]))
    pref=40e6 if .1<=t<.2 else 80e6
    available=30e6 if .15<=t<.25 else 100e6
    q=120e6 if t<.03 else 40e6
    online=not .3<=t<.35
    return voltage,pref,q,available,online


def model(config):
    return f'''model GFLProbe
  parameter Real rated={config.rated_va:.17g};
  parameter Real voltageBase={config.voltage_ll_rms_v:.17g};
  parameter Real floor=sqrt(2.0/3.0)*voltageBase*{config.voltage_floor_pu:.17g};
  parameter Real imax=sqrt(2.0/3.0)*{config.current_limit_pu:.17g}*rated/voltageBase;
  output Real pstate(start=80000000,fixed=true);
  output Real current[3]; output Real power; output Real reactive;
  output Boolean capacityLimited; output Boolean currentLimited; output Boolean regularized;
  Real v[3]; Real pref; Real available; Real q; Real ratio;
  Real va; Real vb; Real magnitude; Real requestedP; Real requestedS; Real capacityScale;
  Real denominator; Real ia; Real ib; Real requestedI; Real currentScale;
  Boolean online;
equation
  ratio=if time>=0.05 and time<0.12 then 0.05 else if time>=0.12 and time<0.13 then 0 else 1;
  pref=if time>=0.1 and time<0.2 then 40000000 else 80000000;
  available=if time>=0.15 and time<0.25 then 30000000 else 100000000;
  q=if time<0.03 then 120000000 else 40000000;
  online=not (time>=0.3 and time<0.35);
  der(pstate)=(min(rated,min(max(pref,0),max(available,0)))-pstate)/{config.power_tau_s:.17g};
  v[1]=sqrt(2.0/3.0)*voltageBase*ratio*cos(120*Modelica.Constants.pi*time);
  v[2]=sqrt(2.0/3.0)*voltageBase*ratio*cos(120*Modelica.Constants.pi*time-2*Modelica.Constants.pi/3);
  v[3]=sqrt(2.0/3.0)*voltageBase*ratio*cos(120*Modelica.Constants.pi*time+2*Modelica.Constants.pi/3);
  va=(2*v[1]-v[2]-v[3])/3; vb=(v[2]-v[3])/sqrt(3.0);
  magnitude=sqrt(va^2+vb^2); requestedP=min(max(pstate,0),max(available,0));
  requestedS=sqrt(requestedP^2+q^2);
  capacityLimited=requestedS>rated;
  capacityScale=if requestedS>rated then rated/requestedS else 1;
  denominator=max(magnitude^2,floor^2);
  ia=(2.0/3.0)*capacityScale*(requestedP*va+q*vb)/denominator;
  ib=(2.0/3.0)*capacityScale*(requestedP*vb-q*va)/denominator;
  requestedI=sqrt(ia^2+ib^2); currentLimited=requestedI>imax;
  currentScale=if not online then 0 else if requestedI>imax then imax/requestedI else 1;
  current[1]=currentScale*ia;
  current[2]=currentScale*(-ia/2+sqrt(3.0)*ib/2);
  current[3]=currentScale*(-ia/2-sqrt(3.0)*ib/2);
  power=sum(v[i]*current[i] for i in 1:3);
  reactive=1.5*currentScale*(vb*ia-va*ib);
  regularized=magnitude<floor;
end GFLProbe;
'''


def run(output: Path,config=GFLCurrentConfig()):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,'GFL_component_probe_not_grid_scenario')
    source=model(config);(output/'GFLProbe.mo').write_text(source)
    write_json(output/'registration.json',dict(config=config.metadata(),horizon_s=.4,decision_s=.001,
        electrical_inputs='declared_P_Q_availability_voltage_sag_zero_voltage_enable_profile',
        scope='independent_component_only_not_network_or_wind_map'))
    (output/'build.mos').write_text('''loadModel(Modelica,{"4.1.0"});loadFile("GFLProbe.mo");
buildModel(GFLProbe,stopTime=0.4,numberOfIntervals=400,tolerance=1e-10,outputFormat="csv",variableFilter="time|pstate|current.*|power|reactive|capacityLimited|currentLimited|regularized");getErrorString();''')
    built=subprocess.run(['omc','build.mos'],cwd=output,capture_output=True,text=True)
    (output/'build.log').write_text(built.stdout+built.stderr)
    if built.returncode or not (output/'GFLProbe').exists() or 'Error:' in built.stdout+built.stderr:
        raise RuntimeError('Independent GFL Modelica component build failed')
    executed=subprocess.run([str(output/'GFLProbe'),'-s=ida','-maxStepSize=.0001','-r='+str(output/'native.csv')],cwd=output,capture_output=True,text=True)
    (output/'native.log').write_text(executed.stdout+executed.stderr)
    if executed.returncode:raise RuntimeError('Independent GFL component simulation failed')
    events=tuple(SimpleNamespace(on_s=t,off_s=None) for t in (.03,.05,.1,.12,.13,.15,.2,.25,.3,.35))
    raw,alignment=read_native_csv(output/'native.csv',SimpleNamespace(events=events))
    if abs(raw['time'].iloc[-1]-.4)>1e-8:raise ValueError('GFL component horizon incomplete')
    kernel=NativeGFLCurrent(config);t=np.arange(401)*.001;state=np.array([80e6]);records=[]
    for index,time in enumerate(t):
        v,pref,q,available,online=inputs(time,config)
        result=kernel.injection(v[None],state,q,available,online)
        records.append([state[0],*result['current_abc_a'][0],result['power_w'][0],result['reactive_var'][0]])
        if index<len(t)-1:state=kernel.advance_power(state,pref,available,.001)
    cpp=np.asarray(records)
    labels=['pstate','current[1]','current[2]','current[3]','power','reactive']
    native=np.stack([np.interp(t,raw['time'],raw[label]) for label in labels],axis=-1)
    np.savez_compressed(output/'signals.npz',time=t,cpp=cpp,native=native,labels=labels)
    error=abs(native-cpp).max(axis=0)
    report=dict(scope='GFL_component_no_coupled_network',passed=bool(error[0]<10 and max(error[1:4])<.01 and max(error[4:])<100),
        max_power_state_error_w=float(error[0]),max_current_error_a=float(max(error[1:4])),
        max_injected_power_error_w=float(error[4]),max_reactive_error_var=float(error[5]),
        gates=dict(power_state_w=10,current_a=.01,injected_power_w=100,reactive_var=100),
        native_source_sha256=digest(output/'GFLProbe.mo'),kernel=kernel.runtime_manifest,
        event_alignment=alignment,coupled_grid_qualification=False,envpool_integration_complete=False)
    write_json(output/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    result=run(parser.parse_args().output);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
