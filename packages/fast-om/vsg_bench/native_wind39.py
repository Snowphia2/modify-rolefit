"""Full RLC/SG/VSG/GFL native prototype, before EnvPool wind-map qualification."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace
import numpy as np
from .wind39 import Wind39Circuit
from .gfl_modelica import GFL_PLL_MODEL
from .native_mixed39 import model as mixed_model
from .mixed39_plant import Mixed39Plant
from .wind_probe_events import read_events,validate_events,split_events,power_schedule
from .native_sampling import read_native_csv
from .experiment import write_json,digest
from .provenance import save_provenance


def generate(circuit,wind_exit_s: float | None=None,wind_slot: int=2,events=()):
    c=circuit
    if type(wind_slot) is not int or not 1<=wind_slot<=8 or (wind_exit_s is not None and (not np.isfinite(wind_exit_s) or wind_exit_s<=0)):
        raise ValueError('Wind exit needs a declared1-to8 device and positive time')
    electrical,exit_times=split_events(events,wind_exit_s,wind_slot)
    schedule=power_schedule(c,events)
    plant=Mixed39Plant(electrical,initialization='declared_limits_prepared',circuit=c)
    source=mixed_model(plant)
    declarations=GFL_PLL_MODEL+'  Real windPower[8]; Real windReactive[8]; Real windFrequency[8];\n  Real windState[8,7]; Real windCurrentRms[8]; Real windCurrentPeak[8];\n'
    equations=[];current_base=np.sqrt(2/3)*c.base/c.vref;voltage_base=np.sqrt(2/3)*c.vref
    for slot,(bus,power,config) in enumerate(zip(c.wind_buses,c.wind_power_mva,c.wind_configs),1):
        angle=np.angle(c.v0[bus])-np.pi/2;peak_voltage=voltage_base*abs(c.v0[bus])
        declarations+=f'  WindCurrent wind{slot}(rated={config.rated_va:.17g},voltageBase={c.vref:.17g},startP={power.real*1e6:.17g},startQ={power.imag*1e6:.17g},startAngle={angle:.17g},startVoltage={peak_voltage:.17g},currentLimitPu={config.current_limit_pu:.17g},floorPu={config.voltage_floor_pu:.17g},powerTau={config.power_tau_s:.17g});\n'
        command=f'{power.real*1e6:.17g}'
        for device,on,off,delta,ramp in schedule:
            if int(device)!=slot-1:continue
            active=f'time>={on:.17g}'+(f' and time<{off:.17g}' if off>=0 else '')
            weight=f'min(1,max(0,(time-{on:.17g})/{ramp:.17g}))' if ramp else '1'
            command+=f'+(if {active} then {delta:.17g}*{weight} else 0)'
        equations.extend([f'  wind{slot}.pref={command};',f'  wind{slot}.available={power.real*1e6:.17g};',
            f'  wind{slot}.q={power.imag*1e6:.17g};',
            f'  wind{slot}.online='+ (f'time<{exit_times[slot-1]:.17g};' if exit_times[slot-1]>=0 else 'true;'),
            f'  windPower[{slot}]=wind{slot}.power;',f'  windReactive[{slot}]=wind{slot}.reactive;'])
        equations.append(f'  windFrequency[{slot}]=60+wind{slot}.deviation/(2*Modelica.Constants.pi);')
        for field,name in enumerate(('pstate','angle','integrator','vd','vq','id','iq'),1):
            equations.append(f'  windState[{slot},{field}]=wind{slot}.{name};')
        equations.extend([f'  windCurrentRms[{slot}]=sqrt(sum(wind{slot}.current[p]^2 for p in 1:3)/3);',
            f'  windCurrentPeak[{slot}]=max({{abs(wind{slot}.current[p]) for p in 1:3}});'])
        for phase in range(3):
            row=3*bus+phase+1
            equations.append(f'  wind{slot}.v[{phase+1}]={voltage_base:.17g}*x[{row}];')
            pattern=rf'(  [^\n]+\*der\(x\[{row}\]\)=[^;]+);'
            source,count=re.subn(pattern,lambda m:m[1]+f'+wind{slot}.current[{phase+1}]/{current_base:.17g};',source)
            if count!=1:raise ValueError('Wind bus descriptor row changed')
    source=source.replace('\nequation\n','\n'+declarations+'equation\n',1)
    source=source.replace('end Network;','\n'.join(equations)+'\nend Network;')
    return source


def run(output: Path,end_s: float=.2,wind_exit_s: float | None=None,events=(),tolerance: float=1e-9,native_max_step_s: float=.0001):
    if not np.isfinite(end_s) or end_s<=0 or abs(end_s/.001-round(end_s/.001))>1e-9 or (wind_exit_s is not None and wind_exit_s>=end_s):
        raise ValueError('Wind native prototype needs a complete finite horizon after exit')
    if not np.isfinite([tolerance,native_max_step_s]).all() or not (0<tolerance<=1e-5 and 0<native_max_step_s<=.0001):
        raise ValueError('Native wind tolerance and maximum step invalid')
    validate_events(events,end_s)
    c=Wind39Circuit();source=generate(c,wind_exit_s,events=events)
    output=output.resolve();output.mkdir(parents=True,exist_ok=False);save_provenance(output,c.case.source_sha256)
    write_json(output/'registration.json',dict(map=c.metadata(),horizon_s=end_s,wind_exit_s=wind_exit_s,native_tolerance=tolerance,native_max_step_s=native_max_step_s,events=[vars(e) for e in events],
        wind_device='W2',exit_semantics='stop_Norton_injection_keep_terminal_capacitor',
        wind_dynamic_model='SRF_PLL10Hz_voltage_LP5ms_current_filter2ms_power_filter100ms',
        native_model_sha256=__import__('hashlib').sha256(source.encode()).hexdigest(),envpool_integration_complete=False))
    work=output/'build';work.mkdir();(work/'Network.mo').write_text(source)
    (work/'build.mos').write_text(f'''loadModel(Modelica,{{"4.1.0"}});
loadString("package Mixed39Bench end Mixed39Bench;");loadFile("Network.mo");getErrorString();
buildModel(Mixed39Bench.Network,stopTime={end_s:.17g},numberOfIntervals={round(end_s/.001)},tolerance={tolerance:.17g},outputFormat="csv",variableFilter="time|frequency.*|theta.*|power.*|voltage.*|mechanicalPower.*|windPower.*|windReactive.*|windFrequency.*|windState.*|windCurrent.*|firstSlip|faultActive|fault.actualOpenTime.*");getErrorString();''')
    try:
        built=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(built.stdout+built.stderr);binary=work/'Mixed39Bench.Network'
        if built.returncode or not binary.exists() or 'Error:' in built.stdout+built.stderr:raise RuntimeError('Coupled wind39 native build failed')
        simulation=subprocess.run([str(binary),'-s=ida','-idaLS=klu',f'-maxStepSize={native_max_step_s:.17g}','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(simulation.stdout+simulation.stderr)
        if simulation.returncode:raise RuntimeError('Coupled wind39 native integration failed')
        alignment_events=tuple(events)+(() if wind_exit_s is None else (SimpleNamespace(on_s=wind_exit_s,off_s=None),))
        raw,alignment=read_native_csv(output/'native.csv',SimpleNamespace(events=alignment_events))
        if abs(raw['time'].iloc[-1]-end_s)>1e-8:raise ValueError('Wind39 native horizon incomplete')
        t=np.arange(round(end_s/.001)+1)*.001
        signals={name:np.stack([np.interp(t,raw['time'],raw[f'{name}[{index+1}]']) for index in range(count)],axis=-1)
            for name,count in [('frequency',10),('theta',10),('power',10),('voltage',39),('mechanicalPower',2),('windPower',8),('windReactive',8),
                ('windFrequency',8),('windCurrentRms',8),('windCurrentPeak',8)]}
        signals['fault_active']=raw['faultActive'].to_numpy()[np.clip(np.searchsorted(raw['time'].to_numpy(),t+1e-10,side='right')-1,0,len(raw)-1)]>.5
        fault=next((e for e in events if e.kind=='three_phase_ground_fault'),None)
        opened=[float(raw[f'fault.actualOpenTime[{i}]'].iloc[-1]) for i in range(1,4)] if fault else []
        signals['windState']=np.stack([np.stack([np.interp(t,raw['time'],raw[f'windState[{slot},{field}]'])
            for field in range(1,8)],axis=-1) for slot in range(1,9)],axis=1)
        if any(not np.isfinite(values).all() for values in signals.values()):raise FloatingPointError('Wind39 native signals nonfinite')
        np.savez_compressed(output/'signals.npz',time=t,**signals)
        _,exit_times=split_events(events,wind_exit_s)
        exit_zero=all(np.all(abs(signals['windPower'][t>=instant-1e-9,slot])<1e-6)
            and np.all(abs(signals['windReactive'][t>=instant-1e-9,slot])<1e-6)
            and np.all(abs(signals['windCurrentPeak'][t>=instant-1e-9,slot])<1e-9)
            for slot,instant in enumerate(exit_times) if instant>=0)
        steady_error=float(abs(signals['frequency']-60).max())
        report=dict(scope='coupled_native_prototype_not_EnvPool_or_formal_stability_qualification',
            integration_completed=True,native_tolerance=tolerance,native_max_step_s=native_max_step_s,no_event_steady_frequency_error_hz=steady_error if wind_exit_s is None and not events else None,actual_open_s=opened,events=[vars(e) for e in events],
            no_event_steady_gate_hz=.001,no_event_steady_gate_passed=(steady_error<.001 and float(raw['firstSlip'].iloc[-1])<0) if wind_exit_s is None and not events else None,
            wind2_zero_injection_after_exit=exit_zero,first_slip_s=float(raw['firstSlip'].iloc[-1]),
            horizon_s=end_s,envpool_integration_complete=False,event_alignment=alignment,
            model_sha256=digest(work/'Network.mo'))
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(error_type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end',type=float,default=.2);parser.add_argument('--wind-exit',type=float)
    parser.add_argument('--events',type=Path)
    parser.add_argument('--tolerance',type=float,default=1e-9);parser.add_argument('--native-max-step',type=float,default=.0001)
    args=parser.parse_args();result=run(args.output,args.end,args.wind_exit,read_events(args.events),args.tolerance,args.native_max_step);print(json.dumps(result,indent=2))
    if result['no_event_steady_gate_passed'] is False or not result['wind2_zero_injection_after_exit']:raise SystemExit(1)


if __name__=='__main__':main()
