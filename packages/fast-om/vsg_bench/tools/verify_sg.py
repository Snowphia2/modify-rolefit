"""Independent Modelica verification of the classical SG/governor component."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
from vsg_bench.synchronous_machine import ClassicalGovernorConfig,advance,modelica
from vsg_bench.experiment import write_json


def verify(output: Path):
    output=output.resolve();output.mkdir(parents=True,exist_ok=False);work=output/'build';work.mkdir()
    config=ClassicalGovernorConfig();source=modelica(config)
    (work/'StepProbe.mo').write_text(source)
    write_json(output/'registration.json',dict(component=config.metadata(),horizon_s=5.,decision_s=.01,
        reference_power_w=500e6,step_electrical_power_w=100e6,event_s=1.,
        model_sha256=hashlib.sha256(source.encode()).hexdigest(),
        scope='standalone_rotor_governor_equations_not_mixed_electrical_network'))
    (work/'build.mos').write_text('''loadModel(Modelica, {"4.1.0"});
loadString("package SGGovernorBench end SGGovernorBench;");loadFile("StepProbe.mo");
buildModel(SGGovernorBench.StepProbe,stopTime=5,numberOfIntervals=500,tolerance=1e-10,outputFormat="csv",variableFilter="time|frequency|theta|deltaOmega|mechanicalPower");
getErrorString();''')
    try:
        result=subprocess.run(['omc','build.mos'],cwd=work,capture_output=True,text=True)
        (work/'build.log').write_text(result.stdout+result.stderr)
        binary=work/'SGGovernorBench.StepProbe'
        if result.returncode or not binary.exists():raise RuntimeError('Independent SG component build failed')
        result=subprocess.run([str(binary),'-s=ida','-maxStepSize=0.0001','-r='+str(output/'native.csv')],cwd=work,capture_output=True,text=True)
        (output/'native.log').write_text(result.stdout+result.stderr)
        if result.returncode:raise RuntimeError('Independent SG component integration failed')
        raw=pd.read_csv(output/'native.csv').groupby('time',sort=True).last().reset_index()
        t=np.arange(501)*.01
        if abs(raw['time'].iloc[-1]-5.)>1e-8:raise ValueError('Native SG probe did not reach its registered horizon')
        state=np.array([0.,0.,500e6]);history=[state.copy()]
        for start in t[:-1]:
            state=advance(state,config,600e6 if start>=1.-1e-9 else 500e6,500e6,.01)
            history.append(state.copy())
        python=np.stack(history);native=np.stack([np.interp(t,raw['time'],raw[key]) for key in ('theta','deltaOmega','mechanicalPower')],axis=-1)
        np.savez_compressed(output/'signals.npz',time=t,python=python,native=native)
        errors=dict(angle_rad=float(abs(python[:,0]-native[:,0]).max()),
            frequency_hz=float(abs(python[:,1]-native[:,1]).max()/(2*np.pi)),
            mechanical_power_w=float(abs(python[:,2]-native[:,2]).max()))
        report=dict(passed=errors['angle_rad']<1e-6 and errors['frequency_hz']<1e-6 and errors['mechanical_power_w']<1.,
            errors=errors,component=config.metadata(),scope='standalone_fixed_EMF_classical_SG_and_governor',
            exclusions=['coupled_grid_validation','excitation_and_PSS','arbitrary_device_order_reproduction'])
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    import json
    result=verify(**vars(parser.parse_args()));print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
