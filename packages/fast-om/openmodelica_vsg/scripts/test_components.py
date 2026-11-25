"""Local source extraction checks; does not claim SPS/OpenModelica parity."""
from __future__ import annotations

import json
import math
import sys
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_components import OUTPUT, extract  # noqa: E402


def close(actual: float, expected: float) -> None:
    assert math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-13), (actual, expected)


def main() -> None:
    data = extract()
    saved = json.loads(OUTPUT.read_text())
    assert data == saved, 'components.json needs regeneration'
    assert tuple(len(data[k]) for k in ('lines', 'loads', 'transformers', 'faults', 'source_branches')) == (34, 19, 13, 1, 30)
    assert len(data['unresolved']) == 1 and data['unresolved'][0]['field'] == 'SnubberCapacitance'
    rows = data['script_context']['line_rows']
    assert len(rows) == 46
    close(rows[0]['converted'][2], 0.0035*345**2/100)
    close(rows[0]['converted'][3], 0.0411*345**2/100/(120*math.pi))
    close(rows[0]['converted'][4], 0.6987/(345**2/100)/(120*math.pi))
    by_sid = {item['sid']: item for item in data['lines']}
    close(by_sid['1063']['resolved']['Resistances'][0], rows[0]['converted'][2]/10)
    close(by_sid['1069']['resolved']['Capacitances'][1], rows[14]['converted'][4]/5)
    close(by_sid['1067']['resolved']['Resistances'][0], rows[7]['converted'][2])
    assert all(x['raw']['LoadType'] == 'constant PQ' for x in data['loads'])
    assert all(x['raw']['Configuration'] == 'Y (grounded)' for x in data['loads'])
    assert sum(x['raw']['Winding1Connection'] == 'Delta (D1)' for x in data['transformers']) == 10
    assert sum(x['raw']['Winding1Connection'] == 'Y' for x in data['transformers']) == 3
    assert all(x['raw']['BranchType'] == 'RL' for x in data['source_branches'])
    assert data['faults'][0]['resolved']['SwitchTimes'] == [10.0, 10.7]
    model = (HERE.parent / 'modelica' / 'VSG39' / 'Components.mo').read_text()
    for name in ('MutualPiLine3', 'RLSourceBranch3', 'ParallelRLCLoad3',
                 'TwoWindingTransformer3', 'ThreePhaseGroundFault'):
        assert f'model {name}' in model and f'end {name};' in model
    assert 'model ConstantPQLoad3' not in model
    print('Extraction and source consistency checks passed.')


def run_omc_simulations() -> None:
    """Compile and run small circuits against the installed OMC/MSL."""
    import csv
    import shutil
    import subprocess

    if shutil.which('omc') is None:
        raise RuntimeError('omc is required for P1 component verification')
    component_file = (HERE.parent / 'modelica' / 'VSG39' / 'Components.mo').resolve()
    source = '''
model LoadPowerCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.ParallelRLCLoad3 load(Vll=1000, P=3000);
equation
  for k in 1:3 loop
    src.v[k] = sqrt(2.0/3.0)*1000*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    connect(src.p[k], load.p[k]);
  end for;
end LoadPowerCheck;
model LoadPowerCheckLow
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.ParallelRLCLoad3 load(Vll=1000, P=3000);
equation
  for k in 1:3 loop
    src.v[k] = sqrt(2.0/3.0)*800*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    connect(src.p[k], load.p[k]);
  end for;
end LoadPowerCheckLow;
model LinePositiveCheck
  VSG39.Components.ControlledVoltageSource3 src, sink;
  VSG39.Components.MutualPiLine3 line(R1=1,R0=3,L1=0.01,L0=0.03,C1=1e-6,C0=0.5e-6);
equation
  for k in 1:3 loop
    src.v[k] = 100*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    sink.v[k] = 0;
    connect(src.p[k],line.a[k]);
    connect(sink.p[k],line.b[k]);
  end for;
end LinePositiveCheck;
model LineZeroCheck
  VSG39.Components.ControlledVoltageSource3 src, sink;
  VSG39.Components.MutualPiLine3 line(R1=1,R0=3,L1=0.01,L0=0.03,C1=1e-6,C0=0.5e-6);
equation
  for k in 1:3 loop
    src.v[k] = 100*sin(2*Modelica.Constants.pi*60*time);
    sink.v[k] = 0;
    connect(src.p[k],line.a[k]);
    connect(sink.p[k],line.b[k]);
  end for;
end LineZeroCheck;
model FaultCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.ThreePhaseGroundFault fault(tOn=0.01,tOff=0.02);
equation
  for k in 1:3 loop
    src.v[k] = 10;
    connect(src.p[k],fault.p[k]);
  end for;
end FaultCheck;
model FaultUnbalancedCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.ThreePhaseGroundFault fault(tOn=0.01,tOff=0.02,Rf=0.5,Rg=2,Ropen=1);
equation
  src.v[1] = 10;
  src.v[2] = 0;
  src.v[3] = 0;
  for k in 1:3 loop
    connect(src.p[k],fault.p[k]);
  end for;
end FaultUnbalancedCheck;
model FaultZeroCrossCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.ThreePhaseGroundFault fault(tOn=0.01,tOff=0.023,Rf=0.5,Rg=0,Ropen=1e6,switchingSampleTime=1e-4);
equation
  for k in 1:3 loop
    src.v[k] = 10*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    connect(src.p[k],fault.p[k]);
  end for;
end FaultZeroCrossCheck;
model FaultCommandZeroCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.ThreePhaseGroundFault fault(tOn=0.01,tOff=0.02,Rf=0.5,Rg=0,Ropen=1e6,switchingSampleTime=1e-4);
equation
  src.v[1] = 0;
  src.v[2] = 10;
  src.v[3] = 10;
  for k in 1:3 loop
    connect(src.p[k],fault.p[k]);
  end for;
end FaultCommandZeroCheck;
model RLCheck
  VSG39.Components.ControlledVoltageSource3 src, sink;
  VSG39.Components.RLSourceBranch3 branch(R=1,L=0.1);
equation
  for k in 1:3 loop
    src.v[k] = 10;
    sink.v[k] = 0;
    connect(src.p[k],branch.p[k]);
    connect(sink.p[k],branch.n[k]);
  end for;
end RLCheck;
model TransformerLoadedCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.TwoWindingTransformer3 tr(Snom=1000e6,f=60,V1ll=22e3,V2ll=345e3,R1pu=0.003,X1pu=0,R2pu=0.003,X2pu=0.232,Rmpu=500,Xmpu=500);
  Modelica.Electrical.Analog.Basic.Resistor load[3](each R=345e3^2/100e6);
  Modelica.Electrical.Analog.Basic.Ground ground;
  Real Pinput, Psecondary, Pload;
equation
  for k in 1:3 loop
    src.v[k]=22e3/sqrt(3)*sqrt(2)*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    connect(src.p[k],tr.p1[k]);
    connect(tr.p2[k],load[k].p);
    connect(load[k].n,ground.p);
  end for;
  Pinput=sum(tr.p1[k].v*tr.p1[k].i for k in 1:3);
  Psecondary=sum(tr.p2[k].v*tr.p2[k].i for k in 1:3);
  Pload=sum(load[k].p.v*load[k].p.i for k in 1:3);
end TransformerLoadedCheck;
model TransformerOpenCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.TwoWindingTransformer3 tr(Snom=1000e6,f=60,V1ll=22e3,V2ll=345e3,R1pu=0.003,X1pu=0,R2pu=0.003,X2pu=0.232,Rmpu=500,Xmpu=500);
  Real Pinput, Psecondary;
equation
  for k in 1:3 loop
    src.v[k]=22e3/sqrt(3)*sqrt(2)*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    connect(src.p[k],tr.p1[k]);
  end for;
  Pinput=sum(tr.p1[k].v*tr.p1[k].i for k in 1:3);
  Psecondary=sum(tr.p2[k].v*tr.p2[k].i for k in 1:3);
end TransformerOpenCheck;
model TransformerZeroCheck
  VSG39.Components.ControlledVoltageSource3 primary, secondary;
  VSG39.Components.TwoWindingTransformer3 tr(Snom=1000e6,f=60,V1ll=22e3,V2ll=345e3,R1pu=0.003,X1pu=0,R2pu=0.003,X2pu=0.232,Rmpu=500,Xmpu=500);
equation
  for k in 1:3 loop
    primary.v[k]=0;
    secondary.v[k]=100*sin(2*Modelica.Constants.pi*60*time);
    connect(primary.p[k],tr.p1[k]);
    connect(secondary.p[k],tr.p2[k]);
  end for;
end TransformerZeroCheck;
model TransformerYYCheck
  VSG39.Components.ControlledVoltageSource3 src;
  VSG39.Components.TwoWindingTransformer3 tr(primaryDelta=false,secondaryGrounded=false,Snom=1000e6,f=60,V1ll=345e3,V2ll=230e3,R1pu=0.008,X1pu=0,R2pu=0.008,X2pu=0.435,Rmpu=500,Xmpu=500);
  Modelica.Electrical.Analog.Basic.Resistor load[3](each R=230e3^2/100e6);
  Modelica.Electrical.Analog.Basic.Ground ground;
  Real Pinput, Psecondary, Pload;
equation
  for k in 1:3 loop
    src.v[k]=345e3/sqrt(3)*sqrt(2)*sin(2*Modelica.Constants.pi*60*time-(k-1)*2*Modelica.Constants.pi/3);
    connect(src.p[k],tr.p1[k]);
    connect(tr.p2[k],load[k].p);
    connect(load[k].n,ground.p);
  end for;
  Pinput=sum(tr.p1[k].v*tr.p1[k].i for k in 1:3);
  Psecondary=sum(tr.p2[k].v*tr.p2[k].i for k in 1:3);
  Pload=sum(load[k].p.v*load[k].p.i for k in 1:3);
end TransformerYYCheck;
'''
    tmp_path = HERE.parent / 'build' / 'components'
    tmp_path.mkdir(parents=True, exist_ok=True)
    summary = {'status': 'completed', 'omc_version': subprocess.check_output(['omc', '--version'], text=True).strip(),
               'msl_version': '4.1.0', 'components_sha256': hashlib.sha256(component_file.read_bytes()).hexdigest(),
               'source_slx_sha256': json.loads(OUTPUT.read_text())['sources']['slx']['sha256'], 'tests': {}}
    for model in ('LoadPowerCheck', 'LoadPowerCheckLow', 'LinePositiveCheck', 'LineZeroCheck',
                  'FaultCheck', 'FaultUnbalancedCheck', 'FaultZeroCrossCheck', 'FaultCommandZeroCheck',
                  'RLCheck', 'TransformerLoadedCheck', 'TransformerOpenCheck',
                  'TransformerZeroCheck', 'TransformerYYCheck'):
        mos = tmp_path / f'{model}.mos'
        mos.write_text('\n'.join([
            'loadModel(Modelica, {"4.1.0"});',
            'loadString("package VSG39 end VSG39;");',
            f'loadFile({json.dumps(str(component_file))});',
            f'loadString({json.dumps(source)});',
            f'checkModel({model});',
            f'simulate({model}, stopTime={0.04 if model.startswith("Fault") else 0.2}, '
            f'numberOfIntervals={800 if model.startswith("Fault") else 4000}, '
            'tolerance=1e-8, outputFormat="csv");',
            'getErrorString();',
        ]))
        csv_path = tmp_path / f'{model}_res.csv'
        csv_path.unlink(missing_ok=True)
        run = subprocess.run(['omc', str(mos)], cwd=tmp_path, text=True,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
        (tmp_path / f'{model}.log').write_text(run.stdout)
        assert run.returncode == 0 and csv_path.exists(), f'{model}: {run.stdout[-3000:]}'
        with csv_path.open(newline='') as handle:
            records = [{key: float(value) for key, value in row.items()}
                       for row in csv.DictReader(handle)]
        measurement = {'csv': str(csv_path.relative_to(HERE.parent)),
                       'log': str((tmp_path / f'{model}.log').relative_to(HERE.parent)),
                       'samples': len(records)}
        if model.startswith('LoadPowerCheck'):
            final = [row for row in records if row['time'] >= 0.1]
            power = sum(sum(row[f'src.p[{k}].v']*row[f'load.p[{k}].i'] for k in range(1,4))
                        for row in final)/len(final)
            expected = 3000 if model == 'LoadPowerCheck' else 3000*0.8**2
            assert abs(power-expected) < 1.0, (model, power, expected)
            measurement.update({'mean_power_w': power, 'expected_power_w': expected})
        elif model.startswith('Line'):
            final = [row['line.iSeries[1]'] for row in records if row['time'] >= 0.15]
            rms = math.sqrt(sum(value*value for value in final)/len(final))
            R, L = (1, 0.01) if model == 'LinePositiveCheck' else (3, 0.03)
            expected = (100/math.sqrt(2))/math.hypot(R, 2*math.pi*60*L)
            assert abs(rms/expected-1) < 0.01, (model, rms, expected)
            measurement.update({'series_current_rms_a': rms, 'expected_rms_a': expected})
        elif model == 'FaultCheck':
            def at(t: float) -> float:
                row = min(records, key=lambda record: abs(record['time']-t))
                return row['fault.iFault[1]']
            off_g = 1/1e6
            on_g = 1/0.001 + off_g
            off_i = 10*off_g/(1+3*0.01*off_g)
            on_i = 10*on_g/(1+3*0.01*on_g)
            close(at(0.005), off_i)
            close(at(0.015), on_i)
            close(at(0.025), on_i)
            assert at(0.025) > 0 and records[-1]['fault.actualOpenTime[1]'] < 0
            measurement.update({'pre_current_a': at(0.005), 'fault_current_a': at(0.015),
                                'post_current_a': at(0.025)})
        elif model == 'FaultUnbalancedCheck':
            def at(t: float) -> dict[str, float]:
                return min(records, key=lambda record: abs(record['time']-t))
            for t, g in ((0.005, 1.0), (0.015, 3.0), (0.025, 3.0)):
                row = at(t)
                neutral = 2*g*10/(1+3*2*g)
                close(row['fault.vNeutral'], neutral)
                for phase, voltage in enumerate((10.0,0.0,0.0), 1):
                    close(row[f'fault.iFault[{phase}]'], g*(voltage-neutral))
                close(row['fault.vNeutral'], 2*sum(row[f'fault.iFault[{phase}]'] for phase in (1,2,3)))
            measurement.update({'off_neutral_v': at(0.005)['fault.vNeutral'],
                                'on_neutral_v': at(0.015)['fault.vNeutral'],
                                'off_phase_b_a': at(0.005)['fault.iFault[2]'],
                                'on_phase_b_a': at(0.015)['fault.iFault[2]']})
        elif model == 'FaultZeroCrossCheck':
            actual = [records[-1][f'fault.actualOpenTime[{k}]'] for k in (1,2,3)]
            expected = [0.025, 0.03055555555555556, 0.02777777777777778]
            for found, target in zip(actual, expected):
                assert target <= found <= target + 1.1e-4, (found, target)
            assert len(set(actual)) == 3
            assert all(records[-1][f'fault.iBreaker[{k}]'] == 0 for k in (1,2,3))
            measurement.update({'open_command_s': 0.023, 'actual_open_s': actual,
                                'ideal_zero_crossings_s': expected})
        elif model == 'FaultCommandZeroCheck':
            actual = [records[-1][f'fault.actualOpenTime[{k}]'] for k in (1,2,3)]
            assert abs(actual[0] - 0.02) < 1e-9, actual[0]
            assert actual[1:] == [-1.0, -1.0]
            measurement.update({'open_command_s': 0.02, 'actual_open_s': actual})
        elif model == 'RLCheck':
            row = min(records, key=lambda record: abs(record['time']-0.1))
            assert abs(row['branch.i[1]'] - 10*(1-math.exp(-1))) < 1e-4
            measurement.update({'current_at_0p1s_a': row['branch.i[1]'],
                                'expected_current_a': 10*(1-math.exp(-1))})
        else:
            final = [row for row in records if row['time'] >= 0.15]
            avg = lambda key: sum(row[key] for row in final)/len(final)
            if model in ('TransformerLoadedCheck', 'TransformerYYCheck'):
                assert 99e6 < avg('Pload') < 101e6
                assert abs(avg('Psecondary') + avg('Pload')) < 1e3
                assert avg('Pinput') > avg('Pload')
                measurement.update({'primary_power_w': avg('Pinput'),
                                    'secondary_power_w': avg('Psecondary'), 'load_power_w': avg('Pload')})
            elif model == 'TransformerOpenCheck':
                assert abs(avg('Psecondary')) < 1e-3
                voltage_rms = math.sqrt(sum(row['tr.p2[1].v']**2 for row in final)/len(final))
                assert abs(voltage_rms - 345e3/math.sqrt(3)) < 1e3
                omega = 2*math.pi*60
                def phase(key: str) -> float:
                    sine = sum(row[key]*math.sin(omega*row['time']) for row in final)
                    cosine = sum(row[key]*math.cos(omega*row['time']) for row in final)
                    return math.atan2(cosine, sine)
                angle = (phase('tr.p2[1].v')-phase('tr.p1[1].v')+math.pi)%(2*math.pi)-math.pi
                assert abs(angle-math.pi/6) < 0.02, angle
                measurement.update({'secondary_phase_a_rms_v': voltage_rms,
                                    'secondary_lead_deg': math.degrees(angle)})
            else:
                assert max(abs(row['tr.p1[1].i']) for row in final) < 1e-5
                assert max(abs(row['tr.p2[1].i']) for row in final) > 1
                measurement.update({'primary_terminal_peak_a': max(abs(row['tr.p1[1].i']) for row in final),
                                    'secondary_terminal_peak_a': max(abs(row['tr.p2[1].i']) for row in final)})
        summary['tests'][model] = measurement
        print(f'{model}: OMC simulation passed')
    report = HERE.parent / 'reports' / 'component_validation.json'
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(f'Wrote {report}')


if __name__ == '__main__':
    main()
    run_omc_simulations()
