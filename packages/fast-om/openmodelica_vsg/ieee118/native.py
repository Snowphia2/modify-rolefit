"""Independent OpenModelica execution of the normalized three-phase circuit."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .network import BASE, OMEGA, PHASES, ROOT, VREF, Circuit, dump


def generate(circuit: Circuit) -> str:
    c = circuit; k = c.k.tocsr(); b = c.b.tocsr()
    literal = lambda value: format(float(value), '.17g')
    vector = lambda values: '{'+','.join(map(literal, values))+'}'
    out = ['within VSG118;', 'model Network',
           '  parameter Boolean enableFault=true;', '  parameter Real faultOn=10;',
           '  parameter Real faultDuration=0.5;',
           f'  parameter Real M[{c.ng}]={vector(c.baseline_M)};',
           f'  parameter Real D[{c.ng}]={vector(c.baseline_D)};',
           f'  Real x[{c.nx}](start={vector(c.initial.imag)}, each fixed=true);',
           f'  Real theta[{c.ng}](start={vector(np.angle(c.emf))}, each fixed=true);',
           f'  Real deltaOmega[{c.ng}](each start=0,each fixed=true);',
           f'  output Real frequency[{c.ng}];', f'  output Real power[{c.ng}];',
           f'  Real u[{c.ng*3}];',
           f'  Components.ControlledVoltageSource3 faultTerminal[{len(c.fault_buses)}];']
    for j in range(len(c.fault_buses)):
        out.append(f'  Components.ThreePhaseGroundFault fault{j+1}(tOn=if enableFault then faultOn else 1e9,tOff=if enableFault then faultOn+faultDuration else 1e9+1);')
    out.append('equation')
    for j, bus in enumerate(c.gen_buses):
        for phase in range(3):
            out.append(f'  u[{3*j+phase+1}]={literal(abs(c.emf[j]))}*sin(theta[{j+1}]+({literal(PHASES[phase])}));')
        products = '+'.join(f'x[{3*bus+p+1}]*x[{3*c.gen_index[j]+p+1}]' for p in range(3))
        out.extend([f'  power[{j+1}]={literal(2*BASE/3)}*({products});',
                    f'  M[{j+1}]*der(deltaOmega[{j+1}])=({literal(c.pset_w[j])}-power[{j+1}])/1e9-D[{j+1}]*deltaOmega[{j+1}];',
                    f'  der(theta[{j+1}])={literal(OMEGA)}+deltaOmega[{j+1}];',
                    f'  frequency[{j+1}]=60+deltaOmega[{j+1}]/{literal(2*np.pi)};'])
    fault_rows = {}
    for j, bus in enumerate(c.fault_buses):
        for p in range(3):
            row = (bus-1)*3+p
            out.append(f'  connect(fault{j+1}.p[{p+1}],faultTerminal[{j+1}].p[{p+1}]);')
            out.append(f'  faultTerminal[{j+1}].v[{p+1}]={literal(np.sqrt(2/3)*VREF)}*x[{row+1}];')
            fault_rows[row] = f'-fault{j+1}.p[{p+1}].i/{literal(np.sqrt(2/3)*BASE/VREF)}'
    for row in range(c.nx):
        terms = [f'({literal(value)})*x[{col+1}]' for col, value in zip(k.indices[k.indptr[row]:k.indptr[row+1]], k.data[k.indptr[row]:k.indptr[row+1]])]
        terms.extend(f'({literal(value)})*u[{col+1}]' for col, value in zip(b.indices[b.indptr[row]:b.indptr[row+1]], b.data[b.indptr[row]:b.indptr[row+1]]))
        out.append(f'  {literal(c.e[row])}*der(x[{row+1}])='+('+'.join(terms) or '0')+fault_rows.get(row, '')+';')
    out.extend(['end Network;', ''])
    return '\n'.join(out)


def build(fault_buses=(69,)) -> Path:
    c = Circuit(tuple(fault_buses)); model = ROOT/'modelica'; model.mkdir(exist_ok=True)
    # The component copy is independent after initial creation.
    component_path = model/'Components.mo'
    components = component_path.read_text() if component_path.exists() else (ROOT.parent/'modelica/VSG39/Components.mo').read_text().replace('within VSG39;', 'within VSG118;')
    (model/'Components.mo').write_text(components)
    (model/'package.mo').write_text('within;\npackage VSG118 end VSG118;\n')
    (model/'package.order').write_text('Components\nNetwork\n')
    (model/'Network.mo').write_text(generate(c))
    dump(ROOT/'data/model_manifest.json', c.manifest())
    work = ROOT/'build/native'; work.mkdir(parents=True, exist_ok=True)
    script = f'''loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG118 end VSG118;");
loadFile("{model/'Components.mo'}");
loadFile("{model/'Network.mo'}");
getErrorString();
buildModel(VSG118.Network,stopTime=30,numberOfIntervals=3000,tolerance=1e-8,outputFormat="csv",variableFilter="time|frequency.*|theta.*|power.*|fault.*actualOpenTime.*");
getErrorString();
'''
    (work/'build.mos').write_text(script)
    result = subprocess.run(['omc', 'build.mos'], cwd=work, capture_output=True, text=True)
    (work/'build.log').write_text(result.stdout+result.stderr)
    binary = work/'VSG118.Network'
    if result.returncode or not binary.exists(): raise RuntimeError(f'Native model build failed: {work}/build.log')
    dump(work/'source_hashes.json', {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in model.glob('*.mo')})
    return binary


def simulate(duration: float, output: Path, horizon: float = 30.) -> Path:
    binary = ROOT/'build/native/VSG118.Network'
    if not binary.exists(): raise RuntimeError('Build the independent native model first')
    output.mkdir(parents=True, exist_ok=True); path = output/'native.csv'
    current = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'modelica').glob('*.mo')}
    compiled = json.loads((binary.parent/'source_hashes.json').read_text())
    if current != compiled: raise RuntimeError('Native binary sources differ; rebuild before simulation')
    dump(output/'request.json',dict(duration_s=duration,horizon_s=horizon,solver='ida_klu',source_hashes=current))
    result = subprocess.run([str(binary), '-override='+f'enableFault={str(duration>0).lower()},faultDuration={duration}',
                             f'-stopTime={horizon}', '-stepSize=0.01', '-r='+str(path.resolve()), '-s=ida', '-idaLS=klu', '-lv=LOG_STATS'],
                            cwd=binary.parent, capture_output=True, text=True)
    (output/'native.log').write_text(result.stdout+result.stderr)
    if result.returncode or not path.exists(): raise RuntimeError(f'Native simulation failed: {output}/native.log')
    data = pd.read_csv(path)
    if abs(data['time'].iloc[-1]-horizon) > 1e-5: raise RuntimeError('Native horizon did not match')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--fault-buses', type=int, nargs='+', default=[69])
    parser.add_argument('--build', action='store_true'); parser.add_argument('--duration', type=float, default=.5)
    parser.add_argument('--horizon', type=float, default=30.)
    parser.add_argument('--output', type=Path, default=ROOT/'results/native_check')
    args = parser.parse_args()
    if args.build: print(build(args.fault_buses), flush=True)
    print(simulate(args.duration, args.output, args.horizon), flush=True)
