"""Original39 full-state matrix export for explicit nominal constant-Z load changes.

The added conductance is calibrated to the solved original operating voltage.
State names must match the inherited network; no reduced swing-only substitute.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np
from openmodelica_vsg.marl.build_linear import make_wrapper,parse_linearized
from .operating39 import ROOT,read_circuit,solve_periodic_point
from .experiment import write_json


def generate(loads: dict[int,float],mask: int=0):
    if not loads or mask not in range(8) or any(type(b) is not int or b not in range(1,40)
        or not np.isfinite(mw) or mw==0 for b,mw in loads.items()):
        raise ValueError('Load exporter requires nonzero signed nominal MW at existing39 buses')
    manifest,data,_,_=read_circuit();point=solve_periodic_point()
    source,_=make_wrapper(0,'pre')
    source=source.replace('within VSG39;','within VSG39LoadBench;').replace('NetworkLinearF0Pre','Network')
    fault=re.search(r'  Components.ThreePhaseGroundFault fault_2725\([^;]+;',source)
    if fault is None:raise ValueError('Original39 fault declaration changed')
    conductances=','.join(str(1e-6+(1000 if mask&(1<<p) else 0)) for p in range(3))
    static='''  model StaticFault
    Modelica.Electrical.Analog.Interfaces.Pin p[3];
    parameter Real g[3];
    Real neutral;
  equation
    neutral=0.01*sum(g[k]*p[k].v for k in 1:3)/(1+0.01*sum(g));
    for k in 1:3 loop p[k].i=g[k]*(p[k].v-neutral); end for;
  end StaticFault;
'''
    source=source.replace(fault.group(0),static+f'  StaticFault fault_2725(g={{{conductances}}});')
    declaration='''  model NominalLoad3
    parameter Real G;
    Modelica.Electrical.Analog.Interfaces.Pin p[3];
  equation
    for k in 1:3 loop p[k].i=G*p[k].v; end for;
  end NominalLoad3;
'''
    connections=[];metadata=[]
    for bus,mw in sorted(loads.items()):
        node_indices=np.array(manifest['voltage_node_indices'][3*(bus-1):3*bus],int)
        names=data['output_names'].tolist()
        output_indices=[names.index(f'nodeVoltage[{i+1}]') for i in node_indices]
        v=point.output_phasor[output_indices]
        vll=float(np.sqrt(np.sum(abs(v-np.roll(v,-1))**2)/6))
        if not np.isfinite(vll) or vll<=1:raise ValueError('Nominal load operating voltage invalid')
        g=mw*1e6/vll**2
        reduction=None
        if mw<0:
            from .load39_reduction import reduction_fraction
            fraction,rows=reduction_fraction(bus,mw,vll)
            for row in rows:
                pattern=rf'(Components\.ParallelRLCLoad3 {row["name"]}\([^;]*?\bP\s*=\s*)[0-9.eE+-]+'
                source,count=re.subn(pattern,lambda m:m[1]+format(row['p_w']*fraction,'.17g'),source)
                if count!=1:raise ValueError('Original resistive load declaration changed')
            reduction=dict(retained_fraction=fraction,load_components=[row['name'] for row in rows],
                implementation='reduce_existing_passive_resistive_demand')
        else:
            declaration+=f'  NominalLoad3 benchLoad{bus}(G={g:.17g});\n'
            for phase,node in enumerate(node_indices,1):connections.append(f'  connect(node[{node+1}],benchLoad{bus}.p[{phase}]);')
        metadata.append(dict(bus=bus,nominal_delta_mw=mw,reference_line_voltage_rms_v=vll,
            added_phase_conductance_s=g,phase_node_indices_one_based=(node_indices+1).tolist(),
            semantics='constant_Z_nominal_MW_at_periodic_initial_voltage'))
        if reduction is not None:metadata[-1]['reduction']=reduction
    source=source.replace('\nequation\n','\n'+declaration+'equation\n',1)
    source=source.replace('end Network;','\n'.join(connections)+'\nend Network;')
    return source,metadata,data


def export(loads: dict[int,float],output: Path,mask: int=0):
    source,metadata,reference=generate(loads,mask)
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    work=output/'build';work.mkdir();model=ROOT/'openmodelica_vsg/modelica/VSG39'
    (work/'Components.mo').write_text((model/'Components.mo').read_text().replace('within VSG39;','within VSG39LoadBench;'))
    (work/'Network.mo').write_text(source)
    (work/'export.mos').write_text('''setCommandLineOptions("--maxSizeLinearization=2000");
loadModel(Modelica, {"4.1.0"});
loadString("package VSG39LoadBench end VSG39LoadBench;");
loadFile("Components.mo");loadFile("Network.mo");
linearize(VSG39LoadBench.Network,startTime=0,stopTime=0.001,numberOfIntervals=1,tolerance=1e-8);
getErrorString();''')
    try:
        completed=subprocess.run(['omc','export.mos'],cwd=work,capture_output=True,text=True)
        (work/'export.log').write_text(completed.stdout+completed.stderr)
        path=work/'linearized_model.mo'
        if completed.returncode or not path.exists():raise RuntimeError('Original39 added-load full-state export failed')
        arrays=parse_linearized(path)
        for key in ('state_names','input_names','output_names'):
            if tuple(arrays[key])!=tuple(reference[key]):raise ValueError('Load export changed original39 electrical coordinate order')
        if np.any(arrays['x0']) or np.any(arrays['u0']):raise ValueError('Load export has nonzero affine offsets')
        np.savez_compressed(output/'matrix.npz',**arrays)
        report=dict(status='full_state_matrix_exported_requires_dynamic_gate',loads=metadata,mask=mask,
            electrical_states=arrays['A'].shape[0],inputs=arrays['B'].shape[1],outputs=arrays['C'].shape[0],
            original_coordinate_order_preserved=True,model_sha256=hashlib.sha256(source.encode()).hexdigest(),
            matrix_sha256=hashlib.sha256((output/'matrix.npz').read_bytes()).hexdigest(),
            source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
                'vsg_bench/export39_load.py','vsg_bench/load39_reduction.py','vsg_bench/operating39.py','openmodelica_vsg/marl/build_linear.py',
                'openmodelica_vsg/build/marl_fault/manifest.json','openmodelica_vsg/build/marl_fault/mask0.npz',
                'openmodelica_vsg/modelica/VSG39/Network.mo','openmodelica_vsg/modelica/VSG39/Components.mo')},
            exclusions=['runtime_load_event_already_integrated','independent_dynamic_gate_passed','constant_PQ_load'])
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--load',nargs=2,action='append',required=True,metavar=('BUS','MW'))
    parser.add_argument('--mask',type=int,default=0);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();loads={int(bus):float(mw) for bus,mw in args.load}
    if len(loads)!=len(args.load):raise ValueError('Duplicate load targets')
    print(json.dumps(export(loads,args.output,args.mask),indent=2))


if __name__=='__main__':main()
