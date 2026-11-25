"""Export all eight phase-contact topologies, preserving electrical state order."""
from __future__ import annotations
import hashlib
import json
import re
import subprocess
from pathlib import Path
import numpy as np
from .build_linear import MODEL, ROOT, make_wrapper, parse_linearized

OUT = ROOT / 'build/marl_fault'

def build(out: Path = OUT) -> None:
    out.mkdir(parents=True, exist_ok=True)
    topology = json.loads((ROOT/'data/extracted/topology.json').read_text())['electrical']
    bus_nodes = [int(topology['port_net_index'][topology['bus_measurements'][str(b)]['phase_ports'][str(k)][0]].removeprefix('net_'))-1
                 for b in range(1,40) for k in range(1,4)]
    manifest = {'source_sha256': {n:hashlib.sha256((MODEL/n).read_bytes()).hexdigest() for n in ('Network.mo','Components.mo','Controls.mo')},
                'voltage_node_indices':bus_nodes,'scenarios':{},'fault_node_indices':[99,100,101],
                'description':'Eight static contact masks; shared Rg and parallel snubbers retained; nonlinear swing controllers integrated externally.'}
    expected = None
    for mask in range(8):
        work=out/f'mask{mask}'; work.mkdir(exist_ok=True)
        source, ids=make_wrapper(0,'pre')
        source=source.replace('NetworkLinearF0Pre',f'NetworkFault{mask}')
        declaration=re.search(r'  Components.ThreePhaseGroundFault fault_2725\([^;]+;',source).group(0)
        static='''  model StaticFault
    Modelica.Electrical.Analog.Interfaces.Pin p[3];
    parameter Real g[3];
    Real neutral;
  equation
    neutral = 0.01*sum(g[k]*p[k].v for k in 1:3)/(1+0.01*sum(g));
    for k in 1:3 loop
      p[k].i = g[k]*(p[k].v-neutral);
    end for;
  end StaticFault;
'''
        gs=','.join(str(1e-6+(1000 if mask & (1<<k) else 0)) for k in range(3))
        source=source.replace(declaration,static+f'  StaticFault fault_2725(g={{{gs}}});')
        (work/'NetworkFault.mo').write_text(source)
        mos=f'''setCommandLineOptions("--maxSizeLinearization=2000");
loadModel(Modelica, {{"4.1.0"}});
loadString("package VSG39 end VSG39;");
loadFile("{MODEL/'Components.mo'}");
loadFile("NetworkFault.mo");
linearize(VSG39.NetworkFault{mask},startTime=0,stopTime=0.001,numberOfIntervals=1,tolerance=1e-6);
getErrorString();
'''
        (work/'linearize.mos').write_text(mos)
        result=subprocess.run(['omc','linearize.mos'],cwd=work,capture_output=True,text=True)
        (work/'omc.log').write_text(result.stdout+result.stderr)
        path=work/'linearized_model.mo'
        if result.returncode or not path.exists(): raise RuntimeError(f'Export failed: {work}')
        data=parse_linearized(path)
        names=tuple(tuple(data[k]) for k in ('state_names','input_names','output_names'))
        if expected is not None and names != expected: raise ValueError('Topology state coordinates differ')
        expected=names
        np.savez_compressed(out/f'mask{mask}.npz',**data)
        manifest['scenarios'][str(mask)]={'file':f'mask{mask}.npz','sha256':hashlib.sha256((out/f'mask{mask}.npz').read_bytes()).hexdigest()}
        print(f'mask{mask}: {data["A"].shape}',flush=True)
    controls=json.loads((ROOT/'data/extracted/controls.json').read_text())
    machines=sorted(controls['machines'],key=lambda m:m['index'])
    if [m['sid'] for m in machines] != ids: raise ValueError('Machine ordering differs')
    manifest.update(machine_ids=ids,pset_w=[m['parameters']['Pset_W']['value'] for m in machines],
                    baseline_M=[m['effective_M'] for m in machines],baseline_D=[m['effective_D'] for m in machines])
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__': build()
