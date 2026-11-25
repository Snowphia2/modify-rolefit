"""Prepare original39 load-stage matrices under immutable content-addressed caches."""
from __future__ import annotations
import fcntl
import hashlib
import json
from pathlib import Path
import numpy as np
from openmodelica_vsg.marl.plant import _LinearNetwork
from .operating39 import ROOT,read_circuit
from .export39_load import generate,export


def matrix(loads,mask,cache):
    source,_,_=generate(loads,mask)
    _,_,original_matrix,original_manifest=read_circuit()
    inputs=dict(model=hashlib.sha256(source.encode()).hexdigest(),matrix=original_matrix,manifest=original_manifest,
        exporter=hashlib.sha256((Path(__file__).parent/'export39_load.py').read_bytes()).hexdigest(),
        parser=hashlib.sha256((ROOT/'openmodelica_vsg/marl/build_linear.py').read_bytes()).hexdigest(),
        components=hashlib.sha256((ROOT/'openmodelica_vsg/modelica/VSG39/Components.mo').read_bytes()).hexdigest())
    key=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    cache.mkdir(parents=True,exist_ok=True);target=cache/key
    with (cache/(key+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not target.exists():
            report=export(loads,target,mask)
            (target/'cache_identity.json').write_text(json.dumps(inputs,sort_keys=True))
        else:
            report=json.loads((target/'report.json').read_text())
            if json.loads((target/'cache_identity.json').read_text())!=inputs:raise ValueError('Original39 load matrix cache identity changed')
        if report['matrix_sha256']!=hashlib.sha256((target/'matrix.npz').read_bytes()).hexdigest():
            raise ValueError('Original39 load stage matrix digest differs')
    return target/'matrix.npz',report


def prepare(plant,spec,cache: Path | None=None):
    events=[e for e in spec.events if e.kind in {'source_power','load_z'}]
    times=sorted({t for e in events for t in (e.on_s,e.off_s) if t is not None})
    loads=[e for e in events if e.kind=='load_z']
    if not loads:return [],[]
    cache=cache or ROOT/'outputs/vsg_bench/load39_matrix_cache'
    manifest,_,_,_=read_circuit();base=plant.networks[0,.0001]
    names=(base.state_names,base.input_names,base.output_names)
    networks=[];records=[];reuse={}
    faults=any(e.kind=='three_phase_ground_fault' for e in spec.events)
    for stage,time in enumerate([None,*times]):
        active={}
        if time is not None:
            for event in loads:
                if time>=event.on_s and (event.off_s is None or time<event.off_s):active[event.target]=active.get(event.target,0.)+event.amplitude
        active={bus:delta for bus,delta in active.items() if delta!=0}
        identity=tuple(sorted(active.items()))
        if not identity:networks.append(plant.networks);continue
        if identity not in reuse:
            prepared={}
            for mask in range(8) if faults else (0,):
                path,report=matrix(active,mask,cache)
                records.append(dict(stage=stage,loads=report['loads'],mask=mask,matrix_path=str(path),matrix_sha256=report['matrix_sha256']))
                for step in {plant.h,.0001}:
                    prepared[mask,step]=_LinearNetwork(path,step,names,np.array(manifest['voltage_node_indices']),'harmonic_foh')
            reuse[identity]=prepared
        networks.append(reuse[identity])
    return networks,records
