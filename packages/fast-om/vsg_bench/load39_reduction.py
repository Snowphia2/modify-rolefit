"""Remove existing passive original39 demand at its solved voltage.

Negative nominal MW denotes a reduction of declared resistive loads, not a
negative-conductance generator. Original loads must have zero reactive demand.
"""
from __future__ import annotations
import re
import numpy as np
from .operating39 import ROOT,read_circuit,solve_periodic_point


def load_inventory():
    manifest,data,_,_=read_circuit()
    source=(ROOT/'openmodelica_vsg/modelica/VSG39/Network.mo').read_text()
    nodes={tuple(np.asarray(manifest['voltage_node_indices'][3*i:3*i+3])+1):i+1 for i in range(39)}
    result={}
    for match in re.finditer(r'Components\.ParallelRLCLoad3 (load_\d+)\(([^;]+)\);',source):
        name,body=match.groups()
        values={key:float(value) for key,value in re.findall(r'(\w+)\s*=\s*([0-9.eE+-]+)',body)}
        phases=[]
        for phase in range(1,4):
            links=re.findall(rf'connect\(node\[(\d+)\],\s*{name}\.p\[{phase}\]\)',source)
            if len(links)!=1:raise ValueError('Original load phase connection is ambiguous')
            phases.append(int(links[0]))
        if tuple(phases) not in nodes:raise ValueError('Original load does not match a declared bus phase order')
        row=dict(name=name,p_w=values['P'],g_s=values['P']/values['Vll']**2,
            reactive=values.get('QL',0.)!=0 or values.get('QC',0.)!=0)
        result.setdefault(nodes[tuple(phases)],[]).append(row)
    if not result:raise ValueError('Original resistive demand inventory is empty')
    return result


def reduction_fraction(bus: int, delta_mw: float, reference_vll: float, inventory=None):
    rows=(load_inventory() if inventory is None else inventory).get(bus,[])
    if not rows or any(row['reactive'] for row in rows):
        raise ValueError('Original39 reduction requires existing purely resistive demand')
    baseline=sum(row['g_s'] for row in rows)
    delta=delta_mw*1e6/reference_vll**2
    if not np.isfinite(delta) or delta>=0 or baseline+delta < -1e-12:
        raise ValueError('Original39 reduction exceeds the existing passive demand')
    return max(0.,1.+delta/baseline),rows


def validate_reduction_events(events):
    negative=[e for e in events if e.kind=='load_z' and e.amplitude<0]
    if not negative:return
    manifest,data,_,_=read_circuit();point=solve_periodic_point();inventory=load_inventory()
    names=data['output_names'].tolist()
    voltages={}
    for bus in {e.target for e in negative}:
        indices=[names.index(f'nodeVoltage[{node+1}]') for node in manifest['voltage_node_indices'][3*(bus-1):3*bus]]
        v=point.output_phasor[indices]
        voltages[bus]=float(np.sqrt(np.sum(abs(v-np.roll(v,-1))**2)/6))
    for time in sorted({t for e in negative for t in (e.on_s,e.off_s) if t is not None}):
        for bus,vll in voltages.items():
            delta=sum(e.amplitude for e in negative if e.target==bus and time>=e.on_s and (e.off_s is None or time<e.off_s))
            if delta<0:reduction_fraction(bus,delta,vll,inventory)
