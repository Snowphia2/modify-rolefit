"""Reuse a completed native CSV only when current generated equations match exactly.

This creates new evidence with current right-limit sampling/scoring. It does not
rerun Modelica or grant fast-backend qualification. Original artifacts are read-only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
from vsg_bench.specs import ScenarioSpec
from vsg_bench.controllers import FixedController
from vsg_bench.mixed39_plant import Mixed39Plant
from vsg_bench.native_mixed39 import model,score_reference
from vsg_bench.native_sampling import read_native_csv
from vsg_bench.experiment import digest,write_json
from vsg_bench.provenance import save_provenance



def _import_full_grid(spec,output,reference,controller):
    """Reuse only exact generated equations, including supporting Modelica files."""
    dependencies={}
    if spec.map_id.startswith('GRID33'):
        from vsg_bench.native33 import generate_reference,score_reference
    elif spec.map_id=='GRID118-A54':
        from vsg_bench.native118 import generate_reference,score_reference,GRID_ROOT
        dependencies['build/Components.mo']=(GRID_ROOT/'modelica/Components.mo').read_text().replace('within VSG118;','within VSGGridBench;')
    else:
        from vsg_bench.native39 import generate_reference,score_reference,ROOT
        for name in ('Components.mo','Controls.mo'):
            text=(ROOT/'openmodelica_vsg/modelica/VSG39'/name).read_text().replace('within VSG39;','within VSG39Periodic;')
            if name=='Controls.mo':text=text.replace('parameter Real Pset_W(unit="W") = 100e6','input Real Pset_W(unit="W") = 100e6')
            dependencies['build/'+name]=text
    source,context=generate_reference(spec,controller)
    dependencies['build/Network.mo']=source
    for name,text in dependencies.items():
        if (reference/name).read_text()!=text:
            raise ValueError('Current generated native equations differ: '+name)
    if 'The simulation finished successfully.' not in (reference/'native.log').read_text():
        raise ValueError('Imported native execution lacks successful completion evidence')
    names=tuple(dict.fromkeys(('scenario.json','result.json','native.csv','native.log','build/build.log',*dependencies)))
    identities={name:digest(reference/name) for name in names}
    raw,alignment=read_native_csv(reference/'native.csv',spec)
    if abs(raw['time'].iloc[0])>1e-9 or abs(raw['time'].iloc[-1]-spec.task.end_s)>1e-7:
        raise ValueError('Native reference does not cover the exact registered horizon')
    output.mkdir(parents=True,exist_ok=False);save_provenance(output,spec.digest)
    for name in names:
        destination=output/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(reference/name,destination)
        if digest(destination)!=identities[name]:raise ValueError('Reference changed during copy')
    write_json(output/'reference_import.json',dict(reference=str(reference),reference_sha256=identities,
        generated_current_model_exactly_matches_reference=True,
        execution='reuse_original_independent_Modelica_CSV_no_new_simulation',
        sampling='current_right_limit_event_groups'))
    if spec.map_id=='GRID39-A10':result=score_reference(spec,output,raw,source,controller,alignment)
    else:result=score_reference(spec,output,raw,source,context,controller,alignment)
    result.update(native_reference_execution='imported_original_independent_CSV',native_reference_origin=str(reference))
    write_json(output/'result.json',result);return result


def import_reference(spec: ScenarioSpec,output: Path,reference: Path,controller: FixedController=FixedController()):
    reference=reference.resolve();output=output.resolve()
    prior=ScenarioSpec.read(reference/'scenario.json')
    expected,actual=spec.to_dict(),prior.to_dict()
    expected.pop('integration_s');actual.pop('integration_s')
    if expected!=actual:raise ValueError('Imported reference scenario differs')
    prior_result=json.loads((reference/'result.json').read_text())
    if prior_result['controller']!=vars(controller):raise ValueError('Imported native controller differs')
    if spec.map_id in {'GRID33-K2','GRID33-K2-TIE','GRID118-A54','GRID39-A10'}:
        return _import_full_grid(spec,output,reference,controller)
    plant=Mixed39Plant(spec.events,h=spec.integration_s,dt=spec.decision_s,initialization=spec.initialization,map_id=spec.map_id)
    source=model(plant,controller)
    if source!=(reference/'build/Network.mo').read_text():
        raise ValueError('Current generated native equations differ; a new independent simulation is required')
    log=(reference/'native.log').read_text()
    if 'The simulation finished successfully.' not in log:raise ValueError('Imported native execution lacks successful completion evidence')
    names=('scenario.json','result.json','native.csv','native.log','build/Network.mo','build/build.log')
    identities={name:digest(reference/name) for name in names}
    raw,alignment=read_native_csv(reference/'native.csv',spec)
    if abs(raw['time'].iloc[0])>1e-9 or abs(raw['time'].iloc[-1]-spec.task.end_s)>1e-7:
        raise ValueError('Native reference does not cover the exact registered horizon')
    c=plant.circuit;t=np.arange(round(spec.task.end_s/spec.decision_s)+1)*spec.decision_s
    arrays={key:(np.stack([np.interp(t,raw['time'],raw[f'{label}[{j+1}]']) for j in range(count)],axis=-1)
        if count else np.empty((len(t),0))) for key,label,count in
        [('frequency','frequency',c.ng),('theta','theta',c.ng),('power','power',c.ng),
        ('sg_mechanical_power_w','mechanicalPower',len(c.sg_indices)),('voltage','voltage',c.nb),
        ('source_current_rms_a','sourceCurrentRms',c.ng),('source_current_peak_a','sourceCurrentPeak',c.ng)]}
    positions=np.clip(np.searchsorted(raw['time'].to_numpy(),t+1e-10,side='right')-1,0,len(raw)-1)
    arrays['fault_active']=raw['faultActive'].to_numpy()[positions]>.5
    arrays['active_agents']=np.ones_like(arrays['frequency'],bool)
    for event in spec.events:
        if event.kind=='source_trip':arrays['active_agents'][:,c.gen_buses==event.target-1]&=(t<event.on_s-1e-9)[:,None]
    if any(not np.isfinite(value).all() for value in arrays.values()):raise ValueError('Imported native signals nonfinite')
    contacts=[float(raw[f'fault.actualOpenTime[{j+1}]'].iloc[-1]) for j in range(3)] if plant.faults else None
    report=dict(status='imported_independent_native_reference_resampled_not_resimulated',
        actual_open_s=contacts,native_first_slip_s=float(raw['firstSlip'].iloc[-1]),event_time_alignment=alignment)
    output.mkdir(parents=True,exist_ok=False);save_provenance(output,spec.digest)
    for name in names:
        destination=output/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(reference/name,destination)
        if digest(destination)!=identities[name]:raise ValueError('Reference changed during copy')
    write_json(output/'reference_import.json',dict(reference=str(reference),reference_sha256=identities,
        generated_current_model_exactly_matches_reference=True,current_model_sha256=digest(output/'build/Network.mo'),
        execution='reuse_original_independent_Modelica_CSV_no_new_simulation',sampling='current_right_limit_event_groups'))
    np.savez_compressed(output/'native.npz',time=t,**arrays);write_json(output/'report.json',report)
    result=score_reference(spec,output,controller,report)
    result.update(native_reference_execution='imported_original_independent_CSV',native_reference_origin=str(reference))
    write_json(output/'result.json',result);return result


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('scenario',type=Path);parser.add_argument('reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--m-factor',type=float,default=1.)
    parser.add_argument('--d-factor',type=float,default=1.)
    args=parser.parse_args();result=import_reference(ScenarioSpec.read(args.scenario),args.output,args.reference,FixedController(args.m_factor,args.d_factor))
    print(json.dumps(dict(survived=result['survived'],recovered=result['recovered'],backend=result['backend'])))


if __name__=='__main__':main()
