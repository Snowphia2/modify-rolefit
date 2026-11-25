"""Mixed SG/VSG39 full model export, awaiting its dedicated C++ runtime kind.

Mechanical states and general zero-storage projection data are explicit. The
existing all-VSG native plant must not consume this model as an ordinary VSG map.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from .envpool_backend import archive
from .experiment import digest,write_json
from .mixed39_plant import Mixed39Plant
from .specs import EventSpec


def projection_data(plant,mask):
    c=plant.circuit;algebraic=np.flatnonzero(c.e==0);stored=np.flatnonzero(c.e>0)
    k=plant._solver(mask,plant.h)[0]
    a=k[algebraic][:,algebraic].toarray();coupling=k[algebraic][:,stored].toarray()
    bare=np.flatnonzero(abs(a).max(axis=1)<1e-20)
    derivative=coupling[bare]/c.e[stored][None]
    a[bare]=derivative@k[stored][:,algebraic].toarray()
    current=-coupling.copy();source=-c.b[algebraic].toarray().astype(complex)
    current[bare]=-derivative@k[stored][:,stored].toarray()
    source[bare]=-derivative@c.b[stored].toarray()
    solver=splu(csc_matrix(a))
    return dict(algebraic=algebraic,stored=stored,project_current=solver.solve(current),
        project_source=solver.solve(source),a=csc_matrix(a),coupling=coupling,derivative=derivative,bare=bare,
        stored_k=k[stored][:,stored],stored_b=c.b[stored])


def export(plant: Mixed39Plant,path: Path,extra_arrays: dict | None=None):
    c=plant.circuit;cfg=c.sg_config
    fault=plant.faults[0] if plant.faults else None
    times=sorted({t for e in plant.power_events+plant.switch_events for t in (e.on_s,e.off_s) if t is not None})
    arrays=dict(kind=[34],ng=[c.ng],nb=[c.nb],nx=[c.nx],e=c.e,initial=c.initial,emf=c.emf,
        integration_s=[plant.h],decision_s=[plant.dt],fault_on=[fault.on_s if fault else 10.],
        fault_duration=[fault.off_s-fault.on_s if fault else 0.],fault_buses=[fault.target if fault else 1],
        gen_buses=c.gen_buses,gen_index=c.gen_index,pset=c.pset_w,baseline_M=c.baseline_M,baseline_D=c.baseline_D,
        control_indices=c.control_indices,sg_indices=c.sg_indices,external_indices=c.external_indices,
        initial_mechanical_power=c.pset_w[c.sg_indices],governor_tau_s=[cfg.governor_tau_s],
        governor_gain_w_per_rad_s=[cfg.governor_w_per_rad_s],mechanical_power_min_w=[cfg.minimum_power_w],
        mechanical_power_max_w=[cfg.maximum_power_w],base_w=[c.base],vref=[c.vref],zref=[c.zref],
        phase_resistance=[fault.phase_resistance_ohm if fault else .001],ground_resistance=[fault.ground_resistance_ohm if fault else .01],
        contact_open_resistance=[c.open_r],stage_times=times,switch_refinement_times=plant.refinement_times)
    def sparse(matrix,prefix):
        matrix=matrix.tocsc()
        arrays.update({prefix+'shape':matrix.shape,prefix+'data':matrix.data,prefix+'indices':matrix.indices,prefix+'indptr':matrix.indptr})
    sparse(c.b,'b_')
    try:
        plant.reset();c.k=plant.base_k.copy();plant.pset_w=c.pset_w.copy();plant.active_events.clear();plant._cache.clear()
        for stage,time in enumerate([None,*times]):
            if time is not None:plant.time[:]=time;plant._events()
            arrays[f'stage{stage}_pset']=plant.pset_w.copy()
            arrays[f'stage{stage}_operating']=plant.operating_mask().astype(float)
            for mask in range(8):
                prefix=f'k{stage*8+mask}_';sparse(plant._solver(mask,plant.h)[0],prefix)
                data=projection_data(plant,mask)
                for name in ('algebraic','stored','project_current','project_source','coupling','derivative','bare'):
                    arrays[prefix+name]=data[name]
                for name in ('a','stored_k','stored_b'):sparse(data[name],prefix+'project_'+name+'_')
        if extra_arrays:
            if set(extra_arrays)&set(arrays):raise ValueError('Extra export arrays cannot override electrical fields')
            arrays.update(extra_arrays)
        archive(path,arrays)
    finally:plant.reset()


def prepare(output: Path):
    from .provenance import save_provenance
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    events=(EventSpec('load','load_z',2,.02,.08,amplitude=100.),EventSpec('vsg_exit','source_trip',4,.1))
    plant=Mixed39Plant(events);save_provenance(output,plant.circuit.case.source_sha256)
    path=output/'model.bin';export(plant,path)
    report=dict(kind=34,status='complete_mixed_model_export_dedicated_native_runtime_pending',
        model_sha256=digest(path),bytes=path.stat().st_size,map=plant.circuit.metadata(),events=[vars(e) for e in events],
        source_monitors=15,RL_control_slots=5,mechanical_states=10,
        sg_rows_outside_action_slots=True,projection_preserves_all_positive_storage_coordinates=True,
        exclusions=['EnvPool_runtime_verified','physical_SG_capacity_verified','long_horizon_mixed_map_gate'])
    write_json(output/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    result=prepare(**vars(parser.parse_args()));print(json.dumps({k:result[k] for k in ('kind','status','bytes')},indent=2))


if __name__=='__main__':main()
