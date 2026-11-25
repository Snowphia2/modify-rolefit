"""Coupled wind39 EnvPool prototype, separate from executable benchmark maps."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from .wind39 import Wind39Circuit
from .mixed39_plant import Mixed39Plant
from .envpool_models_mixed39 import export
from .envpool_backend import pool_types
from .experiment import write_json,digest
from .envpool_build import native_sources
from .wind_probe_events import read_events,validate_events,split_events
from .envpool_models_wind39 import wind_arrays


def run(output: Path,build: Path,end_s: float=.1,h: float=.00001,wind_exit_s: float | None=None,events=()):
    if end_s<=0 or not np.isfinite(end_s) or abs(end_s/.001-round(end_s/.001))>1e-8:
        raise ValueError('Complete finite millisecond horizon required')
    if h<=0 or h>.0001 or abs(.001/h-round(.001/h))>1e-8:raise ValueError('Wind probe step must divide one millisecond')
    if wind_exit_s is not None and (not np.isfinite(wind_exit_s) or wind_exit_s<=0 or wind_exit_s>=end_s):
        raise ValueError('Wind exit must be inside horizon')
    validate_events(events,end_s)
    output=output.resolve();build=build.resolve();output.mkdir(parents=True,exist_ok=False)
    electrical,exit_times=split_events(events,wind_exit_s)
    c=Wind39Circuit();plant=Mixed39Plant(electrical,h=h,dt=.001,initialization='declared_limits_prepared',circuit=c)
    arrays=wind_arrays(c,exit_times,events)
    model=output/'model.bin';export(plant,model,arrays)
    manifest=json.loads((build/'build_manifest.json').read_text());binary=build/manifest['extension_file']
    if manifest['source_sha256']!=native_sources() or digest(binary)!=manifest['extension_sha256']:
        raise ValueError('Wind prototype extension/source identity differs')
    Spec,_,Pool=pool_types(binary)
    fault=plant.faults[0] if plant.faults else None
    pool=Pool(Spec(Spec.gen_config(model_file=str(model),num_envs=1,num_threads=1,batch_size=1,h=h,dt=.001,fault_on=fault.on_s if fault else 10.,duration=fault.off_s-fault.on_s if fault else 0.)))
    baseline=np.stack([c.baseline_M,c.baseline_D],axis=-1)[None]
    records=[]
    try:
        _,info=pool.reset()
        for tick in range(round(end_s/.001)+1):
            records.append({k:np.asarray(info[k]).copy() for k in ('time','frequency','theta','power','voltage','x','solver_error','operating')})
            records[-1]['fault_active']=np.asarray(info['mask'])!=0
            records[-1]['actual_open']=np.asarray(info['actual_open']).copy()
            records[-1]['windState']=np.asarray(info['wind_state']).reshape(1,8,7)
            for native,key in [('windPower','wind_power'),('windReactive','wind_reactive'),('windFrequency','wind_frequency'),
                               ('windCurrentRms','wind_current_rms'),('windCurrentPeak','wind_current_peak')]:
                records[-1][native]=np.asarray(info[key]).copy()
            if np.any(info['solver_error']):raise FloatingPointError('Wind coupled transition nonfinite')
            if tick<round(end_s/.001):_,_,_,_,info=pool.step(baseline)
        snapshot=pool._snapshot()
        _,_,_,_,later=pool.step(baseline)
        pool._restore(snapshot)
        _,_,_,_,replayed=pool.step(baseline)
        replay_equal=all(np.array_equal(later[k],replayed[k]) for k in ('frequency','theta','power','voltage','x','wind_state','wind_power','wind_reactive','wind_frequency','wind_current_rms','wind_current_peak'))
    finally:pool.close()
    values={k:np.concatenate([r[k] for r in records],axis=0) for k in records[0]}
    np.savez_compressed(output/'signals.npz',**values)
    exit_zero=all(np.all(abs(values['windPower'][values['time']>=instant-1e-9,slot])<1e-6)
        and np.all(abs(values['windReactive'][values['time']>=instant-1e-9,slot])<1e-6)
        and np.all(abs(values['windCurrentPeak'][values['time']>=instant-1e-9,slot])<1e-9)
        for slot,instant in enumerate(exit_times) if instant>=0)
    report=dict(wind2_zero_injection_after_exit=exit_zero,scope='coupled_EnvPool_wind_prototype_not_formal_scenario',horizon_s=end_s,integration_s=h,
        wind_exit_s=wind_exit_s,events=[vars(e) for e in events],actual_open_s=values['actual_open'][-1].tolist() if fault else [],no_event_frequency_error_hz=float(abs(values['frequency']-60).max()) if wind_exit_s is None and not events else None,
        snapshot_replay_identical=replay_equal,model_sha256=digest(model),extension_sha256=digest(binary),
        wind_snapshot_states=len(snapshot[0][-56:]),envpool_integration_complete=False,
        coupled_grid_qualification=False)
    write_json(output/'report.json',report);return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--build',type=Path,required=True);p.add_argument('--end',type=float,default=.1)
    p.add_argument('--h',type=float,default=.00001);p.add_argument('--wind-exit',type=float)
    p.add_argument('--events',type=Path)
    a=p.parse_args();print(json.dumps(run(a.output,a.build,a.end,a.h,a.wind_exit,read_events(a.events)),indent=2))


if __name__=='__main__':main()
