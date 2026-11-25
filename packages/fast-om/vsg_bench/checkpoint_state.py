"""Explicit fast electrical and sampling state, no solver objects in checkpoints.

Sparse factorizations are regenerated from declared events. Actual phase contact
status, current-sign history, stored energy coordinates and unwrapped angles are
restored exactly. This is preparation for full runner continuation, not an FMI
snapshot or a claim that trainer CLI resumes complete experiments already.
"""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import numpy as np
import torch
from .backends import ElectricalBackend
from .sampling import ScenarioSampler

FIELDS=('x','theta','delta_omega','time','duration','masks','mask','actual_open','sign_at_command',
        'ref_theta','max_slip','first_slip','operating_first_slip','operating_max_slip','_sign')


def electrical_source_hashes(map_id: str) -> dict:
    root=Path(__file__).resolve().parents[1]
    common=['vsg_bench/backends.py','vsg_bench/specs.py',
            'vsg_bench/components/gfl_bank.h','vsg_bench/components/gfl_pll.h']
    if map_id=='GRID118-A54':
        names=common+['vsg_bench/events118.py','openmodelica_vsg/ieee118/plant.py',
                      'openmodelica_vsg/ieee118/network.py','openmodelica_vsg/ieee118/data/case118.m']
    elif map_id=='GRID39-A10':
        names=common+['vsg_bench/'+name for name in ('envpool39.py','operating39.py','events39.py',
            'load39_networks.py','export39_load.py','load39_reduction.py','native39.py','native_events39.py',
            'probe39_periodic.py','envpool_backend.py','envpool_build.py','native_backend.py')]
        names += ['openmodelica_vsg/marl/'+name for name in ('plant.py','fault_plant.py','build_linear.py')]
        names += ['openmodelica_vsg/data/extracted/topology.json','openmodelica_vsg/build/marl_fault/manifest.json']
        names += [str(path.relative_to(root)) for path in (root/'openmodelica_vsg/modelica/VSG39').glob('*.mo')]
        names += [str(path.relative_to(root)) for path in (root/'vsg_bench/envpool_native').rglob('*')
            if path.is_file() and path.suffix in {'.cc','.h','.txt'}]
    elif map_id in {'GRID39-K5','GRID9-G4','GRID39-Y8'} or map_id.startswith('WEAKGRID'):
        names=common+['vsg_bench/'+name for name in ('mixed39.py','mixed39_plant.py','synchronous_machine.py',
            'switch_resolution.py','operating_limits.py','cases.py','power_flow.py','units.py','grid33.py',
            'envpool_mixed39.py','envpool_mixed39_adapter.py','envpool_models_mixed39.py','envpool_backend.py',
            'envpool_build.py','native_backend.py','native_mixed39.py','modelica_ground_fault.py','weak_grid.py')]
        if map_id=='GRID39-Y8':
            names += ['vsg_bench/'+name for name in ('wind39.py','envpool_models_wind39.py',
                'envpool_wind39_adapter.py','wind_probe_events.py','gfl_modelica.py')]
        if not map_id.startswith('WEAKGRID'):names += ['vsg_bench/data/matpower/'+('case39.m' if map_id in {'GRID39-K5','GRID39-Y8'} else 'case9.m')]
        names += [str(path.relative_to(root)) for path in (root/'vsg_bench/envpool_native').rglob('*')
            if path.is_file() and path.suffix in {'.cc','.h','.txt'}]
    else:
        names=common+['vsg_bench/grid33.py','vsg_bench/cases.py','vsg_bench/power_flow.py',
                      'vsg_bench/units.py','vsg_bench/data/matpower/case33bw.m']
    if map_id=='GRID118-A54' or map_id.startswith('GRID33'):
        names += ['vsg_bench/'+name for name in ('envpool_backend.py','envpool_models33.py',
            'envpool_build.py','native_backend.py')]
        names += [str(path.relative_to(root)) for path in (root/'vsg_bench/envpool_native').rglob('*')
            if path.is_file() and path.suffix in {'.cc','.h','.txt'}]
    return {name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in names}


def electrical_state(backend: ElectricalBackend) -> dict:
    if hasattr(backend,'electrical_snapshot'): return backend.electrical_snapshot()
    if backend.scenario.map_id not in {'GRID118-A54','GRID33-K2','GRID33-K2-TIE'}:
        raise ValueError('Electrical snapshots currently qualify steady118 and33 fast backends')
    p=backend.plant
    arrays={name:torch.from_numpy(getattr(p,name).copy()) for name in FIELDS
            if isinstance(getattr(p,name,None),np.ndarray)}
    return dict(version=1,scenario_sha256=backend.scenario.digest,arrays=arrays,
                electrical_source_sha256=electrical_source_hashes(backend.scenario.map_id),
                pset_w=torch.from_numpy(p.pset_w.copy()),
                active_events=sorted(p.active_events),event_log_json=json.dumps(p.actual_log,allow_nan=False),
                fault_started=getattr(p,'_fault_started',None),
                applied_parameters=torch.from_numpy(backend.applied_parameters.copy()) if hasattr(backend,'applied_parameters') else None)


def restore_electrical_state(backend: ElectricalBackend,state: dict) -> dict:
    if state.get('engine')=='EnvPool_CXX_physics':
        if not hasattr(backend,'restore_snapshot'): raise ValueError('EnvPool snapshot requires native backend')
        return backend.restore_snapshot(state)
    if hasattr(backend,'restore_snapshot'): raise ValueError('Python snapshot cannot restore native backend')
    if state.get('version')!=1 or state['scenario_sha256']!=backend.scenario.digest:
        raise ValueError('Electrical checkpoint scenario/version differs')
    if state['electrical_source_sha256']!=electrical_source_hashes(backend.scenario.map_id):
        raise ValueError('Electrical checkpoint implementation sources differ')
    p=backend.plant
    current=electrical_state(backend)['arrays']
    if set(current)!=set(state['arrays']):raise ValueError('Electrical checkpoint fields differ')
    values={}
    for name,tensor in state['arrays'].items():
        if not isinstance(tensor,torch.Tensor) or tensor.shape!=current[name].shape or tensor.dtype!=current[name].dtype:
            raise ValueError('Electrical checkpoint shape/dtype differs')
        array=tensor.detach().cpu().numpy().copy()
        if not np.isfinite(array).all():raise ValueError('Electrical checkpoint contains nonfinite state')
        values[name]=array
    log=json.loads(state['event_log_json'])
    if not isinstance(log,list):raise ValueError('Electrical checkpoint event log is not a list')
    backend.reset()
    p.time[:]=values['time']
    if 'duration' in values:p.duration[:]=values['duration']
    p._events() # Rebuild command-dependent K and Pset at the saved timestamp.
    if set(state['active_events'])!=p.active_events or not np.array_equal(p.pset_w,state['pset_w'].cpu().numpy()):
        raise ValueError('Electrical checkpoint event composition differs')
    for name,array in values.items():
        # 118 mask is a derived property of masks. Restore only its independent
        # per-phase array, then verify the derived value below.
        if name=='mask' and isinstance(getattr(type(p),'mask',None),property):continue
        getattr(p,name)[:]=array
    if not np.array_equal(p.mask,values['mask']):raise ValueError('Electrical checkpoint phase mask differs')
    if state['fault_started'] is not None:p._fault_started=state['fault_started']
    p.actual_log=log
    p._cache.clear()
    if state['applied_parameters'] is not None:backend.applied_parameters=state['applied_parameters'].cpu().numpy().copy()
    return backend._meters(p.observe())


def sampler_state(sampler: ScenarioSampler) -> dict:
    return dict(version=2,source_sha256=sampler.digest,
                rng_json=json.dumps(sampler.rng.bit_generator.state,sort_keys=True),
                sampled_ids=list(sampler.sampled_ids), progress_joint_steps=sampler.progress_joint_steps,
                sample_history=[dict(r) for r in sampler.sample_history])


def restore_sampler_state(sampler: ScenarioSampler,state: dict) -> None:
    if state.get('version')!=2 or state['source_sha256']!=sampler.digest:
        raise ValueError('Sampler checkpoint training source differs')
    ids=state['sampled_ids']
    if not isinstance(ids,list) or not set(ids)<={s.scenario_id for s in sampler.scenarios}:
        raise ValueError('Sampler checkpoint contains unknown scenarios')
    rng=np.random.default_rng();rng.bit_generator.state=json.loads(state['rng_json'])
    progress=state['progress_joint_steps']
    history=state['sample_history']
    if type(progress) is not int or progress<0 or len(history)!=len(ids):
        raise ValueError('Sampler checkpoint progress/history differs')
    if [r['scenario_id'] for r in history]!=ids or any(r['completed_joint_steps']>progress for r in history):
        raise ValueError('Sampler checkpoint sample history is inconsistent')
    steps=[r['completed_joint_steps'] for r in history]
    if any(type(t) is not int or t<0 for t in steps) or any(b<a for a,b in zip(steps,steps[1:])):
        raise ValueError('Sampler checkpoint history clocks are invalid')
    for row in history:
        stage_index=(max(i for i,s in enumerate(sampler.curriculum.stages)
                         if s.start_joint_step<=row['completed_joint_steps']) if sampler.curriculum else None)
        if row['stage_index']!=stage_index:
            raise ValueError('Sampler checkpoint curriculum stage differs')
        if stage_index is not None and row['scenario_id'] not in sampler.curriculum.stages[stage_index].scenario_ids:
            raise ValueError('Sampler checkpoint sampled outside its curriculum stage')
    sampler.rng=rng;sampler.sampled_ids=list(ids)
    sampler.progress_joint_steps=progress;sampler.sample_history=[dict(r) for r in history]
