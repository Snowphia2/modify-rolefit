"""Multi-scenario native grid pool with independent clocks and local resets.

Per-slot backend views exist solely for causal observations and task histories.
Physics advances in one actual AsyncEnvPool call, never in the view objects.
"""
from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .envpool_backend import EnvPoolElectricalBackend,pool_types,ROOT
from .native_backend import native_backend
from .specs import ScenarioSpec

METERS=('frequency','theta','power','voltage','time','operating','stage_actual','mechanical_power',
        'first_slip','max_slip','mask','solver_error','x','actual_open',
        'wind_state','wind_power','wind_reactive','wind_frequency','wind_current_rms','wind_current_peak')


class NativeSlotView(EnvPoolElectricalBackend):
    def __init__(self,template: EnvPoolElectricalBackend):
        self.__dict__.update(template.__dict__)
        self._template_signals=type(template)._signals
        self.plant=copy.copy(template.plant)
        self.plant.n_envs=1
        self.plant.operating_mask=lambda:self._operating_sources.copy()
        self.pool=None

    def reset(self):raise RuntimeError('A slot view resets through NativeGridBatch')
    def advance(self,parameters):raise RuntimeError('A slot view advances through NativeGridBatch')
    def electrical_snapshot(self):raise RuntimeError('Snapshot the complete native batch')
    def restore_snapshot(self,value):raise RuntimeError('Restore the complete native batch')
    def close(self):pass

    def _signals(self,info):return self._template_signals(self,info)


class NativeGridBatch:
    """One map/task family, several complete models and independent episodes."""
    def __init__(self,scenarios: tuple[ScenarioSpec,...],num_envs: int,num_threads: int=1,
                 model_dir: Path | None=None):
        if not scenarios or len({s.digest for s in scenarios})!=len(scenarios):
            raise ValueError('Nonempty unique scenarios required')
        first=scenarios[0]
        if any(s.map_id!=first.map_id or s.task!=first.task or s.decision_s!=first.decision_s for s in scenarios):
            raise ValueError('Native batch needs one map, task and decision period')
        if type(num_envs) is not int or num_envs<1 or type(num_threads) is not int or num_threads<1:
            raise ValueError('Positive native batch size/thread count required')
        self.scenarios=scenarios;self.num_envs=num_envs;self.num_threads=num_threads
        self.templates=[];self.pool=None
        try:
            for scenario in scenarios:
                template=native_backend(scenario,model_dir=model_dir)
                template.close()
                self.templates.append(template)
            files=[t.runtime_manifest['model_file'] for t in self.templates]
            self.n_agents=self.templates[0].n_agents;self.n_sources=self.templates[0].n_sources
            if any(t.n_agents!=self.n_agents or t.n_sources!=self.n_sources or
                   not np.array_equal(t.control_indices,self.templates[0].control_indices) for t in self.templates):
                raise ValueError('Native batch control/monitor slots differ')
            extensions=list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so'))
            if len(extensions)!=1:raise FileNotFoundError('Independent native extension required')
            Spec,_,Pool=pool_types(extensions[0])
            self.pool=Pool(Spec(Spec.gen_config(model_file=files[0],model_files=files,
                num_envs=num_envs,num_threads=num_threads,batch_size=num_envs,dt=first.decision_s)))
            self.model_ids=np.arange(num_envs,dtype=int)%len(scenarios)
            self.views=[NativeSlotView(self.templates[m]) for m in self.model_ids]
            self.signals=[None]*num_envs
            self.closed=False
            self.reset()
        except BaseException:
            if self.pool is not None:self.pool.close()
            raise

    @staticmethod
    def _indices(values,size):
        a=np.asarray(values)
        if a.ndim!=1 or a.dtype.kind not in 'iu' or len(set(a.tolist()))!=len(a) or np.any(a<0) or np.any(a>=size):
            raise ValueError('Native slot indices invalid or duplicated')
        return a.astype(np.int32)

    def _store(self,info):
        ids=np.asarray(info['env_id'],int)
        models=np.asarray(info['model_id'],int)
        for row,slot in enumerate(ids):
            if slot<0 or slot>=self.num_envs or models[row]!=self.model_ids[slot]:
                raise RuntimeError('Unexpected native model/slot identity')
            view=self.views[slot]
            one={key:np.asarray(info[key])[row:row+1].copy() for key in METERS}
            one['stage_actual']=one['stage_actual'][:,:len(view.stage_times)]
            one['env_id']=np.array([0],np.int32)
            self.signals[slot]=view._signals(one)
        return self.signals

    def reset(self,ids=None,model_ids=None):
        ids=np.arange(self.num_envs,dtype=np.int32) if ids is None else self._indices(ids,self.num_envs)
        if len(ids)==0:return self.signals
        if model_ids is not None:
            models=np.asarray(model_ids)
            if models.shape!=ids.shape or models.dtype.kind not in 'iu' or np.any(models<0) or np.any(models>=len(self.scenarios)):
                raise ValueError('Native replacement model indices invalid')
            changed=ids[self.model_ids[ids]!=models]
            selected=models[self.model_ids[ids]!=models]
            if len(changed):self.pool._set_models(changed.tolist(),selected.tolist())
            for slot,model in zip(ids,models,strict=True):
                if self.model_ids[slot]!=model:self.views[slot]=NativeSlotView(self.templates[model])
            self.model_ids[ids]=models
        _,info=self.pool.reset(ids)
        return self._store(info)

    def advance(self,parameters: np.ndarray):
        values=np.asarray(parameters,dtype=np.float64)
        if values.shape!=(self.num_envs,self.n_agents,2) or not np.isfinite(values).all() or np.any(values[...,0]<=0) or np.any(values[...,1]<0):
            raise ValueError('Native batch physical M/D shape/values invalid')
        full=np.empty((self.num_envs,self.n_sources,2))
        for slot,view in enumerate(self.views):
            applied=np.where(view.active_agents[:,None],values[slot],view.baseline)
            full[slot]=np.stack([view._circuit.baseline_M,view._circuit.baseline_D],axis=-1)
            full[slot,view.control_indices]=applied
            view.applied_parameters=applied[None].copy()
        _,_,terminated,truncated,info=self.pool.step(full)
        if np.any(terminated|truncated):raise RuntimeError('Native physics pool unexpectedly terminated')
        return self._store(info)

    def contract(self):
        return dict(version=1,num_envs=self.num_envs,num_threads=self.num_threads,
            scenarios=[s.digest for s in self.scenarios],
            models=[t._snapshot_contract() for t in self.templates],
            batch_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

    def snapshot(self):
        return dict(version=1,engine='EnvPool_independent_grid_batch',contract=self.contract(),
            model_ids=torch.tensor(self.model_ids),slots=[torch.tensor(v,dtype=torch.float64) for v in self.pool._snapshot()],
            applied=[torch.from_numpy(v.applied_parameters.copy()) if hasattr(v,'applied_parameters') else None for v in self.views])

    def restore(self,state):
        if state.get('version')!=1 or state.get('engine')!='EnvPool_independent_grid_batch' or state.get('contract')!=self.contract():
            raise ValueError('Native batch snapshot contract differs')
        models=state.get('model_ids')
        if not isinstance(models,torch.Tensor) or models.dtype!=torch.int64 or tuple(models.shape)!=(self.num_envs,):
            raise ValueError('Native batch model vector invalid')
        models=models.cpu().numpy().copy()
        if np.any(models<0) or np.any(models>=len(self.scenarios)):raise ValueError('Native batch model index invalid')
        slots,applied=state.get('slots'),state.get('applied')
        if not isinstance(slots,list) or len(slots)!=self.num_envs or not isinstance(applied,list) or len(applied)!=self.num_envs:
            raise ValueError('Native batch slot count invalid')
        values=[]
        for vector,parameters in zip(slots,applied,strict=True):
            if not isinstance(vector,torch.Tensor) or vector.dtype!=torch.float64 or vector.ndim!=1 or not torch.isfinite(vector).all():
                raise ValueError('Native batch state vector invalid')
            if parameters is not None and (not isinstance(parameters,torch.Tensor) or parameters.dtype!=torch.float64 or
                tuple(parameters.shape)!=(1,self.n_agents,2) or not torch.isfinite(parameters).all() or
                (parameters[...,0]<=0).any() or (parameters[...,1]<0).any()):raise ValueError('Native batch applied parameters invalid')
            values.append(vector.cpu().tolist())
        self.pool._restore_models(models.tolist(),values)
        self.model_ids=models
        self.views=[NativeSlotView(self.templates[m]) for m in models]
        for view,value in zip(self.views,applied,strict=True):
            if value is not None:view.applied_parameters=value.cpu().numpy().copy()
        return self._store(self.pool._observe())

    def close(self):
        if not self.closed:
            self.pool.close();self.closed=True
