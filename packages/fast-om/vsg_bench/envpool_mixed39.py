"""Real C++ EnvPool SG/VSG mixed39 prototype with explicit qualification limits."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .mixed39_plant import Mixed39Plant
from .envpool_models_mixed39 import export
from .envpool_backend import pool_types,ROOT
from .envpool_build import native_sources


class NativeMixed39Prototype:
    def __init__(self,events=(),n_envs=1,num_threads=1,h=.0001,dt=.01,model_dir: Path | None=None,
        initialization: str='unconstrained_declared',map_id: str='GRID39-K5',
        circuit=None,extra_arrays=None):
        if type(n_envs) is not int or n_envs<1 or type(num_threads) is not int or num_threads<1:
            raise ValueError('Positive mixed native pool dimensions required')
        preparation=Mixed39Plant(events,h=h,dt=dt,initialization=initialization,map_id=map_id,circuit=circuit);c=preparation.circuit
        self.events=tuple(events);self.circuit=c;self.n_envs=n_envs;self.n_agents=len(c.control_indices);self.n_sources=c.ng
        self.control_indices=c.control_indices;self.baseline=np.stack([c.baseline_M[c.control_indices],c.baseline_D[c.control_indices]],axis=-1)
        self.full_baseline=np.stack([c.baseline_M,c.baseline_D],axis=-1)
        directory=model_dir or ROOT/'outputs/vsg_bench/mixed39_native_models';directory.mkdir(parents=True,exist_ok=True)
        import tempfile
        with tempfile.NamedTemporaryFile(dir=directory,suffix='.bin',delete=False) as handle:path=Path(handle.name)
        path.unlink()
        try:
            export(preparation,path,extra_arrays);sha=hashlib.sha256(path.read_bytes()).hexdigest();target=directory/(sha+'.bin')
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest()!=sha:raise ValueError('Mixed model cache changed')
                path.unlink()
            else:path.replace(target)
        finally:path.unlink(missing_ok=True)
        build=ROOT/'outputs/vsg_bench/envpool_build';manifest=json.loads((build/'build_manifest.json').read_text())
        extension=build/manifest['extension_file']
        if manifest['source_sha256']!=native_sources() or manifest['extension_sha256']!=hashlib.sha256(extension.read_bytes()).hexdigest():
            raise ValueError('Mixed native source/extension identity differs')
        Spec,_,Pool=pool_types(extension)
        fault=preparation.faults[0] if preparation.faults else None
        self.pool=Pool(Spec(Spec.gen_config(model_file=str(target.resolve()),num_envs=n_envs,num_threads=num_threads,batch_size=n_envs,
            h=h,dt=dt,fault_on=fault.on_s if fault else 10.,duration=fault.off_s-fault.on_s if fault else 0.)))
        self.plant=SimpleNamespace(n_envs=n_envs,h=h,dt=dt)
        self.stage_times=sorted({t for e in preparation.power_events+preparation.switch_events for t in (e.on_s,e.off_s) if t is not None})
        self.runtime_manifest=dict(kind=34,model_file=str(target.resolve()),model_sha256=sha,
            initialization=initialization,map_id=map_id,
            switching_resolution='declared_L_over_R_integer_picosecond_geometric_boundaries_no_device_ramp',
            extension_sha256=manifest['extension_sha256'],native_source_sha256=manifest['source_sha256'],
            num_threads=num_threads,qualification='prototype_physical_SG_capacity_and_long_horizon_gates_pending')

    def _signals(self,info):
        if np.any(info['solver_error']):raise FloatingPointError('Native mixed transition invalid')
        if not np.array_equal(info['env_id'],np.arange(self.n_envs)):raise ValueError('Mixed native slot order differs')
        for key in ('time','theta','first_slip','max_slip','mask','actual_open'):setattr(self.plant,key,np.asarray(info[key]).copy())
        raw=np.asarray(info['x']).reshape(self.n_envs,-1,2);self.plant.x=raw[...,0]+1j*raw[...,1]
        self.plant.mechanical_power=info['mechanical_power'][:,self.circuit.sg_indices].copy()
        self.operating=info['operating'].astype(bool);self.stage_actual=info['stage_actual'].copy()
        c=self.circuit;real=np.imag(self.plant.x*np.exp(1j*120*np.pi*self.plant.time[:,None])).reshape(self.n_envs,-1,3)
        current=real[:,c.gen_index]*np.sqrt(2/3)*c.base/c.vref
        result={key:np.asarray(info[key]).copy() for key in ('time','frequency','theta','power','voltage')}
        result.update(source_voltage=result['voltage'][:,c.gen_buses].copy(),active_agents=self.operating.copy(),
            control_indices=c.control_indices.copy(),fault_active=info['mask']!=0,
            source_current_rms_a=np.sqrt(np.mean(current**2,axis=-1)),source_current_peak_a=abs(current).max(axis=-1),
            sg_mechanical_power_w=self.plant.mechanical_power.copy())
        if any(not np.isfinite(value).all() for value in result.values()):raise FloatingPointError('Mixed native signals nonfinite')
        return result

    def reset(self):
        _,info=self.pool.reset();return self._signals(info)

    def advance(self,parameters):
        parameters=np.asarray(parameters,float)
        if parameters.shape!=(self.n_envs,self.n_agents,2) or not np.isfinite(parameters).all() or np.any(parameters[...,0]<=0) or np.any(parameters[...,1]<0):
            raise ValueError('Mixed native actions target only declared VSG M/D slots')
        full=np.broadcast_to(self.full_baseline,(self.n_envs,self.n_sources,2)).copy()
        full[:,self.control_indices]=parameters
        _,_,terminated,truncated,info=self.pool.step(full)
        if np.any(terminated|truncated):raise RuntimeError('Mixed native physical pool unexpectedly ended')
        self.applied_parameters=parameters.copy();return self._signals(info)

    def contract(self):
        return dict(events=[vars(e) for e in self.events],n_envs=self.n_envs,runtime=self.runtime_manifest,
            sources={name:hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest() for name in
                ('envpool_mixed39.py','envpool_models_mixed39.py','mixed39.py','mixed39_plant.py','synchronous_machine.py','grid33.py','switch_resolution.py','weak_grid.py')})

    def snapshot(self):
        return dict(version=1,contract=self.contract(),slots=[torch.tensor(v,dtype=torch.float64) for v in self.pool._snapshot()],
            applied=torch.from_numpy(self.applied_parameters.copy()) if hasattr(self,'applied_parameters') else None)

    def restore(self,state):
        if state.get('version')!=1 or state.get('contract')!=self.contract():raise ValueError('Mixed native snapshot contract differs')
        slots=state.get('slots');applied=state.get('applied')
        if not isinstance(slots,list) or len(slots)!=self.n_envs or any(not isinstance(v,torch.Tensor) or v.dtype!=torch.float64
            or v.ndim!=1 or not torch.isfinite(v).all() for v in slots):raise ValueError('Mixed snapshot requires finite float64 slots')
        if applied is not None and (not isinstance(applied,torch.Tensor) or applied.dtype!=torch.float64 or
            tuple(applied.shape)!=(self.n_envs,self.n_agents,2) or not torch.isfinite(applied).all() or (applied[...,0]<=0).any() or (applied[...,1]<0).any()):
            raise ValueError('Mixed saved physical actions invalid')
        self.pool._restore([v.cpu().tolist() for v in slots])
        if applied is not None:self.applied_parameters=applied.cpu().numpy().copy()
        elif hasattr(self,'applied_parameters'):del self.applied_parameters
        return self._signals(self.pool._observe())

    def close(self):self.pool.close()
