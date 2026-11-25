"""EnvPool physics boundary with physical M/D actions and benchmark-side scoring.

Steady IEEE118/33 electrical events and up to one fault per grid.
Unsupported benchmark events fail explicitly; no fallback to Python simulation.
"""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
from .backends import UnsupportedScenario
from .specs import ScenarioSpec

ROOT = Path(__file__).resolve().parents[1]


def archive(path: Path, arrays: dict) -> None:
    """Offline little-endian model serialization; complex values use final Re/Im axis."""
    with path.open('xb') as stream:
        stream.write(b'VSGARR01')
        stream.write(struct.pack('<Q', len(arrays)))
        for name, value in arrays.items():
            array = np.asarray(value)
            if np.iscomplexobj(array): array = np.stack([array.real, array.imag], axis=-1)
            array = np.ascontiguousarray(array, dtype='<f8')
            key = name.encode()
            stream.write(struct.pack('<QQ', len(key), array.ndim))
            stream.write(key)
            stream.write(struct.pack('<'+'Q'*array.ndim, *array.shape))
            stream.write(array.tobytes())


def export_model(plant, path: Path) -> None:
    from scipy.sparse import diags
    from openmodelica_vsg.ieee118.network import OMEGA
    c = plant.circuit
    arrays = dict(integration_s=[plant.h],decision_s=[plant.dt],fault_on=[plant.fault_on],
        fault_duration=[plant.duration[0]],kind=[2], ng=[c.ng], nb=[118], nx=[c.nx], e=c.e,
        initial=c.initial, emf=c.emf, gen_buses=c.gen_buses, gen_index=c.gen_index,
        fault_buses=c.fault_buses, pset=c.pset_w, baseline_M=c.baseline_M, baseline_D=c.baseline_D)
    def sparse(matrix, prefix):
        m = matrix.tocsc()
        arrays.update({prefix+'shape': m.shape, prefix+'data': m.data,
                       prefix+'indices': m.indices, prefix+'indptr': m.indptr})
    sparse(c.b, 'b_')
    times = sorted({t for event in plant.electrical_events for t in (event.on_s,event.off_s) if t is not None})
    arrays['stage_times'] = times
    for stage,instant in enumerate([None,*times]):
        if instant is not None:
            plant.time[:] = instant
            plant._events()
        arrays[f'stage{stage}_pset'] = plant.pset_w.copy()
        arrays[f'stage{stage}_operating'] = plant.operating_mask().astype(float)
        for mask in range(8):
            sparse(c.matrix((mask,)).astype(complex)-1j*OMEGA*diags(c.e), f'k{stage*8+mask}_')
    plant.reset()
    archive(path, arrays)


def pool_types(extension: Path):
    # The laboratory vendor is read-only. No extension is installed into its package.
    vendor = ROOT/'envpool_openmodelica_lab/vendor/envpool'
    if importlib.util.find_spec('envpool') is None: sys.path.insert(0, str(vendor))
    from envpool.python.api import py_env
    name = 'vsg_bench_envpool'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, extension)
        if spec is None or spec.loader is None: raise ImportError('Missing benchmark EnvPool extension')
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            module._bench_binary_sha256 = hashlib.sha256(extension.read_bytes()).hexdigest()
        except BaseException:
            del sys.modules[name]
            raise
    module = sys.modules[name]
    loaded = Path(module.__file__).resolve()
    if loaded != extension.resolve() or module._bench_binary_sha256 != hashlib.sha256(extension.read_bytes()).hexdigest():
        raise ValueError('Different EnvPool extension already loaded in process; use a fresh process')
    return py_env(module._BenchEnvSpec, module._BenchEnvPool)


class EnvPoolElectricalBackend:
    """Each slot owns a full grid. Rewards/observations remain in benchmark modules."""
    def __init__(self, scenario: ScenarioSpec, n_envs: int = 1, num_threads: int = 1,
                 extension: Path | None = None, model_dir: Path | None = None):
        faults = [event for event in scenario.events if event.kind == 'three_phase_ground_fault']
        if scenario.map_id not in {'GRID118-A54','GRID33-K2','GRID33-K2-TIE'} or len(faults)>1:
            raise UnsupportedScenario('EnvPool requires IEEE118/33 with at most one fault')
        if scenario.initialization != 'map_default': raise UnsupportedScenario('EnvPool supports map_default initialization')
        if type(n_envs) is not int or n_envs<1 or type(num_threads) is not int or num_threads<1:
            raise ValueError('Positive integer pool size/thread count required')
        event = faults[0] if faults else None
        if scenario.map_id=='GRID118-A54' and event and (event.phase_resistance_ohm != .001 or event.ground_resistance_ohm != .01
                      or event.clear_mode != 'remove_fault_keep_lines'
                      or any(abs(t*10000-round(t*10000))>1e-7 for t in (event.on_s,event.off_s))):
            raise UnsupportedScenario('EnvPool fault requires inherited impedance and 100us event clock')
        if scenario.map_id.startswith('GRID33'):
            from .grid33 import Plant33
            preparation=Plant33(scenario)
            from .envpool_models33 import export33
            export=export33
            self.electrical_events=preparation.power_events+preparation.switch_events
        else:
            from .events118 import EventPlant118
            preparation=EventPlant118(scenario.events,n_envs=1,h=scenario.integration_s,
                dt=scenario.decision_s,fault_buses=(event.target if event else 69,),
                fault_on=event.on_s if event else 10.)
            export=export_model
            self.electrical_events=preparation.electrical_events
        preparation.scenario_events=scenario.events
        if scenario.map_id=="GRID118-A54": preparation.duration[:]=event.off_s-event.on_s if event else 0.
        c=preparation.circuit
        self.stage_times = sorted({t for e in self.electrical_events for t in (e.on_s,e.off_s) if t is not None})
        self.scenario = scenario
        self.control_indices = getattr(c,"control_indices",np.arange(c.ng))
        self.n_agents = len(self.control_indices)
        self.n_sources = c.ng
        self._operating_sources=np.ones(c.ng,bool)
        self.active_agents = np.ones(self.n_agents, bool)
        self.baseline = np.stack([c.baseline_M,c.baseline_D],axis=-1)[self.control_indices]
        self.voltage_base_v = getattr(c,"vref",22000.)
        self.initialization = 'power_flow_steady_33_two_VSG_fixed_frequency_external_grid' if scenario.map_id.startswith('GRID33') else 'power_flow_steady_all_vsg_Z0_equals_Z1'
        if scenario.map_id.startswith('GRID33'): self.map_manifest=c.manifest()
        self.duration = event.off_s-event.on_s if event else 0.
        self._circuit = c
        folder = model_dir or ROOT/'outputs/vsg_bench/envpool_models'
        folder.mkdir(parents=True,exist_ok=True)
        # Unique filenames avoid cache aliasing when preparation code changes.
        import tempfile
        with tempfile.NamedTemporaryFile(dir=folder,suffix='.bin',delete=False) as handle: temporary=Path(handle.name)
        temporary.unlink()
        try:
            export(preparation,temporary)
            sha = hashlib.sha256(temporary.read_bytes()).hexdigest()
            target = folder/(sha+'.bin')
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest()!=sha: raise ValueError('Model cache tampered')
                temporary.unlink()
            else: temporary.replace(target)
        finally: temporary.unlink(missing_ok=True)
        if extension is None:
            candidates = list((ROOT/'outputs/vsg_bench/envpool_build').glob('vsg_bench_envpool*.so'))
            if len(candidates)!=1: raise FileNotFoundError('Build independent vsg_bench/envpool_native extension first')
            extension = candidates[0]
        import json
        from .envpool_build import native_sources
        build_manifest = json.loads((extension.parent/'build_manifest.json').read_text())
        if (build_manifest['source_sha256']!=native_sources()
                or build_manifest['extension_file']!=extension.name
                or build_manifest['extension_sha256']!=hashlib.sha256(extension.read_bytes()).hexdigest()):
            raise ValueError('EnvPool extension/source build provenance differs; rebuild required')
        Spec, _, Pool = pool_types(extension)
        self.pool = Pool(Spec(Spec.gen_config(num_envs=n_envs,num_threads=num_threads,batch_size=n_envs,
            model_file=str(target.resolve()),h=scenario.integration_s,dt=scenario.decision_s,
            fault_on=event.on_s if event else 10.,duration=self.duration)))
        self.plant = SimpleNamespace(n_envs=n_envs,ng=c.ng,h=scenario.integration_s,dt=scenario.decision_s,circuit=c,
            power_events=preparation.power_events,switch_events=preparation.switch_events,active_events=set())
        self.plant.operating_mask = lambda: self._operating_sources.copy()
        self.runtime_manifest = dict(backend='EnvPool_AsyncEnvPool_CXX_SDIRK_SuperLU',
            model_file=str(target.resolve()),model_sha256=sha,extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
            num_threads=num_threads,scope='GRID118_and_GRID33_load_power_line_source_events_and_zero_or_one_fault_physics_only',
            auto_reset=False,reward='benchmark_modules',physical_actions='absolute_M_D',
            native_source_sha256=build_manifest['source_sha256'],
            archived_extension=build_manifest.get('archived_extension'))

    def _signals(self, info: dict) -> dict:
        if np.any(info['solver_error']): raise FloatingPointError('EnvPool electrical transition invalid')
        ids = np.asarray(info['env_id'],int)
        if not np.array_equal(ids,np.arange(self.plant.n_envs)): raise RuntimeError('Unexpected synchronous EnvPool slot order')
        self.plant.time = info['time'].copy()
        self.plant.theta = info['theta'].copy()
        self.plant.delta_omega = (info['frequency']-60)*2*np.pi
        self.plant.actual_open = info['actual_open'].copy()
        self.plant.first_slip = info['first_slip'].copy()
        self.plant.max_slip = info['max_slip'].copy()
        self.plant.mask = info['mask'].copy()
        raw = info['x'].reshape(self.plant.n_envs,-1,2)
        self.plant.x = raw[...,0]+1j*raw[...,1]
        from openmodelica_vsg.ieee118.network import OMEGA,BASE,VREF
        real = np.imag(self.plant.x*np.exp(1j*OMEGA*self.plant.time[:,None])).reshape(self.plant.n_envs,-1,3)
        current = real[:,self._circuit.gen_index]*np.sqrt(2/3)*getattr(self._circuit,"base",BASE)/self.voltage_base_v
        operating = info['operating'].astype(bool)
        if not np.all(operating==operating[0]): raise RuntimeError('Synchronized slots have different event state')
        self._operating_sources=operating[0].copy()
        self.active_agents = operating[0,self.control_indices].copy()
        self.stage_actual = info['stage_actual'].copy()
        now = float(self.plant.time[0])
        self.plant.active_events = {e.event_id for e in self.electrical_events
            if now>=e.on_s-1e-9 and (e.off_s is None or now<e.off_s-1e-9)
            and any(abs(t-e.on_s)<1e-9 and self.stage_actual[0,i]>=0 for i,t in enumerate(self.stage_times))}
        signals = {name:info[name].copy() for name in ('time','frequency','theta','power','voltage')}
        signals['source_voltage']=signals['voltage'][:,self._circuit.gen_buses].copy()
        signals.update(source_current_rms_a=np.sqrt(np.mean(current**2,axis=-1)),
            source_current_peak_a=np.abs(current).max(axis=-1),fault_active=info['mask']!=0,
            active_agents=operating.copy())
        if self.scenario.map_id.startswith('GRID33'): signals['control_indices']=self.control_indices.copy()
        return signals

    def reset(self) -> dict:
        _, info = self.pool.reset()
        return self._signals(info)

    def advance(self, parameters: np.ndarray) -> dict:
        values = np.asarray(parameters,dtype=np.float64)
        if (values.shape!=(self.plant.n_envs,self.n_agents,2) or not np.isfinite(values).all()
                or np.any(values[...,0]<=0) or np.any(values[...,1]<0)):
            raise ValueError('Invalid physical M/D action')
        values = np.where(self.active_agents[None,:,None],values,self.baseline[None])
        full=np.broadcast_to(np.stack([self._circuit.baseline_M,self._circuit.baseline_D],axis=-1),
                             (self.plant.n_envs,self.n_sources,2)).copy()
        full[:,self.control_indices]=values
        _, _, terminated, truncated, info = self.pool.step(full)
        if np.any(terminated|truncated): raise RuntimeError('Physics-only pool unexpectedly ended an episode')
        self.applied_parameters = values.copy()
        return self._signals(info)

    def _snapshot_contract(self) -> dict:
        from .checkpoint_state import electrical_source_hashes
        contract=dict(scenario_sha256=self.scenario.digest,model_sha256=self.runtime_manifest['model_sha256'],
            extension_sha256=self.runtime_manifest['extension_sha256'],
            native_source_sha256=self.runtime_manifest['native_source_sha256'],
            electrical_source_sha256=electrical_source_hashes(self.scenario.map_id),
            adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            num_envs=self.plant.n_envs)
        return contract

    def electrical_snapshot(self) -> dict:
        import torch
        return dict(version=1,engine='EnvPool_CXX_physics',contract=self._snapshot_contract(),
            slots=[torch.tensor(values,dtype=torch.float64) for values in self.pool._snapshot()],
            applied_parameters=torch.from_numpy(self.applied_parameters.copy()) if hasattr(self,'applied_parameters') else None)

    def restore_snapshot(self, snapshot: dict) -> dict:
        import torch
        expected=self._snapshot_contract()
        if (snapshot.get('version')!=1 or snapshot.get('engine')!='EnvPool_CXX_physics'
                or snapshot.get('contract')!=expected):
            raise ValueError('EnvPool physical snapshot contract differs')
        slots=snapshot.get('slots')
        if not isinstance(slots,list) or len(slots)!=self.plant.n_envs:
            raise ValueError('EnvPool snapshot slot count differs')
        values=[]
        for tensor in slots:
            if not isinstance(tensor,torch.Tensor) or tensor.dtype!=torch.float64 or tensor.ndim!=1 or not torch.isfinite(tensor).all():
                raise ValueError('EnvPool snapshot requires finite float64 vectors')
            values.append(tensor.detach().cpu().tolist())
        clocks=[row[6] for row in values if len(row)>=11]
        stages=[row[9] for row in values if len(row)>=11]
        if len(clocks)!=len(values) or max(clocks)-min(clocks)>1e-9 or len(set(stages))!=1:
            raise ValueError('Synchronized native snapshot clocks/stages differ')
        applied=snapshot.get('applied_parameters')
        if applied is not None:
            if (not isinstance(applied,torch.Tensor) or applied.dtype!=torch.float64
                    or tuple(applied.shape)!=(self.plant.n_envs,self.n_agents,2)
                    or not torch.isfinite(applied).all() or (applied[...,0]<=0).any() or (applied[...,1]<0).any()):
                raise ValueError('EnvPool applied parameters invalid')
        self.pool._restore(values)
        if applied is not None: self.applied_parameters=applied.detach().cpu().numpy().copy()
        elif hasattr(self,'applied_parameters'): del self.applied_parameters
        return self._signals(self.pool._observe())

    def event_log(self) -> list[dict]:
        faults = [dict(event_id=e.event_id,slot=i,target=e.target,on_s=e.on_s,
            clear_command_s=e.off_s,actual_open_s=self.plant.actual_open[i].tolist())
            for e in self.scenario.events if e.kind=='three_phase_ground_fault' for i in range(self.plant.n_envs)]
        transitions = []
        for slot in range(self.plant.n_envs):
            for e in self.electrical_events:
                for instant,active in ((e.on_s,True),(e.off_s,False)):
                    if instant is None: continue
                    index=self.stage_times.index(instant)
                    actual=self.stage_actual[slot,index]
                    if actual<0: continue
                    transitions.append(dict(event_id=e.event_id,slot=slot,kind=e.kind,target=e.target,
                        time_s=float(actual),active=active,nominal_delta_mw=e.amplitude if active else 0.,
                        contact_mode='finite_series_resistance' if e.kind in {'line_trip','source_trip'} else None,
                        open_resistance_ohm=e.open_resistance_ohm if e.kind in {'line_trip','source_trip'} else None))
        for slot in range(self.plant.n_envs):
            for e in self.scenario.events:
                if e.kind=='wind_trip' and self.plant.time[slot]>=e.on_s-1e-12:
                    transitions.append(dict(event_id=e.event_id,slot=slot,kind=e.kind,target=e.target,
                        time_s=e.on_s,active=True,device='GFL_wind',time_source='native_substep_exit_boundary'))
                if e.kind=='wind_power':
                    for instant,active in ((e.on_s,True),(e.off_s,False)):
                        if instant is not None and self.plant.time[slot]>=instant-1e-12:
                            transitions.append(dict(event_id=e.event_id,slot=slot,kind=e.kind,target=e.target,
                                time_s=instant,active=active,device='GFL_wind',ramp_s=e.ramp_s if active else 0.,
                                nominal_delta_mw=e.amplitude if active else 0.,
                                time_source='native_substep_command_boundary'))
        return faults+sorted(transitions,key=lambda row:row['time_s'])

    def close(self) -> None:
        self.pool.close()
