"""Independent original39 dense electrical backend on the real EnvPool pool.

Exported matrices retain the original circuit's state order. Runtime integration
is C++; Python prepares models and derives diagnostic currents from native state.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from openmodelica_vsg.marl.fault_plant import FaultPlant
from openmodelica_vsg.marl.plant import _LinearNetwork
from .operating39 import PeriodicFaultPlant39,read_circuit,ROOT
from .envpool_backend import archive,pool_types
from .envpool_build import native_sources
from .specs import ScenarioSpec


def source_slots():
    manifest,_,_,_=read_circuit()
    topology=json.loads((ROOT/'openmodelica_vsg/data/extracted/topology.json').read_text())['electrical']['vsg_connections']
    slots={}
    for source in topology:
        for bus in source['direct_measurement_buses']:
            if bus in slots:raise ValueError('Original39 source bus is ambiguous')
            slots[int(bus)]=manifest['machine_ids'].index(source['sid'])
    return slots


def validate_scenario(spec: ScenarioSpec):
    if spec.map_id!='GRID39-A10' or spec.initialization not in {'map_default','periodic_original39'}:
        raise ValueError('Dense EnvPool39 requires the original map and an explicit supported initial state')
    if spec.integration_s not in (.001,.0001,.00005,.000025,.0000125):
        raise ValueError('Dense original39 export supports registered 1ms-to12.5us precision steps')
    if sum(e.kind=='three_phase_ground_fault' for e in spec.events)>1 or any(e.kind not in {'three_phase_ground_fault','source_power','load_z'} for e in spec.events):
        raise ValueError('Dense original39 supports load/source-power events and zero or one inherited fault')
    for e in spec.events:
        if e.kind in {'source_power','load_z'}:
            if e.kind=='source_power' and e.target not in source_slots():raise ValueError('Original39 power event needs a verified direct source bus')
            if e.kind=='load_z' and (e.target not in range(1,40) or e.amplitude==0):
                raise ValueError('Original39 load event requires nonzero signed nominal MW at an existing bus')
            if any(abs(t*10000-round(t*10000))>1e-7 for t in (e.on_s,e.off_s) if t is not None):
                raise ValueError('Original39 source commands use the100us electrical event clock')
            continue
        if (e.target!=31 or e.phase_resistance_ohm!=.001 or e.ground_resistance_ohm!=.01
            or e.clear_mode!='remove_fault_keep_lines'
            or any(abs(t*10000-round(t*10000))>1e-7 for t in (e.on_s,e.off_s))):
            raise ValueError('Dense original39 fault requires bus31 and inherited impedance/contact clock')
    from .load39_reduction import validate_reduction_events
    validate_reduction_events(spec.events)


def export(plant,spec: ScenarioSpec,path: Path):
    fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
    commands=[e for e in spec.events if e.kind=='source_power']
    times=sorted({t for e in spec.events if e.kind in {'source_power','load_z'} for t in (e.on_s,e.off_s) if t is not None})
    arrays=dict(kind=[1],ng=[10],nb=[39],nx=[plant.state_dim],h=[plant.h],dt=[plant.dt],
        integration_s=[plant.h],decision_s=[plant.dt],fault_on=[fault.on_s if fault else 10.],
        fault_duration=[fault.off_s-fault.on_s if fault else 0.],fault_buses=[31],stage_times=times,
        pset=plant.pset_w,baseline_M=plant.baseline_M,baseline_D=plant.baseline_D)
    if hasattr(plant,'periodic_point'):
        p=plant.periodic_point
        arrays.update(periodic_initial_x=p.state_phasor.imag,periodic_initial_theta=p.theta,
            periodic_initial_omega=np.full(10,p.delta_omega))
    slots=source_slots()
    for index,time in enumerate(times,1):
        setpoint=plant.pset_w.copy()
        for e in commands:
            if time>=e.on_s and (e.off_s is None or time<e.off_s):setpoint[slots[e.target]]+=e.amplitude*1e6
        arrays[f'stage{index}_pset']=setpoint
    fields=('f','g_start','g_end','bias','x0','u0','y0','c','d','current_index','source_voltage_index',
        'node_voltage_index','g_start_cos','g_end_cos')
    for (mask,step),net in plant.networks.items():
        prefix=f'n{mask}_{round(step*1e10)}_'
        for name in fields:arrays[prefix+name]=getattr(net,name)
        arrays[prefix+'fault_index']=[net.output_names.index(f'nodeVoltage[{k}]') for k in (100,101,102)]
    for stage,networks in enumerate(getattr(plant,'stage_networks',[])):
        if networks is plant.networks:continue
        for (mask,step),net in networks.items():
            prefix=f'stage{stage}_n{mask}_{round(step*1e10)}_'
            for name in fields:arrays[prefix+name]=getattr(net,name)
            arrays[prefix+'fault_index']=[net.output_names.index(f'nodeVoltage[{k}]') for k in (100,101,102)]
    archive(path,arrays)


def refine_networks(plant,h):
    """Export fine harmonic transitions while preserving the original matrices."""
    if h>=.0001:return
    manifest,_,_,_=read_circuit()
    names=(plant.networks[0,.0001].state_names,plant.networks[0,.0001].input_names,plant.networks[0,.0001].output_names)
    for mask in range(8):
        path=ROOT/'openmodelica_vsg/build/marl_fault'/manifest['scenarios'][str(mask)]['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['scenarios'][str(mask)]['sha256']:
            raise ValueError('Fine original39 contact matrix digest differs')
        plant.networks[mask,h]=_LinearNetwork(path,h,names,np.array(manifest['voltage_node_indices']),'harmonic_foh')
    plant.h=h


class Native39Backend:
    def __init__(self,scenario: ScenarioSpec,n_envs: int=1,num_threads: int=1,model_dir: Path | None=None):
        validate_scenario(scenario)
        if type(n_envs) is not int or n_envs<1 or type(num_threads) is not int or num_threads<1:
            raise ValueError('Positive native39 pool size and threads required')
        cls=PeriodicFaultPlant39 if scenario.initialization=='periodic_original39' else FaultPlant
        fault=next((e for e in scenario.events if e.kind=='three_phase_ground_fault'),None)
        preparation=cls(1,h=max(.0001,scenario.integration_s),dt=scenario.decision_s,fault_on=fault.on_s if fault else 10.)
        refine_networks(preparation,scenario.integration_s)
        from .load39_networks import prepare
        preparation.stage_networks,load_records=prepare(preparation,scenario)
        self.scenario=scenario;self.n_agents=self.n_sources=10;self.control_indices=np.arange(10)
        self.baseline=np.stack([preparation.baseline_M,preparation.baseline_D],axis=-1)
        self.voltage_base_v=22000.;self.active_agents=np.ones(10,bool)
        self._operating_sources=np.ones(10,bool)
        self.electrical_events=tuple(e for e in scenario.events if e.kind in {'source_power','load_z'})
        self.stage_times=sorted({t for e in self.electrical_events for t in (e.on_s,e.off_s) if t is not None})
        self._circuit=SimpleNamespace(ng=10,baseline_M=preparation.baseline_M,baseline_D=preparation.baseline_D,
            external_indices=np.array([],int),nl=47)
        self.initialization='periodic_original39_common_frequency_droop_balance' if hasattr(preparation,'periodic_point') else 'source_startup_candidate'
        self.duration=fault.off_s-fault.on_s if fault else 0.;self.networks=preparation.networks
        self.stage_networks=preparation.stage_networks
        self.map_manifest=preparation.periodic_point.metadata() if hasattr(preparation,'periodic_point') else dict(buses=39,agents=10,initialization=self.initialization)
        if load_records:self.map_manifest=dict(self.map_manifest,load_stage_matrices=load_records)
        folder=model_dir or ROOT/'outputs/vsg_bench/envpool_models39';folder.mkdir(parents=True,exist_ok=True)
        import tempfile
        with tempfile.NamedTemporaryFile(dir=folder,suffix='.bin',delete=False) as f:temporary=Path(f.name)
        temporary.unlink()
        try:
            export(preparation,scenario,temporary);sha=hashlib.sha256(temporary.read_bytes()).hexdigest();target=folder/(sha+'.bin')
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest()!=sha:raise ValueError('Native39 model cache changed')
                temporary.unlink()
            else:temporary.replace(target)
        finally:temporary.unlink(missing_ok=True)
        directory=ROOT/'outputs/vsg_bench/envpool_build'
        manifest=json.loads((directory/'build_manifest.json').read_text())
        extension=directory/manifest['extension_file']
        if manifest['source_sha256']!=native_sources() or manifest['extension_sha256']!=hashlib.sha256(extension.read_bytes()).hexdigest():
            raise ValueError('Native39 extension/source identity differs; rebuild required')
        Spec,_,Pool=pool_types(extension)
        self.pool=Pool(Spec(Spec.gen_config(model_file=str(target.resolve()),num_envs=n_envs,num_threads=num_threads,
            batch_size=n_envs,h=scenario.integration_s,dt=scenario.decision_s,fault_on=fault.on_s if fault else 10.,duration=self.duration)))
        self.plant=SimpleNamespace(n_envs=n_envs,ng=10,h=scenario.integration_s,dt=scenario.decision_s,
            state_dim=preparation.state_dim,baseline_M=preparation.baseline_M,baseline_D=preparation.baseline_D,
            circuit=self._circuit,active_events=set(),power_events=self.electrical_events,switch_events=())
        self.plant.operating_mask=lambda:self._operating_sources.copy()
        self.runtime_manifest=dict(backend='EnvPool_AsyncEnvPool_CXX_original39_dense_harmonic_FOH',
            model_file=str(target.resolve()),model_sha256=sha,extension_sha256=manifest['extension_sha256'],
            native_source_sha256=manifest['source_sha256'],num_threads=num_threads,auto_reset=False)

    def _signals(self,info):
        if np.any(info['solver_error']):raise FloatingPointError('Native39 physical transition invalid')
        if not np.array_equal(info['env_id'],np.arange(self.plant.n_envs)):raise ValueError('Native39 slot order differs')
        for name in ('time','theta','actual_open','first_slip','max_slip','mask'):setattr(self.plant,name,np.array(info[name],copy=True))
        self.plant.delta_omega=(info['frequency']-60)*2*np.pi
        self.plant.x=info['x'][:,:self.plant.state_dim].copy()
        self.stage_actual=info['stage_actual'].copy()
        now=float(self.plant.time[0])
        self.plant.active_events={e.event_id for e in self.electrical_events if now>=e.on_s-1e-9 and (e.off_s is None or now<e.off_s-1e-9)}
        current=np.empty((self.plant.n_envs,10,3));source_voltage=np.empty((self.plant.n_envs,10))
        u=FaultPlant._source_voltage(self.plant.theta)
        for mask in np.unique(self.plant.mask):
            ids=np.flatnonzero(self.plant.mask==mask)
            stage=sum(now>=t-1e-9 for t in self.stage_times)
            networks=self.stage_networks[stage] if self.stage_networks else self.networks
            net=networks[int(mask),self.plant.h]
            y=(self.plant.x[ids]-net.x0)@net.c.T+(u[ids]-net.u0)@net.d.T+net.y0
            current[ids]=y[:,net.current_index].reshape(-1,10,3)
            v=y[:,net.source_voltage_index].reshape(-1,10,3)
            source_voltage[ids]=np.sqrt(np.sum((v-np.roll(v,-1,axis=2))**2,axis=2)/3)
        signals={name:np.array(info[name],copy=True) for name in ('time','frequency','theta','power','voltage')}
        signals.update(source_voltage=source_voltage,source_current_rms_a=np.sqrt(np.mean(current**2,axis=-1)),
            source_current_peak_a=abs(current).max(axis=-1),fault_active=info['mask']!=0,
            active_agents=np.ones((self.plant.n_envs,10),bool))
        if any(not np.isfinite(v).all() for v in signals.values()):raise FloatingPointError('Native39 observation nonfinite')
        return signals

    def reset(self):
        _,info=self.pool.reset();return self._signals(info)

    def advance(self,parameters):
        values=np.asarray(parameters,float)
        if values.shape!=(self.plant.n_envs,10,2) or not np.isfinite(values).all() or np.any(values[...,0]<=0) or np.any(values[...,1]<0):
            raise ValueError('Native39 physical M/D shape or values invalid')
        _,_,term,trunc,info=self.pool.step(values)
        if np.any(term|trunc):raise RuntimeError('Native39 physics pool ended unexpectedly')
        self.applied_parameters=values.copy();return self._signals(info)

    def _contract(self):
        _,_,matrix_sha,manifest_sha=read_circuit()
        return dict(scenario_sha256=self.scenario.digest,n_envs=self.plant.n_envs,runtime=self.runtime_manifest,
            adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),matrix_sha256=matrix_sha,
            original_manifest_sha256=manifest_sha,operating_source_sha256=hashlib.sha256((Path(__file__).parent/'operating39.py').read_bytes()).hexdigest())

    def electrical_snapshot(self):
        return dict(version=1,engine='EnvPool_CXX_physics',contract=self._contract(),
            slots=[torch.tensor(v,dtype=torch.float64) for v in self.pool._snapshot()],
            applied_parameters=torch.from_numpy(self.applied_parameters.copy()) if hasattr(self,'applied_parameters') else None)

    def _snapshot_contract(self):return self._contract()

    def restore_snapshot(self,snapshot):
        if snapshot.get('version')!=1 or snapshot.get('engine')!='EnvPool_CXX_physics' or snapshot.get('contract')!=self._contract():
            raise ValueError('Native39 snapshot contract differs')
        slots=snapshot.get('slots')
        if not isinstance(slots,list) or len(slots)!=self.plant.n_envs or any(not isinstance(v,torch.Tensor)
            or v.dtype!=torch.float64 or v.ndim!=1 or not torch.isfinite(v).all() for v in slots):
            raise ValueError('Native39 snapshot requires finite float64 slot vectors')
        applied=snapshot.get('applied_parameters')
        if applied is not None and (not isinstance(applied,torch.Tensor) or applied.dtype!=torch.float64
            or tuple(applied.shape)!=(self.plant.n_envs,10,2) or not torch.isfinite(applied).all()
            or (applied[...,0]<=0).any() or (applied[...,1]<0).any()):raise ValueError('Native39 applied parameters invalid')
        self.pool._restore([v.cpu().tolist() for v in slots])
        if applied is not None:self.applied_parameters=applied.cpu().numpy().copy()
        elif hasattr(self,'applied_parameters'):del self.applied_parameters
        return self._signals(self.pool._observe())

    def event_log(self):
        return [dict(event_id=e.event_id,slot=i,target=e.target,on_s=e.on_s,clear_command_s=e.off_s,
            actual_open_s=self.plant.actual_open[i].tolist()) for e in self.scenario.events if e.kind=='three_phase_ground_fault' for i in range(self.plant.n_envs)]+[
            dict(event_id=e.event_id,slot=slot,kind=e.kind,target=e.target,time_s=float(self.stage_actual[slot,self.stage_times.index(t)]),
                active=active,nominal_delta_mw=e.amplitude if active else 0.)
            for slot in range(self.plant.n_envs) for e in self.electrical_events for t,active in ((e.on_s,True),(e.off_s,False))
            if t is not None and self.stage_actual[slot,self.stage_times.index(t)]>=0]

    def close(self):self.pool.close()
