"""Benchmark adapter for the declared simplified SG/VSG39 map.

Scenario admission enables execution; numerical suite qualification remains a
separate requirement. Physical SG ratings and dynamic capability curves remain
unverified. Only the declared-limit initial point is admitted here.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from .envpool_mixed39 import NativeMixed39Prototype
from .envpool_backend import EnvPoolElectricalBackend
from .specs import ScenarioSpec
from .backends import UnsupportedScenario


class EnvPoolMixed39Backend(NativeMixed39Prototype):
    def __init__(self,scenario: ScenarioSpec,n_envs: int=1,num_threads: int=1,model_dir: Path | None=None):
        weak=scenario.map_id.startswith('WEAKGRID')
        if not weak and (scenario.map_id not in {'GRID39-K5','GRID9-G4'} or scenario.initialization!='declared_limits_prepared'):
            raise UnsupportedScenario('Mixed benchmark adapter needs GRID39-K5 with explicit prepared initial point')
        if scenario.integration_s>.0001+1e-12:
            raise UnsupportedScenario('Mixed benchmark map currently requires at most100us electrical integration')
        self.scenario=scenario
        super().__init__(scenario.events,n_envs,num_threads,scenario.integration_s,scenario.decision_s,model_dir,scenario.initialization,scenario.map_id)
        self._circuit=self.circuit;self.voltage_base_v=self.circuit.vref
        self.initialization=(f'{scenario.initialization}_fixed_frequency_external_grid_and_{self.n_agents}_ideal_VSG' if weak
            else f'declared_limits_prepared_classical_SG_governor_fixed_EMF_and_{self.n_agents}_ideal_VSG')
        self.map_manifest=self.circuit.metadata();self.map_manifest['executable_map_id']=scenario.map_id
        self.electrical_events=tuple(e for e in scenario.events if e.kind!='three_phase_ground_fault')
        self._operating_sources=np.ones(self.n_sources,bool);self.active_agents=np.ones(self.n_agents,bool)
        self.plant.circuit=self.circuit;self.plant.ng=self.n_sources
        self.plant.power_events=tuple(e for e in self.electrical_events if e.kind in {'load_z','source_power'})
        self.plant.switch_events=tuple(e for e in self.electrical_events if e.kind in {'line_trip','source_trip'})
        self.plant.active_events=set();self.plant.operating_mask=lambda:self._operating_sources.copy()
        self.duration=next((e.off_s-e.on_s for e in scenario.events if e.kind=='three_phase_ground_fault'),0.)
        self.runtime_manifest.update(backend='EnvPool_AsyncEnvPool_CXX_SG_governor_VSG_SDIRK_SuperLU',
            auto_reset=False,reward='benchmark_modules',physical_actions=f'{self.n_agents}_VSG_absolute_M_D_SG_fixed',
            scope='declared_simplified_SG_VSG_map_not_paper_parameter_reproduction')

    def _signals(self,info):
        # NativeGridBatch invokes this method on a metadata-only NativeSlotView.
        result=NativeMixed39Prototype._signals(self,info)
        self._operating_sources=self.operating[0].copy();self.active_agents=self.operating[0,self.control_indices].copy()
        self.plant.delta_omega=(result['frequency']-60)*2*np.pi
        now=float(self.plant.time[0])
        self.plant.active_events={e.event_id for e in self.electrical_events
            if now>=e.on_s-1e-9 and (e.off_s is None or now<e.off_s-1e-9)
            and self.stage_actual[0,self.stage_times.index(e.on_s)]>=0}
        return result

    def _snapshot_contract(self):
        contract=self.contract();contract['scenario_sha256']=self.scenario.digest
        contract['benchmark_adapter_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        for name in ('operating_limits.py','power_flow.py','cases.py','weak_grid.py'):
            contract['sources'][name]=hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
        return contract

    advance=EnvPoolElectricalBackend.advance
    electrical_snapshot=EnvPoolElectricalBackend.electrical_snapshot
    restore_snapshot=EnvPoolElectricalBackend.restore_snapshot
    event_log=EnvPoolElectricalBackend.event_log
