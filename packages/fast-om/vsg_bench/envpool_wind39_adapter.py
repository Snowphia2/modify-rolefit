"""Wind39 execution adapter; long-horizon numerical qualification is separate.

Eight storage VSGs receive M/D actions. Two SGs remain fixed. Eight GFL
wind devices have independent diagnostics and device-indexed exits.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from .backends import UnsupportedScenario
from .envpool_mixed39 import NativeMixed39Prototype
from .envpool_mixed39_adapter import EnvPoolMixed39Backend
from .envpool_models_wind39 import wind_arrays
from .wind39 import Wind39Circuit
from .wind_probe_events import validate_events,split_events,power_commands


class EnvPoolWind39Backend(EnvPoolMixed39Backend):
    def __init__(self,scenario,n_envs=1,num_threads=1,model_dir=None):
        if scenario.map_id!='GRID39-Y8' or scenario.initialization!='wind39_declared_pll_prepared':
            raise UnsupportedScenario('Wind39 needs its explicit prepared PLL initial point')
        if scenario.integration_s>.0001+1e-12:
            raise UnsupportedScenario('Wind39 requires at most100us integration; event-specific qualification required')
        validate_events(scenario.events,scenario.task.end_s)
        electrical,exits=split_events(scenario.events)
        self.scenario=scenario;c=Wind39Circuit()
        NativeMixed39Prototype.__init__(self,electrical,n_envs,num_threads,scenario.integration_s,
            scenario.decision_s,model_dir,'declared_limits_prepared',scenario.map_id,
            circuit=c,extra_arrays=wind_arrays(c,exits,scenario.events))
        self.events=tuple(scenario.events)
        self._circuit=c;self.voltage_base_v=c.vref
        self.initialization=scenario.initialization
        self.map_manifest=c.metadata();self.map_manifest['executable_map_id']=scenario.map_id
        self.map_manifest['execution_adapter_available']=True
        self.map_manifest['full_scenario_numerical_qualification']=False
        self.electrical_events=tuple(e for e in electrical if e.kind!='three_phase_ground_fault')
        self._operating_sources=np.ones(self.n_sources,bool);self.active_agents=np.ones(self.n_agents,bool)
        self.plant.circuit=c;self.plant.ng=self.n_sources
        self.plant.power_events=tuple(e for e in self.electrical_events if e.kind in {'load_z','source_power'})
        self.plant.switch_events=tuple(e for e in self.electrical_events if e.kind in {'line_trip','source_trip'})
        self.plant.active_events=set();self.plant.operating_mask=lambda:self._operating_sources.copy()
        self.duration=next((e.off_s-e.on_s for e in electrical if e.kind=='three_phase_ground_fault'),0.)
        self.runtime_manifest.update(backend='EnvPool_AsyncEnvPool_CXX_SG_VSG_GFL_PLL',
            auto_reset=False,reward='benchmark_modules',physical_actions='8_storage_VSG_absolute_M_D_2SG_fixed',
            qualification='short_recorded_probes_only_full_suite_pending',wind_device_exits=exits,
            scope='declared_wind_grid_model_not_exact_paper_reproduction')

    def _signals(self,info):
        result=EnvPoolMixed39Backend._signals(self,info)
        for key in ('wind_power','wind_reactive','wind_frequency','wind_current_rms','wind_current_peak'):
            result[key]=np.asarray(info[key]).copy()
        result['wind_state']=np.asarray(info['wind_state']).reshape(self.n_envs,8,7).copy()
        result['wind_power_command_w']=power_commands(self.circuit,self.scenario.events,self.plant.time)
        result['wind_operating']=np.stack([self.plant.time<instant-1e-12 if instant>=0
            else np.ones(self.n_envs,bool) for instant in self.runtime_manifest['wind_device_exits']],axis=-1)
        if any(not np.isfinite(value).all() for value in result.values()):
            raise FloatingPointError('Wind39 diagnostics nonfinite')
        return result

    def _snapshot_contract(self):
        contract=EnvPoolMixed39Backend._snapshot_contract(self)
        for name in ('wind39.py','wind_probe_events.py','envpool_models_wind39.py','envpool_wind39_adapter.py'):
            contract['sources'][name]=hashlib.sha256((Path(__file__).parent/name).read_bytes()).hexdigest()
        return contract
