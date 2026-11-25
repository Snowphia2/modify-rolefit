"""Select a supported C++ physical implementation without Python fallback."""
from __future__ import annotations
from pathlib import Path
from .specs import ScenarioSpec


def native_backend(scenario: ScenarioSpec,n_envs: int=1,num_threads: int=1,model_dir: Path | None=None):
    if scenario.map_id=='GRID39-Y8':
        from .envpool_wind39_adapter import EnvPoolWind39Backend
        return EnvPoolWind39Backend(scenario,n_envs,num_threads,model_dir)
    if scenario.map_id in {'GRID39-K5','GRID9-G4'} or scenario.map_id.startswith('WEAKGRID'):
        from .envpool_mixed39_adapter import EnvPoolMixed39Backend
        return EnvPoolMixed39Backend(scenario,n_envs,num_threads,model_dir)
    if scenario.map_id=='GRID39-A10':
        from .envpool39 import Native39Backend
        return Native39Backend(scenario,n_envs,num_threads,model_dir)
    from .envpool_backend import EnvPoolElectricalBackend
    return EnvPoolElectricalBackend(scenario,n_envs,num_threads,model_dir=model_dir)
