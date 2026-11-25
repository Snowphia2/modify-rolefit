"""Control interfaces; physical parameters are always distinguished from actions."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FixedController:
    m_factor: float = 1.
    d_factor: float = 1.

    def parameters(self, baseline: np.ndarray, n_envs: int) -> np.ndarray:
        if not np.isfinite([self.m_factor, self.d_factor]).all() or self.m_factor <= 0 or self.d_factor < 0:
            raise ValueError("Invalid fixed parameter factors")
        return np.broadcast_to(baseline*np.array([self.m_factor, self.d_factor]),
                               (n_envs, *baseline.shape)).copy()


class RelativeActionAdapter:
    """Exponentially scaled M/D, causal smoothing, resettable per environment."""
    def __init__(self, baseline: np.ndarray, n_envs: int, factor: float = 4., smoothing: float = .2):
        if factor < 1 or not 0 < smoothing <= 1:
            raise ValueError("Invalid action scale/smoothing")
        self.baseline = np.asarray(baseline)
        self.factor, self.smoothing = factor, smoothing
        self.command = np.zeros((n_envs, *self.baseline.shape))

    def reset(self) -> None:
        self.command.fill(0)

    def apply(self, action: np.ndarray) -> np.ndarray:
        if action.shape != self.command.shape or not np.isfinite(action).all():
            raise ValueError("Invalid policy action")
        self.command += self.smoothing*(np.clip(action, -1, 1)-self.command)
        return self.baseline*self.factor**self.command


@dataclass(frozen=True)
class AdaptiveBenchController:
    """Declared benchmark feedback, not an unspecified published controller.

    Sign(error*RoCoF) raises inertia while moving away from rated frequency;
    otherwise lowers inertia for recovery. D grows with local error magnitude.
    Deadbands suppress numerical equilibrium chatter. Exact exponential command
    filtering uses elapsed physical seconds and shared factor-four action bounds.
    """
    m_low: float = .25
    m_high: float = 4.
    d_low: float = 1.
    d_high: float = 4.
    frequency_deadband_hz: float = .005
    rocof_deadband_hz_s: float = .01
    damping_scale_hz: float = .1
    filter_tau_s: float = .05
    reference_hz: float = 60.
    method: str = "ADAPTIVE_BENCH_SIGN_ROCOF"

    def __post_init__(self):
        values=np.array([self.m_low,self.m_high,self.d_low,self.d_high,self.frequency_deadband_hz,
                         self.rocof_deadband_hz_s,self.damping_scale_hz,self.filter_tau_s,self.reference_hz])
        if not np.isfinite(values).all() or np.any(values<=0):
            raise ValueError('Adaptive control parameters must be finite and positive')
        if not .25<=self.m_low<=1<=self.m_high<=4 or not .25<=self.d_low<=self.d_high<=4:
            raise ValueError('Adaptive parameter bounds must fit the shared factor-four interval')

    def bind(self,baseline: np.ndarray,n_envs: int):
        return AdaptiveBenchRuntime(self,baseline,n_envs)


class AdaptiveBenchRuntime:
    def __init__(self,config: AdaptiveBenchController,baseline: np.ndarray,n_envs: int):
        self.config=config
        self.baseline=np.asarray(baseline)
        self.factors=np.ones((n_envs,*self.baseline.shape))
        self.previous=None

    def parameters(self,signals: dict) -> np.ndarray:
        from .signals import control_signals
        local=control_signals(signals)
        f=local['frequency'];now=local['time']
        live=local.get('active_agents',np.ones_like(f,bool))
        if f.shape!=self.factors.shape[:2] or not np.isfinite(f).all():
            raise ValueError('Adaptive controller source shape or measurement is invalid')
        if self.previous is None:
            self.previous=(now.copy(),f.copy())
            return self.baseline*self.factors
        dt=now-self.previous[0]
        if not np.isfinite(dt).all() or np.any(dt<=0):
            raise ValueError('Adaptive measurements require increasing physical times')
        c=self.config
        rocof=(f-self.previous[1])/dt[:,None]
        error=f-c.reference_hz
        decisive=(abs(error)>c.frequency_deadband_hz)&(abs(rocof)>c.rocof_deadband_hz_s)
        m=np.where(decisive,np.where(error*rocof>0,c.m_high,c.m_low),1.)
        d=c.d_low+(c.d_high-c.d_low)*np.minimum(abs(error)/c.damping_scale_hz,1.)
        target=np.stack([m,d],axis=-1)
        alpha=-np.expm1(-dt/c.filter_tau_s)
        self.factors+=alpha[:,None,None]*(target-self.factors)
        self.factors=np.where(live[...,None],self.factors,1.)
        self.previous=(now.copy(),f.copy())
        return self.baseline*self.factors


def load_selected_controller(path, map_id: str) -> FixedController | AdaptiveBenchController:
    """Read only a validation-selected eligible candidate for this map."""
    import json
    from pathlib import Path
    data=json.loads(Path(path).read_text())
    if data.get('selection_split')!='validation' or data.get('map_id')!=map_id:
        raise ValueError('Selected controller needs matching map and validation selection')
    chosen=data['controller']
    if data.get('method')=='ADAPTIVE_BENCH_SIGN_ROCOF':
        if not any(c.get('eligible') and c['controller']==chosen for c in data['candidates']):
            raise ValueError('Selected adaptive controller is not an eligible recorded candidate')
        return AdaptiveBenchController(**chosen)
    if not any(c.get('eligible',True) and c==chosen for c in data['candidates']):
        raise ValueError('Selected fixed controller is not an eligible recorded candidate')
    controller=FixedController(chosen['m_factor'],chosen['d_factor'])
    controller.parameters(np.ones((1,2)),1)
    return controller
