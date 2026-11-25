"""Declared swing/droop conversions, independent of any simulator action bounds."""
from __future__ import annotations
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SwingBase:
    rated_va: float
    frequency_hz: float = 60.
    controller_power_w: float = 1e9

    def __post_init__(self):
        if any(not math.isfinite(x) or x<=0 for x in (self.rated_va,self.frequency_hz,self.controller_power_w)):
            raise ValueError('Swing base quantities must be finite and positive')

    @property
    def omega(self):return 2*math.pi*self.frequency_hz

    def m_from_h(self,h_s: float) -> float:
        if not math.isfinite(h_s) or h_s<=0:raise ValueError('Inertia H must be finite and positive')
        return 2*h_s*self.rated_va/(self.omega*self.controller_power_w)

    def h_from_m(self,m: float) -> float:
        if not math.isfinite(m) or m<=0:raise ValueError('Swing M must be finite and positive')
        return m*self.omega*self.controller_power_w/(2*self.rated_va)

    def d_from_droop(self,droop_fraction: float) -> float:
        if not math.isfinite(droop_fraction) or droop_fraction<=0:raise ValueError('Droop fraction must be finite and positive')
        return self.rated_va/(droop_fraction*self.omega*self.controller_power_w)

    def droop_from_d(self,d: float) -> float:
        if not math.isfinite(d) or d<=0:raise ValueError('Droop-equivalent D must be finite and positive')
        return self.rated_va/(d*self.omega*self.controller_power_w)

    def metadata(self):
        return dict(rated_va=self.rated_va,reference_hz=self.frequency_hz,controller_power_w=self.controller_power_w,
            equation='M*d_deltaOmega_dt=deltaP/controller_power_w-D*deltaOmega',
            m_from_h='2*H*rated_va/(omega0*controller_power_w)',
            d_from_droop='rated_va/(droop_fraction*omega0*controller_power_w)',
            scope='D_is_total_linear_frequency_feedback_droop_equivalent_not_separately_identified_physical_damping')
