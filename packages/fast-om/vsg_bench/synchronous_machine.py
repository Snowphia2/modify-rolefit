"""Declared classical SG rotor plus first-order mechanical-power governor.

This component has independent mechanical dynamics and fixed internal EMF.
Network coupling, excitation, flux decay and PSS need separate map validation.
"""
from __future__ import annotations
from dataclasses import asdict,dataclass
import math
import numpy as np
from scipy.integrate import solve_ivp
from .units import SwingBase


@dataclass(frozen=True)
class ClassicalGovernorConfig:
    rated_va: float=500e6
    inertia_h_s: float=4.
    droop_fraction: float=.05
    governor_tau_s: float=.4
    damping_pu: float=1.
    frequency_hz: float=60.
    minimum_power_w: float=0.
    maximum_power_w: float=800e6

    def __post_init__(self):
        values=(self.rated_va,self.inertia_h_s,self.droop_fraction,self.governor_tau_s,self.frequency_hz)
        if any(not math.isfinite(v) or v<=0 for v in values):raise ValueError('SG physical bases and time constants must be positive')
        if (not all(math.isfinite(v) for v in (self.damping_pu,self.minimum_power_w,self.maximum_power_w))
            or self.damping_pu<0 or self.minimum_power_w<0 or self.maximum_power_w<=self.minimum_power_w):
            raise ValueError('SG damping and mechanical-power limits invalid')

    @property
    def omega0(self):return 2*math.pi*self.frequency_hz
    @property
    def inertia_w_s_per_rad(self):return 2*self.inertia_h_s*self.rated_va/self.omega0
    @property
    def governor_w_per_rad_s(self):return self.rated_va/(self.droop_fraction*self.omega0)
    @property
    def damping_w_per_rad_s(self):return self.damping_pu*self.rated_va/self.omega0

    def metadata(self):
        return dict(config=asdict(self),role='uncontrolled_synchronous_machine',
            fidelity='classical_fixed_EMF_rotor_and_first_order_limited_governor',
            dynamic_states=['unwrapped_rotor_angle_rad','frequency_offset_rad_s','mechanical_power_w'],
            governor_frequency_feedback_w_per_rad_s=self.governor_w_per_rad_s,
            damping_w_per_rad_s=self.damping_w_per_rad_s,
            control_mass_w_s_per_rad=self.inertia_w_s_per_rad,
            emf='fixed_magnitude_network_interface_required',excitation='not_modeled',PSS='not_modeled',
            excludes=['flux_decay','turbine_multistage','current_limiting','mixed_network_already_qualified'])


def derivative(state,config: ClassicalGovernorConfig,electrical_power_w: float,reference_power_w: float):
    state=np.asarray(state,float)
    if state.shape!=(3,) or not np.isfinite(state).all() or not np.isfinite([electrical_power_w,reference_power_w]).all():
        raise ValueError('SG requires finite three-state rotor/governor and power inputs')
    _,w,mechanical=state
    target=np.clip(reference_power_w-config.governor_w_per_rad_s*w,config.minimum_power_w,config.maximum_power_w)
    return np.array([config.omega0+w,
        (mechanical-electrical_power_w-config.damping_w_per_rad_s*w)/config.inertia_w_s_per_rad,
        (target-mechanical)/config.governor_tau_s])


def advance(state,config: ClassicalGovernorConfig,electrical_power_w: float,reference_power_w: float,dt: float):
    if not math.isfinite(dt) or dt<=0:raise ValueError('SG integration period must be positive')
    derivative(state,config,electrical_power_w,reference_power_w)
    result=solve_ivp(lambda t,y:derivative(y,config,electrical_power_w,reference_power_w),(0.,dt),state,
        method='DOP853',rtol=1e-10,atol=[1e-11,1e-11,1e-3])
    if not result.success or not np.isfinite(result.y[:,-1]).all():raise FloatingPointError('SG rotor/governor transition invalid')
    return result.y[:,-1]


def modelica(config: ClassicalGovernorConfig,reference_w: float=500e6,delta_electrical_w: float=100e6,event_s: float=1.):
    if not config.minimum_power_w<=reference_w<=config.maximum_power_w or not np.isfinite([delta_electrical_w,event_s]).all() or event_s<0:
        raise ValueError('SG probe requires feasible initial mechanical power and finite event')
    return f'''within SGGovernorBench;
model StepProbe
  parameter Real omega0={config.omega0:.17g};
  parameter Real mass={config.inertia_w_s_per_rad:.17g};
  parameter Real damping={config.damping_w_per_rad_s:.17g};
  parameter Real gain={config.governor_w_per_rad_s:.17g};
  parameter Real tau={config.governor_tau_s:.17g};
  Real theta(start=0,fixed=true);
  Real deltaOmega(start=0,fixed=true);
  Real mechanicalPower(start={reference_w:.17g},fixed=true);
  Real targetPower;
  Real electricalPower;
  output Real frequency;
equation
  electricalPower={reference_w:.17g}+(if time>={event_s:.17g} then {delta_electrical_w:.17g} else 0);
  targetPower=min({config.maximum_power_w:.17g},max({config.minimum_power_w:.17g},{reference_w:.17g}-gain*deltaOmega));
  der(theta)=omega0+deltaOmega;
  mass*der(deltaOmega)=mechanicalPower-electricalPower-damping*deltaOmega;
  tau*der(mechanicalPower)=targetPower-mechanicalPower;
  frequency={config.frequency_hz:.17g}+deltaOmega/(2*Modelica.Constants.pi);
end StepProbe;
'''
