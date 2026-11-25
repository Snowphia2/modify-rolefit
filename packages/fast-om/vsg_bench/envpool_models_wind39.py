"""GFL model arrays shared by prototype probes and benchmark execution."""
import numpy as np


def wind_arrays(circuit,exit_times,events=()):
    from .wind_probe_events import power_schedule
    c=circuit
    voltage=np.sqrt(2/3)*c.vref*abs(c.v0[c.wind_buses])
    p=c.wind_power_mva.real*1e6;q=c.wind_power_mva.imag*1e6
    initial=np.stack([p,np.angle(c.v0[c.wind_buses])-np.pi/2,np.zeros(8),voltage,
        np.zeros(8),2*p/(3*voltage),-2*q/(3*voltage)],axis=-1)
    return dict(wind_buses=c.wind_buses,wind_initial=initial,wind_rated_va=c.wind_rated_mva*1e6,
        wind_pref_w=p,wind_available_w=p,wind_q_var=q,wind_exit_s=np.asarray(exit_times),
        wind_power_schedule=power_schedule(c,events))
