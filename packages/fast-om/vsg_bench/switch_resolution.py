"""Deterministic integration boundaries for finite-resistance switching layers.

No device ramp or stored-state reset is introduced. An L/R layer is sampled
with initial step tau/100, geometrically growing integer-picosecond intervals
through1000*tau, capped at one tenth of the decision interval.
"""
from __future__ import annotations
import math
import numpy as np


def refinement_times(plant) -> tuple[float,...]:
    c=plant.circuit;times=set()
    for event in plant.switch_events:
        if event.kind=='line_trip':index=c.nb+event.target-1
        else:index=int(c.gen_index[np.flatnonzero(c.gen_buses==event.target-1)[0]])
        inductance=float(c.e[3*index]*c.zref)
        tau=inductance/event.open_resistance_ohm
        if tau<=0:continue
        width=min(plant.dt/10,1000*tau)
        initial_ticks=max(1,math.ceil(tau/100/1e-12));limit_ticks=math.ceil(width/1e-12)
        for command in (event.on_s,event.off_s):
            if command is None:continue
            elapsed=0;step=initial_ticks
            while elapsed<limit_ticks:
                elapsed=min(limit_ticks,elapsed+step);times.add(command+elapsed*1e-12)
                step=max(step+1,math.ceil(step*1.2))
    return tuple(sorted(times))
