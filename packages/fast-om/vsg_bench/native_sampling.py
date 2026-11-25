"""Right-limit sampling of native CSV event groups without changing raw files."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .specs import ScenarioSpec


def read_native_csv(path,spec: ScenarioSpec,event_tolerance_s=1e-8):
    data=pd.read_csv(path,float_precision="round_trip")
    times=data['time'].to_numpy(copy=True)
    duplicate_times=np.unique(times[data['time'].duplicated(keep=False).to_numpy()])
    boundaries=sorted({t for e in spec.events for t in (e.on_s,e.off_s) if t is not None})
    alignment=[]
    for original in duplicate_times:
        if not boundaries:break
        boundary=min(boundaries,key=lambda t:abs(t-original))
        if 0<abs(original-boundary)<=event_tolerance_s:
            # Snap only repeated pre/post-event groups. A nearby continuous
            # trajectory sample must never be folded into the switching instant.
            times[times==original]=boundary
            alignment.append(dict(native_event_group_s=float(original),command_s=boundary))
    data['time']=times
    return data.drop_duplicates('time',keep='last').sort_values('time'),alignment
