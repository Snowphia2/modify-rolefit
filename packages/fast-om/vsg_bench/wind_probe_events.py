"""Shared electrical-event contract for coupled wind-grid prototype probes."""
from pathlib import Path
import json
from .specs import EventSpec

SUPPORTED={'load_z','source_power','source_trip','line_trip','three_phase_ground_fault','wind_trip','wind_power'}


def read_events(path: Path | None) -> tuple[EventSpec,...]:
    if path is None:return ()
    data=json.loads(path.read_text())
    rows=data['events'] if isinstance(data,dict) else data
    if not isinstance(rows,list):raise ValueError('Wind probe events must be a list')
    return tuple(EventSpec(**row) for row in rows)


def validate_events(events: tuple[EventSpec,...],end_s: float) -> None:
    if len({e.event_id for e in events})!=len(events):raise ValueError('Duplicate wind probe event IDs')
    for e in events:
        if e.kind not in SUPPORTED:raise ValueError('Unsupported wind-grid electrical event')
        if e.on_s<=0 or e.on_s>=end_s or (e.off_s is not None and e.off_s>=end_s):
            raise ValueError('Wind probe needs event and clearing inside observed horizon')
        if e.kind=='wind_power' and e.on_s+e.ramp_s>=end_s:
            raise ValueError('Wind ramp must finish inside observed horizon')


def split_events(events,legacy_exit=None,legacy_slot=2):
    """Keep GFL exits distinct from colocated SG/VSG source contact events."""
    exits=[-1.]*8
    for e in events:
        if e.kind=='wind_trip':
            if exits[e.target-1]>=0:raise ValueError('Repeated exit of the same wind device')
            exits[e.target-1]=e.on_s
    if legacy_exit is not None:
        if exits[legacy_slot-1]>=0:raise ValueError('Duplicate legacy and explicit wind exit')
        exits[legacy_slot-1]=legacy_exit
    return tuple(e for e in events if e.kind not in {'wind_trip','wind_power'}),exits


def power_schedule(circuit,events):
    """Validate delta commands against declared availability; reject silent clipping."""
    import numpy as np
    rows=[]
    for e in events:
        if e.kind!='wind_power':continue
        slot=e.target-1;base=circuit.wind_power_mva[slot].real*1e6
        final=base+e.amplitude*1e6
        if final<0 or final>base:
            raise ValueError('Wind power command exceeds nonnegative declared availability; upward reserve is not declared')
        rows.append([slot,e.on_s,-1. if e.off_s is None else e.off_s,e.amplitude*1e6,e.ramp_s])
    rows.sort(key=lambda row:(row[0],row[1]))
    for previous,current in zip(rows,rows[1:]):
        if previous[0]==current[0] and (previous[2]<0 or previous[2]>current[1]):
            raise ValueError('Overlapping power commands for one wind device')
    return np.asarray(rows,float).reshape(-1,5)


def power_commands(circuit,events,time):
    import numpy as np
    t=np.asarray(time,float)
    result=np.broadcast_to(circuit.wind_power_mva.real*1e6,t.shape+(8,)).copy()
    for slot,on,off,delta,ramp in power_schedule(circuit,events):
        active=(t>=on-1e-12)&((off<0)|(t<off-1e-12))
        weight=np.clip((t-on)/ramp,0,1) if ramp else np.ones_like(t)
        result[...,int(slot)]+=np.where(active,delta*weight,0.)
    return result
