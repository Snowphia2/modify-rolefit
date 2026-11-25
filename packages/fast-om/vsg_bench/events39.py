"""Independent Python reference for source commands on the original39 network."""
from __future__ import annotations
import numpy as np
from .operating39 import PeriodicFaultPlant39
from .envpool39 import validate_scenario,source_slots,refine_networks


class EventPlant39(PeriodicFaultPlant39):
    def __init__(self,spec,n_envs=1):
        validate_scenario(spec)
        if spec.initialization!='periodic_original39':raise ValueError('Event reference requires explicit periodic39 initialization')
        self.events=tuple(e for e in spec.events if e.kind in {'source_power','load_z'})
        self.slots=source_slots();self.active_events=set();self.actual_log=[]
        fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
        super().__init__(n_envs,h=max(spec.integration_s,.0001),dt=spec.decision_s,fault_on=fault.on_s if fault else 10.)
        refine_networks(self,spec.integration_s)
        from .load39_networks import prepare
        self.stage_times=sorted({t for e in self.events for t in (e.on_s,e.off_s) if t is not None})
        self.base_networks=self.networks
        self.stage_networks,self.load_records=prepare(self,spec)
        self.initial_pset=self.pset_w.copy()
        self.duration[:]=fault.off_s-fault.on_s if fault else 0.

    def reset(self,indices=None,durations=None):
        if hasattr(self,'base_networks'):self.networks=self.base_networks
        if hasattr(self,'initial_pset'):self.pset_w[:]=self.initial_pset
        self.active_events=set();self.actual_log=[]
        signals=super().reset(indices,durations)
        if hasattr(self,'initial_pset'):self.power_events()
        return signals

    def power_events(self):
        # Fixed synchronous vector reference. Production batching is native.
        if not np.allclose(self.time,self.time[0],rtol=0,atol=1e-10):raise ValueError('Source reference slots require a common clock')
        now=float(self.time[0]);active={e.event_id for e in self.events if now>=e.on_s-1e-10 and (e.off_s is None or now<e.off_s-1e-10)}
        for e in self.events:
            if (e.event_id in active)!=(e.event_id in self.active_events):
                self.actual_log.append(dict(event_id=e.event_id,time_s=now,active=e.event_id in active))
        self.pset_w[:]=self.initial_pset
        for e in self.events:
            if e.kind=='source_power' and e.event_id in active:self.pset_w[self.slots[e.target]]+=e.amplitude*1e6
        if self.stage_networks:
            stage=sum(now>=t-1e-10 for t in self.stage_times)
            self.networks=self.stage_networks[stage]
        self.active_events=active

    def _events(self):
        self.power_events()
        if abs(self.time[0]*10000-round(self.time[0]*10000))<1e-7:super()._events()

    def step(self,m,d):
        original=self.h
        try:
            # Source command instants align to100us. Fine stepping retains an
            # independent reference even when the native base step is1ms.
            self.h=min(original,.0001)
            if original>=.0001:signals=super().step(m,d)
            else:
                target=self.time+self.dt
                while np.any(self.time<target-1e-10):
                    self._events()
                    for mask in np.unique(self.mask):
                        ids=np.flatnonzero(self.mask==mask)
                        self._substep(ids,self.networks[int(mask),self.h],m[ids],d[ids])
                    self.time+=self.h
                    displacement=self.theta-self.ref_theta;slip=np.ptp(displacement,axis=1)
                    self.max_slip=np.maximum(self.max_slip,slip)
                    new=(slip>=2*np.pi)&(self.first_slip<0);self.first_slip[new]=self.time[new]
                signals=self.observe()
            self.power_events()
            return signals
        finally:self.h=original
