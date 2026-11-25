"""Hybrid EMT fault backend with independently opening phase contacts."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
from .plant import LinearPlant, _LinearNetwork, OMEGA_BASE
from .build_fault import OUT

class FaultPlant(LinearPlant):
    def __init__(self, n_envs: int, h: float = .001, dt: float = .01,
                 matrices_dir: Path = OUT, fault_on: float = 10., start_time: float = 0.):
        if n_envs < 1 or h not in (.001,.0001) or abs(dt/h-round(dt/h))>1e-9:
            raise ValueError('Use 1ms or 100us integration and a divisible decision interval')
        self.n_envs=n_envs; self.h=h; self.dt=dt; self.fault_on=fault_on
        self.start_time=start_time
        if start_time != 0.: raise ValueError('First implementation uses complete zero-state startup')
        manifest=json.loads((matrices_dir/'manifest.json').read_text())
        for name,sha in manifest['source_sha256'].items():
            source=Path(__file__).resolve().parents[1]/'modelica/VSG39'/name
            if hashlib.sha256(source.read_bytes()).hexdigest()!=sha: raise ValueError('Stale fault matrices')
        self.baseline_M=np.array(manifest['baseline_M']); self.baseline_D=np.array(manifest['baseline_D'])
        self.pset_w=np.array(manifest['pset_w']); self.machine_ids=manifest['machine_ids']
        self.networks={}; names=None
        for mask,item in manifest['scenarios'].items():
            path=matrices_dir/item['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']: raise ValueError('Matrix hash differs')
            for step_h in set([h,.0001]):
                network=_LinearNetwork(path,step_h,names,np.array(manifest['voltage_node_indices']),'harmonic_foh')
                names=(network.state_names,network.input_names,network.output_names)
                self.networks[int(mask),step_h]=network
        self.state_dim=len(names[0]); self.x=np.zeros((n_envs,self.state_dim))
        self.theta=np.zeros((n_envs,10)); self.delta_omega=np.zeros_like(self.theta)
        self.time=np.zeros(n_envs); self.mask=np.zeros(n_envs,dtype=int)
        self.duration=np.full(n_envs,.7); self.actual_open=np.full((n_envs,3),-1.)
        self.sign_at_command=np.zeros((n_envs,3)); self.ref_theta=np.zeros_like(self.theta)
        self.max_slip=np.zeros(n_envs); self.first_slip=np.full(n_envs,-1.)
        self.fault_node_output=np.array([names[2].index(f'nodeVoltage[{k}]') for k in (100,101,102)])
        self.reset()

    def reset(self, indices=None, durations=None):
        ids=np.arange(self.n_envs) if indices is None else np.asarray(indices,dtype=int)
        if durations is not None:
            values=np.broadcast_to(np.asarray(durations), (len(ids),))
            if np.any(values<0): raise ValueError('Duration must be nonnegative')
            self.duration[ids]=values
        self.x[ids]=0; self.theta[ids]=0; self.delta_omega[ids]=0; self.time[ids]=0
        self.mask[ids]=0; self.actual_open[ids]=-1; self.sign_at_command[ids]=0
        self.ref_theta[ids]=self.theta[ids]; self.max_slip[ids]=0; self.first_slip[ids]=-1
        return self.observe()

    def _breaker_current(self, ids, mask):
        net=self.networks[mask,.0001]; u=self._source_voltage(self.theta[ids])
        voltage=self.x[ids]@net.c[self.fault_node_output].T+u@net.d[self.fault_node_output].T
        g=np.array([1e-6+(1000 if mask & (1<<k) else 0) for k in range(3)])
        neutral=.01*(voltage*g).sum(1)/(1+.01*g.sum())
        return (voltage-neutral[:,None])*np.array([1000 if mask & (1<<k) else 0 for k in range(3)])

    def _events(self):
        on=(self.time>=self.fault_on-1e-10)&(self.time<self.fault_on+.00005)&(self.duration>0)
        self.mask[on]=7
        pending=(self.duration>0)&(self.time>=self.fault_on+self.duration-1e-10)&(self.mask!=0)
        for mask in np.unique(self.mask[pending]):
            ids=np.flatnonzero(pending & (self.mask==mask)); current=self._breaker_current(ids,int(mask))
            for phase in range(3):
                if not mask & (1<<phase): continue
                prior=self.sign_at_command[ids,phase].copy()
                self.sign_at_command[ids,phase]=np.where(prior==0,np.where(current[:,phase]>=0,1,-1),prior)
                opening=((prior==0)&(current[:,phase]==0))|((prior!=0)&(prior*current[:,phase]<=0))
                target=ids[opening]
                self.mask[target]&=~(1<<phase); self.actual_open[target,phase]=self.time[target]

    def step(self,M,D):
        M=np.asarray(M); D=np.asarray(D)
        if M.shape!=self.theta.shape or D.shape!=self.theta.shape or np.any(M<=0) or np.any(D<0) or not np.isfinite(M).all() or not np.isfinite(D).all():
            raise ValueError('Invalid M/D')
        target=self.time+self.dt
        base_h=self.h
        # Every event check uses the original 100us breaker sample period.
        # Fine integration surrounds fault closing and the opening command.
        while np.any(self.time<target-1e-10):
            self._events()
            left=target-self.time
            near=((self.duration>0)&(((self.time>=self.fault_on-.002-1e-10)&(self.time<self.fault_on+.02-1e-10))|
                   ((self.time>=self.fault_on+self.duration-.002-1e-10)&(self.mask!=0))))
            small=near|(left<base_h-1e-10)
            for step_h in sorted(set([base_h,.0001])):
                selected=(left>1e-10)&(small if step_h==.0001 and base_h!=.0001 else ~small if step_h==base_h and base_h!=.0001 else np.ones(self.n_envs,dtype=bool))
                for mask in np.unique(self.mask[selected]):
                    ids=np.flatnonzero(selected & (self.mask==mask)); self.h=step_h
                    self._substep(ids,self.networks[int(mask),step_h],M[ids],D[ids])
                    self.time[ids]+=step_h
                    displacement=self.theta[ids]-self.ref_theta[ids]
                    slip=np.ptp(displacement,axis=1)
                    self.max_slip[ids]=np.maximum(self.max_slip[ids],slip)
                    new=(slip>=2*np.pi)&(self.first_slip[ids]<0)
                    self.first_slip[ids[new]]=self.time[ids[new]]
        self.h=base_h
        return self.observe()

    def observe(self):
        p=np.empty((self.n_envs,10)); v=np.empty((self.n_envs,39)); source_v=np.empty((self.n_envs,10)); u=self._source_voltage(self.theta)
        for mask in np.unique(self.mask):
            ids=np.flatnonzero(self.mask==mask)
            net=self.networks[int(mask),self.h]
            p[ids],v[ids]=net.output(self.x[ids],u[ids])
            abc=(self.x[ids]@net.c[net.source_voltage_index].T+u[ids]@net.d[net.source_voltage_index].T).reshape(-1,10,3)
            source_v[ids]=np.sqrt(np.sum((abc-np.roll(abc,-1,axis=2))**2,axis=2)/3.)
        return dict(frequency=60+self.delta_omega/(2*np.pi),theta=self.theta.copy(),power=p,voltage=v,source_voltage=source_v,time=self.time.copy())
