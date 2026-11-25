"""SG/governor and VSG dynamics coupled to the full mixed39 RLC circuit.

This independent Python reference is an unqualified mixed-map prototype. It
supports synchronized slots; production EnvPool/native qualification follows.
"""
from __future__ import annotations
from types import SimpleNamespace
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu
from .mixed39 import Mixed39Circuit
from .grid33 import Plant33,OMEGA,GAMMA


class Mixed39Plant(Plant33):
    def __init__(self,events=(),n_envs: int=1,h: float=.0001,dt: float=.01,initialization: str='unconstrained_declared',map_id: str='GRID39-K5',circuit=None):
        if type(n_envs) is not int or n_envs<1 or h<=0 or h>.001 or dt<h or abs(dt/h-round(dt/h))>1e-8:
            raise ValueError('Mixed prototype requires positive synchronized slots and divisible electrical periods')
        if map_id not in {'GRID39-K5','GRID9-G4','WEAKGRID-Y2','WEAKGRID-Y4','WEAKGRID-Y8'} and not (map_id=='GRID39-Y8' and circuit is not None):
            raise ValueError('Unknown simplified circuit family')
        from .mixed39 import Mixed9Circuit
        self.spec=SimpleNamespace(events=tuple(events))
        if circuit is not None:self.circuit=circuit
        elif map_id.startswith('WEAKGRID'):
            from .weak_grid import WeakGridCircuit
            self.circuit=WeakGridCircuit(int(map_id[-1]),initialization)
        else:self.circuit=(Mixed39Circuit if map_id=='GRID39-K5' else Mixed9Circuit)(initialization)
        c=self.circuit
        self.n_envs=n_envs;self.ng=c.ng;self.dt=dt;self.h=h
        self.baseline_M=c.baseline_M;self.baseline_D=c.baseline_D
        self.pset_w=c.pset_w.copy();self.base_k=c.k.copy()
        self.x=np.empty((n_envs,c.nx),complex);self.theta=np.empty((n_envs,c.ng));self.delta_omega=np.zeros_like(self.theta)
        self.mechanical_power=np.broadcast_to(c.pset_w[c.sg_indices],(n_envs,len(c.sg_indices))).copy()
        self.time=np.zeros(n_envs);self.first_slip=np.full(n_envs,-1.);self.max_slip=np.zeros(n_envs)
        self.ref_theta=np.empty_like(self.theta);self.actual_open=np.full((n_envs,3),-1.)
        self.mask=np.zeros(n_envs,int);self.active_events=set();self.actual_log=[];self._cache={}
        self.power_events=tuple(e for e in events if e.kind in {'load_z','source_power'})
        self.switch_events=tuple(e for e in events if e.kind in {'line_trip','source_trip'})
        self.faults=tuple(e for e in events if e.kind=='three_phase_ground_fault')
        if len(self.faults)>1:raise ValueError('Mixed prototype supports one phase-contact fault')
        for e in events:
            if e.kind=='line_trip':
                if not 1<=e.target<=c.nl or e.open_resistance_ohm<=c.case.branch[e.target-1,2]*c.zref:
                    raise ValueError('Mixed branch opening must target a valid branch with larger resistance')
            elif not 1<=e.target<=c.nb:raise ValueError('Mixed event bus outside map')
            if e.kind=='load_z' and c.load_g[e.target-1]==0 and np.all(c.e[3*(e.target-1):3*e.target]==0):
                raise ValueError('Load switching on a zero-storage zero-shunt bus needs a separate constraint-changing model')
            if e.kind in {'source_power','source_trip'} and e.target-1 not in c.gen_buses:raise ValueError('Mixed source event target has no declared device')
            if e.kind=='source_power' and np.any(c.gen_buses[c.external_indices]==e.target-1):
                raise ValueError('Fixed-frequency external source has no mechanical-power actuator')
            if e.kind=='source_trip' and (e.off_s is not None or e.open_resistance_ohm<=c.r_source):raise ValueError('Mixed source reconnection is not qualified')
            if e.kind=='three_phase_ground_fault' and (e.clear_mode!='remove_fault_keep_lines' or
                any(abs(t*10000-round(t*10000))>1e-7 for t in (e.on_s,e.off_s))):
                raise ValueError('Mixed fault contact commands require inherited100us clock')
        from .switch_resolution import refinement_times
        self.refinement_times=refinement_times(self)
        self.reset()

    def reset(self,indices=None,durations=None):
        self.mechanical_power[:]=self.circuit.pset_w[self.circuit.sg_indices]
        return super().reset(indices,durations)

    def _project_algebraic_voltages(self):
        """Project only zero-storage variables; preserve capacitive/inductive energy."""
        c=self.circuit;algebraic=np.flatnonzero(c.e==0);stored=np.flatnonzero(c.e>0)
        if not len(algebraic):return
        for mask in np.unique(self.mask):
            ids=np.flatnonzero(self.mask==mask);key=('mixed_projection',int(mask))
            if key not in self._cache:
                k=self._solver(mask,self.h)[0]
                a=k[algebraic][:,algebraic].toarray();coupling=k[algebraic][:,stored].toarray()
                bare=np.flatnonzero(abs(a).max(axis=1)<1e-20)
                derivative=coupling[bare]/c.e[stored][None]
                a[bare]=derivative@k[stored][:,algebraic].toarray()
                self._cache[key]=(splu(csc_matrix(a)),coupling,derivative,bare,k[stored][:,stored],c.b[stored])
            lu,coupling,derivative,bare,ks,bs=self._cache[key]
            energy=self.x[ids][:,stored].T;rhs=-coupling@energy
            rhs[bare]=-derivative@(ks@energy+bs@self._source(self.theta[ids],self.time[ids]).T)
            self.x[np.ix_(ids,algebraic)]=lu.solve(rhs).T

    def _governor_rate(self,mechanical,w):
        c=self.circuit;cfg=c.sg_config
        target=np.clip(self.pset_w[c.sg_indices]-cfg.governor_w_per_rad_s*w,
            cfg.minimum_power_w,cfg.maximum_power_w)
        return (target-mechanical)/cfg.governor_tau_s

    def step(self,parameters):
        parameters=np.asarray(parameters,float);c=self.circuit
        if parameters.shape!=(self.n_envs,len(c.control_indices),2) or not np.isfinite(parameters).all() or np.any(parameters[...,0]<=0) or np.any(parameters[...,1]<0):
            raise ValueError(f'Mixed physical action contains only the {len(c.control_indices)} VSG M/D slots')
        m=np.broadcast_to(c.baseline_M,(self.n_envs,c.ng)).copy();d=np.broadcast_to(c.baseline_D,m.shape).copy()
        m[:,c.control_indices]=parameters[...,0];d[:,c.control_indices]=parameters[...,1]
        finish=float(self.time[0])+self.dt
        boundaries=[t for e in self.spec.events for t in (e.on_s,e.off_s) if t is not None]
        while self.time[0]<finish-1e-10:
            self._events();live=self.operating_mask()
            m=np.where(live,m,self.baseline_M);d=np.where(live,d,self.baseline_D)
            near=bool(self.faults and (self.mask.any() or abs(self.time[0]-self.faults[0].on_s)<.03))
            h=min(self.h,.0001) if near else self.h;h=min(h,finish-float(self.time[0]))
            for boundary in boundaries:
                distance=boundary-float(self.time[0])
                if 1e-14<distance<h-1e-14:h=distance
            from bisect import bisect_right
            index=bisect_right(self.refinement_times,float(self.time[0])+1e-14)
            if index<len(self.refinement_times):h=min(h,self.refinement_times[index]-float(self.time[0]))
            for mask in np.unique(self.mask):
                ids=np.flatnonzero(self.mask==mask);k,lu=self._solver(mask,h)
                time=self.time[ids];theta=self.theta[ids];w=self.delta_omega[ids];z=self.x[ids];pm=self.mechanical_power[ids]
                input_power=np.broadcast_to(self.pset_w,w.shape).copy();input_power[:,c.sg_indices]=pm
                acceleration=((input_power-self._power(z,time))/1e9-d[ids]*w)/m[ids]
                acceleration[:,c.external_indices]=0.
                rate=self._governor_rate(pm,w[:,c.sg_indices]);pm_pred=pm+h*rate
                end_theta=theta+h*(OMEGA+w)+.5*h*h*acceleration
                stage_theta=theta+GAMMA*h*(OMEGA+w)+.5*(GAMMA*h)**2*acceleration
                fs=c.b@self._source(stage_theta,time+GAMMA*h).T;fe=c.b@self._source(end_theta,time+h).T
                ez=c.e[:,None]*z.T;stage=lu.solve(ez+GAMMA*h*fs)
                end=lu.solve(ez+h*(1-GAMMA)*(k@stage+fs)+GAMMA*h*fe).T
                input_power[:,c.sg_indices]=pm_pred
                acceleration_end=((input_power-self._power(end,time+h))/1e9-d[ids]*(w+h*acceleration))/m[ids]
                acceleration_end[:,c.external_indices]=0.
                w_end=w+.5*h*(acceleration+acceleration_end)
                rate_end=self._governor_rate(pm_pred,(w+h*acceleration)[:,c.sg_indices])
                self.mechanical_power[ids]=pm+.5*h*(rate+rate_end)
                self.theta[ids]=theta+h*(OMEGA+.5*(w+w_end));self.delta_omega[ids]=w_end
                self.x[ids]=end;self.time[ids]+=h
            self._events();self._observe_slip()
        return self.observe()

    def observe(self):
        result=super().observe()
        result['sg_mechanical_power_w']=self.mechanical_power.copy()
        return result
