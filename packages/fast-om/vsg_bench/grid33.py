"""33-bus two-VSG benchmark adaptation with a fixed-frequency external grid.

Original paper dynamic parameters are incomplete. This map pins MATPOWER data
and declares every added source/grounding parameter; it is not an exact replay
of the paper model. Controller slots are buses18/33; source monitors include1.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np
from scipy.sparse import csr_matrix,diags,kron
from scipy.sparse.linalg import splu
from .cases import load_matpower_case
from .power_flow import solve_operating_point
from .specs import ScenarioSpec
from .units import SwingBase

OMEGA=120*np.pi
PHASES=np.array([0.,-2*np.pi/3,2*np.pi/3])
GAMMA=1-1/np.sqrt(2.)


class Circuit33:
    def __init__(self, tie: bool = False):
        original=load_matpower_case('case33bw')
        self.tie = tie
        if tie:
            # Paper omits the added tie impedance. Register an explicit
            # adaptation using the 2ohm/2ohm class of original open ties.
            branch=original.branch.copy()
            added=branch[32].copy()
            added[:5]=[12,31,2./(12.66**2/10),2./(12.66**2/10),0.]
            added[8:11]=[0.,0.,1.]
            original=replace(original,branch=np.vstack([branch,added]))
        buses=original.bus.copy()
        generators=[original.gen[0].copy()]
        for bus in (18,33):
            buses[bus-1,1]=2
            source=original.gen[0].copy()
            source[0:3]=[bus,1.,0.]
            source[3:7]=[10.,-10.,1.,10.]
            source[8:10]=[10.,-10.]
            generators.append(source)
        self.case=replace(original,bus=buses,gen=np.array(generators))
        self.operating_point=solve_operating_point(self.case)
        self.nb=33;self.nl=len(self.case.branch);self.ng=3
        self.gen_buses=self.case.gen[:,0].astype(int)-1
        self.control_indices=np.array([1,2])
        self.external_indices=np.array([0])
        self.base=1e6*self.case.base_mva
        self.vref=1000*self.case.bus[0,9]
        self.zref=self.vref**2/self.base
        self.v0=self.operating_point.voltage_pu
        self.sgen=self.operating_point.bus_generation_mva[self.gen_buses]/self.case.base_mva
        self.pset_w=self.sgen.real*self.base
        # Explicit adaptation: 2s inertia and 5% active-power/frequency droop
        # on a 10MVA VSG base; control equation uses radians/s and 1GW power.
        self.swing_base=SwingBase(10e6)
        self.baseline_M=np.full(3,self.swing_base.m_from_h(2.))
        self.baseline_D=np.full(3,self.swing_base.d_from_droop(.05))
        self.r_source=.01;self.l_source=.001;self.open_r=1e6
        rgen=self.r_source/self.zref;xgen=OMEGA*self.l_source/self.zref
        igen=np.conj(self.sgen/self.v0[self.gen_buses])
        self.emf=self.v0[self.gen_buses]+complex(rgen,xgen)*igen
        bus,branch=self.case.bus,self.case.branch
        self.load_g=bus[:,2]/self.case.base_mva/abs(self.v0)**2+bus[:,4]/self.case.base_mva
        inductive=bus[:,3]/self.case.base_mva/abs(self.v0)**2+np.maximum(-bus[:,5],0)/self.case.base_mva
        capacitive=np.maximum(bus[:,5],0)/self.case.base_mva
        self.shunt_buses=np.flatnonzero(inductive>0)
        n=self.nb+self.nl+self.ng+len(self.shunt_buses)
        e=np.zeros(n);k=np.zeros((n,n));b=np.zeros((n,self.ng));initial=np.zeros(n,complex)
        initial[:self.nb]=self.v0
        k[np.arange(self.nb),np.arange(self.nb)]=-self.load_g
        e[:self.nb]=capacitive/OMEGA
        for j,row in enumerate(branch):
            f,t=row[:2].astype(int)-1;tap=row[8] or 1.;index=self.nb+j
            if row[9]!=0:raise ValueError('Dynamic33 phase-shifting taps require a separate three-phase component')
            resistance=row[2] if row[10] else self.open_r/self.zref
            e[index]=row[3]/OMEGA;k[index,index]=-resistance
            k[index,f]=1/tap;k[index,t]=-1;k[f,index]=-1/tap;k[t,index]=1
            e[f]+=row[4]/(2*OMEGA*tap**2);e[t]+=row[4]/(2*OMEGA)
            initial[index]=(self.v0[f]/tap-self.v0[t])/complex(resistance,row[3])
        self.gen_index=np.arange(self.nb+self.nl,self.nb+self.nl+self.ng)
        for j,(node,index) in enumerate(zip(self.gen_buses,self.gen_index)):
            e[index]=xgen/OMEGA;k[index,index]=-rgen
            k[index,node]=-1;k[node,index]=1;b[index,j]=1;initial[index]=igen[j]
        for j,node in enumerate(self.shunt_buses):
            index=self.nb+self.nl+self.ng+j
            e[index]=1/(OMEGA*inductive[node]);k[index,node]=1;k[node,index]=-1
            initial[index]=-1j*inductive[node]*self.v0[node]
        self.e=np.repeat(e,3)
        self.k=kron(csr_matrix(k),csr_matrix(np.eye(3)),format='csc')
        self.b=kron(csr_matrix(b),csr_matrix(np.eye(3)),format='csc')
        self.initial=(initial[:,None]*np.exp(1j*PHASES)).reshape(-1)
        self.emf_abc=(self.emf[:,None]*np.exp(1j*PHASES)).reshape(-1)
        self.nx=len(self.e)
        residual=self.k@self.initial-1j*OMEGA*self.e*self.initial+self.b@self.emf_abc
        self.steady_residual=float(abs(residual).max())
        if self.steady_residual>1e-4:raise RuntimeError(f'33 EMT initialization residual {self.steady_residual}')

    def manifest(self):
        return dict(map_id='GRID33-K2-TIE' if self.tie else 'GRID33-K2',fidelity='paper_adapted_ideal_voltage_source_no_SOC_or_current_limit',
            buses=self.nb,branches=self.nl,initially_closed_branches=33 if self.tie else 32,source_buses=(self.gen_buses+1).tolist(),
            added_tie=dict(buses=[12,31],r_ohm=2.,x_ohm=2.,line_l_h=2./OMEGA,initial_closed=True,
                           provenance='benchmark_assumption_paper_impedance_missing') if self.tie else None,
            control_buses=[18,33],external_buses=[1],agents=2,source_monitors=3,electrical_coordinates=self.nx,
            operating_point=self.operating_point.metadata(),case=self.case.metadata(),
            pset_mw=(self.pset_w/1e6).tolist(),source_capacity_mva=[None,10.,10.],
            source_roles=['fixed_frequency_Thevenin_grid','ideal_VSG','ideal_VSG'],
            voltage_base_v=self.vref,network_base_va=self.base,controller_base_w=1e9,
            baseline_M=self.baseline_M.tolist(),baseline_D=self.baseline_D.tolist(),
            controller_unit_mapping=self.swing_base.metadata(),
            external_parameter_slots_unused_in_fixed_clock_equation=True,
            source_emf_magnitude_pu=abs(self.emf).tolist(),source_emf_phase_rad=np.angle(self.emf).tolist(),
            initial_bus_voltage_magnitude_pu=abs(self.v0).tolist(),initial_bus_voltage_phase_rad=np.angle(self.v0).tolist(),
            inertia_H_s=2.,droop_fraction=.05,reference_hz=60.,
            source_series_r_ohm=self.r_source,source_series_l_h=self.l_source,
            open_contact_r_ohm=self.open_r,emt_steady_residual_pu=self.steady_residual,
            assumptions=['added_VSG_dispatch_1MW_each_voltage_setpoint_1pu',
                         'balanced_PV_power_flow_then_constant_Z_demands',
                         'independent_grounded_phase_extension_Z0_equals_Z1_is_an_assumption',
                         '5_original_open_ties_represented_by_finite_1Mohm_contacts',
                         'external_grid_frequency_is_fixed_not_a_third_RL_agent'])


class Plant33:
    def __init__(self,spec: ScenarioSpec,n_envs=1):
        if spec.initialization!='map_default':raise ValueError('33 map requires its solved operating point')
        if n_envs<1 or spec.integration_s>.001:raise ValueError('33 electrical integration needs positive environments and <=1ms steps')
        self.spec=spec;self.circuit=Circuit33(tie=spec.map_id=='GRID33-K2-TIE');c=self.circuit
        self.n_envs=n_envs;self.ng=c.ng;self.dt=spec.decision_s;self.h=spec.integration_s
        self.baseline_M=c.baseline_M;self.baseline_D=c.baseline_D
        self.pset_w=c.pset_w.copy();self.base_k=c.k.copy()
        self.x=np.empty((n_envs,c.nx),complex);self.theta=np.empty((n_envs,c.ng));self.delta_omega=np.zeros_like(self.theta)
        self.time=np.zeros(n_envs);self.first_slip=np.full(n_envs,-1.);self.max_slip=np.zeros(n_envs)
        self.ref_theta=np.empty_like(self.theta);self.actual_open=np.full((n_envs,3),-1.)
        self.mask=np.zeros(n_envs,int);self.active_events=set();self.actual_log=[];self._cache={}
        self.power_events=tuple(e for e in spec.events if e.kind in {'load_z','source_power'})
        self.switch_events=tuple(e for e in spec.events if e.kind in {'line_trip','source_trip'})
        self.faults=tuple(e for e in spec.events if e.kind=='three_phase_ground_fault')
        if len(self.faults)>1:raise ValueError('33 prototype supports one fault location per episode')
        for event in spec.events:
            if event.kind=='line_trip':
                if not 1<=event.target<=c.nl:raise ValueError('33 line index outside source branch table')
                if event.open_resistance_ohm<=c.case.branch[event.target-1,2]*c.zref:raise ValueError('Open contact resistance must exceed closed line resistance')
            elif not 1<=event.target<=c.nb:raise ValueError('33 event bus outside map')
            if event.kind in {'source_trip','source_power'} and event.target-1 not in c.gen_buses:raise ValueError('Source event target is not a source bus')
            if event.kind=='source_trip' and (event.off_s is not None or event.open_resistance_ohm<=c.r_source):raise ValueError('Source reconnection is not yet qualified')
            if event.kind=='source_power' and event.target==1:raise ValueError('Fixed-frequency external grid has no active-power setpoint actuator')
            if event.kind=='three_phase_ground_fault':
                if event.clear_mode!='remove_fault_keep_lines':raise ValueError('Compose line events explicitly for fault and line clearing')
                if any(abs(t*10000-round(t*10000))>1e-7 for t in (event.on_s,event.off_s)):raise ValueError('Fault contact commands must align to the 100us clock')
        self.reset()

    def operating_mask(self):
        live=np.ones(self.ng,bool)
        for e in self.switch_events:
            if e.kind=='source_trip' and e.event_id in self.active_events:live[self.circuit.gen_buses==e.target-1]=False
        if not live.any():raise ValueError('No operating source remains')
        return live

    def reset(self,indices=None,durations=None):
        if indices is not None:raise ValueError('33 prototype uses synchronized full resets')
        self.circuit.k=self.base_k.copy();self.pset_w=self.circuit.pset_w.copy();self._cache.clear()
        self.x[:]=self.circuit.initial;self.theta[:]=np.angle(self.circuit.emf);self.delta_omega.fill(0);self.time.fill(0)
        self.ref_theta[:]=self.theta;self.first_slip.fill(-1);self.max_slip.fill(0)
        self.actual_open.fill(-1);self.mask.fill(0);self.active_events.clear();self.actual_log.clear()
        self._fault_started=False;self._sign=np.zeros((self.n_envs,3))
        self._events()
        self._project_algebraic_voltages()
        return self.observe()

    def _physical(self,z,time):return np.imag(z*np.exp(1j*OMEGA*time[:,None]))
    def _source(self,theta,time):
        return (abs(self.circuit.emf)[None,:,None]*np.exp(1j*(theta[...,None]-OMEGA*time[:,None,None]+PHASES))).reshape(len(theta),-1)
    def _power(self,z,time):
        real=self._physical(z,time).reshape(len(z),-1,3)
        return (2/3)*self.circuit.base*np.sum(real[:,self.circuit.gen_buses]*real[:,self.circuit.gen_index],axis=-1)

    def _events(self):
        now=float(self.time[0]);c=self.circuit
        prior_mask=self.mask.copy()
        active={e.event_id for e in self.spec.events if e.kind!='three_phase_ground_fault' and now>=e.on_s-1e-9 and (e.off_s is None or now<e.off_s-1e-9)}
        topology_changed=active!=self.active_events
        if topology_changed:
            before_power=self._power(self.x,self.time)
            diagonal=np.zeros(c.nx);power=c.pset_w.copy();load=np.zeros(c.nb)
            for e in self.power_events:
                if e.event_id not in active:continue
                if e.kind=='load_z':load[e.target-1]+=e.amplitude*1e6/c.base/abs(c.v0[e.target-1])**2
                else:power[np.flatnonzero(c.gen_buses==e.target-1)[0]]+=e.amplitude*1e6
            physical_bus=getattr(c,'physical_bus',c.case.bus)
            if np.any(physical_bus[:,2]/c.case.base_mva/abs(c.v0)**2+load < -1e-10):raise ValueError('Load reduction exceeds original demand')
            diagonal[:c.nb*3]=-np.repeat(load,3)
            for e in self.switch_events:
                if e.event_id not in active:continue
                if e.kind=='line_trip':
                    row=c.nb+e.target-1
                    closed=c.case.branch[e.target-1,2] if c.case.branch[e.target-1,10] else c.open_r/c.zref
                    delta=e.open_resistance_ohm/c.zref-closed
                else:
                    j=np.flatnonzero(c.gen_buses==e.target-1)[0];row=c.gen_index[j]
                    delta=(e.open_resistance_ohm-c.r_source)/c.zref;power[j]=0.
                diagonal[3*row:3*row+3]-=delta
            c.k=self.base_k+diags(diagonal,format='csc');self.pset_w=power;self._cache.clear()
            for e in self.spec.events:
                if e.kind=='three_phase_ground_fault':continue
                before,after=e.event_id in self.active_events,e.event_id in active
                if before!=after:
                    record=dict(event_id=e.event_id,kind=e.kind,target=e.target,time_s=now,active=after,nominal_delta_mw=e.amplitude if after else 0.)
                    if e.kind=='source_trip' and after:
                        source=np.flatnonzero(c.gen_buses==e.target-1)[0]
                        record['instantaneous_pre_trip_injection_mw']=float(before_power[0,source]/1e6)
                    self.actual_log.append(record)
            self.active_events=active
        self.operating_mask()
        if self.faults:
            event=self.faults[0]
            if not self._fault_started and now>=event.on_s-1e-9:
                self.mask[:]=7;self._fault_started=True;self._cache.clear()
            tick=round(now*10000)
            if now>=event.off_s-1e-9 and abs(now*10000-tick)<1e-5 and self.mask.any():
                real=self._physical(self.x,self.time).reshape(self.n_envs,-1,3)[:,event.target-1]
                for env in range(self.n_envs):
                    g=c.zref*np.array([1/c.open_r+(1/event.phase_resistance_ohm if self.mask[env]&(1<<p) else 0.) for p in range(3)])
                    rg=event.ground_resistance_ohm/c.zref
                    neutral=rg*(real[env]*g).sum()/(1+rg*g.sum());current=real[env]-neutral
                    for p in range(3):
                        if not self.mask[env]&(1<<p):continue
                        prior=self._sign[env,p]
                        if prior==0:self._sign[env,p]=1 if current[p]>=0 else -1
                        if (prior==0 and current[p]==0) or (prior!=0 and prior*current[p]<=0):
                            self.mask[env]&=~(1<<p);self.actual_open[env,p]=now
                            self._cache.clear()
        if topology_changed or not np.array_equal(prior_mask,self.mask):
            self._project_algebraic_voltages()

    def _project_algebraic_voltages(self):
        """Reconstruct non-storage voltages; retain every inductive state.

        Nonzero load conductances give direct KCL voltage equations. Bus1 has
        zero shunt: differentiated KCL determines its voltage from equal source
        and feeder current derivatives. No artificial capacitance is introduced.
        """
        c=self.circuit;n=3*c.nb
        for mask in np.unique(self.mask):
            ids=np.flatnonzero(self.mask==mask)
            key=('algebraic',int(mask))
            if key not in self._cache:
                k=self._solver(mask,self.h)[0]
                a=k[:n,:n].toarray()
                vi=k[:n,n:].toarray();iv=k[n:,:n].toarray();ii=k[n:,n:];bi=c.b[n:]
                bare=np.flatnonzero(np.max(abs(a),axis=1)<1e-20)
                derivative=vi[bare]/c.e[n:][None]
                a[bare]=derivative@iv
                self._cache[key]=(splu(csr_matrix(a).tocsc()),vi,ii,bi,bare,derivative)
            lu,vi,ii,bi,bare,derivative=self._cache[key]
            currents=self.x[ids,n:].T
            rhs=-vi@currents
            rhs[bare]=-derivative@(ii@currents+bi@self._source(self.theta[ids],self.time[ids]).T)
            self.x[ids,:n]=lu.solve(rhs).T

    def _solver(self,mask,h):
        key=int(mask),round(h,12)
        if key not in self._cache:
            c=self.circuit;k=c.k.copy().tolil()
            if self.faults:
                e=self.faults[0];g=c.zref*np.array([1/c.open_r+(1/e.phase_resistance_ohm if mask&(1<<p) else 0.) for p in range(3)])
                rg=e.ground_resistance_ohm/c.zref;fault=np.diag(g)-rg*np.outer(g,g)/(1+rg*g.sum())
                rows=np.arange(3*(e.target-1),3*e.target)
                for p in range(3):
                    for q in range(3):k[rows[p],rows[q]]-=fault[p,q]
            e=diags(c.e,format='csc');k=k.tocsc().astype(complex)-1j*OMEGA*e
            self._cache[key]=(k,splu(e-GAMMA*h*k))
        return self._cache[key]

    def _observe_slip(self):
        spread=np.ptp((self.theta-self.ref_theta)[:,self.operating_mask()],axis=1)
        self.max_slip=np.maximum(self.max_slip,spread)
        newly=(spread>=2*np.pi)&(self.first_slip<0);self.first_slip[newly]=self.time[newly]

    def step(self,M,D):
        M,D=np.asarray(M),np.asarray(D)
        if M.shape!=self.theta.shape or D.shape!=self.theta.shape or np.any(M<=0) or np.any(D<0) or not np.isfinite(M).all() or not np.isfinite(D).all():raise ValueError('Invalid physical source parameter arrays')
        finish=float(self.time[0])+self.dt
        boundaries=[t for e in self.spec.events for t in (e.on_s,e.off_s) if t is not None]
        while self.time[0]<finish-1e-10:
            self._events();live=self.operating_mask();m=np.where(live,M,self.baseline_M);d=np.where(live,D,self.baseline_D)
            near=bool(self.faults and (self.mask.any() or abs(self.time[0]-self.faults[0].on_s)<.03))
            h=min(self.h,.0001) if near else self.h
            h=min(h,finish-float(self.time[0]))
            for boundary in boundaries:
                distance=boundary-float(self.time[0])
                if 1e-10<distance<h-1e-10:h=distance
            for mask in np.unique(self.mask):
                ids=np.flatnonzero(self.mask==mask);k,lu=self._solver(mask,h)
                time=self.time[ids];theta=self.theta[ids];omega=self.delta_omega[ids];z=self.x[ids]
                accel=((self.pset_w-self._power(z,time))/1e9-d[ids]*omega)/m[ids]
                accel[:,self.circuit.external_indices]=0.
                end_theta=theta+h*(OMEGA+omega)+.5*h*h*accel
                stage_theta=theta+GAMMA*h*(OMEGA+omega)+.5*(GAMMA*h)**2*accel
                fs=self.circuit.b@self._source(stage_theta,time+GAMMA*h).T
                fe=self.circuit.b@self._source(end_theta,time+h).T
                ez=self.circuit.e[:,None]*z.T
                stage=lu.solve(ez+GAMMA*h*fs)
                end=lu.solve(ez+h*(1-GAMMA)*(k@stage+fs)+GAMMA*h*fe).T
                accel_end=((self.pset_w-self._power(end,time+h))/1e9-d[ids]*(omega+h*accel))/m[ids]
                accel_end[:,self.circuit.external_indices]=0.
                omega_end=omega+.5*h*(accel+accel_end)
                self.theta[ids]=theta+h*(OMEGA+.5*(omega+omega_end));self.delta_omega[ids]=omega_end
                self.x[ids]=end;self.time[ids]+=h
            self._events();self._observe_slip()
        return self.observe()

    def observe(self):
        c=self.circuit;self._observe_slip()
        real=self._physical(self.x,self.time).reshape(self.n_envs,-1,3);abc=real[:,:c.nb]
        voltage=c.vref*np.sqrt((2/9)*np.sum((abc-np.roll(abc,-1,axis=2))**2,axis=2))
        current=real[:,c.gen_index]*np.sqrt(2/3)*c.base/c.vref
        return dict(time=self.time.copy(),frequency=60+self.delta_omega/(2*np.pi),theta=self.theta.copy(),
            power=self._power(self.x,self.time),voltage=voltage,source_voltage=voltage[:,c.gen_buses],
            active_agents=np.broadcast_to(self.operating_mask(),(self.n_envs,self.ng)).copy(),
            control_indices=c.control_indices.copy(),fault_active=self.mask!=0,
            source_current_rms_a=np.sqrt(np.mean(current**2,axis=-1)),source_current_peak_a=abs(current).max(axis=-1))
