"""Declared MATPOWER39 SG/VSG mixed-map operating point and full RLC circuit.

This prepares the electrical map; the SG governor still needs coupled runtime
integration and independent native verification. It does not replace the original
SLX-traced GRID39-A10 network or reproduce missing paper device parameters.
"""
from __future__ import annotations
from dataclasses import replace
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.sparse import csr_matrix,kron
from .cases import load_matpower_case
from .power_flow import solve_operating_point
from .units import SwingBase
from .synchronous_machine import ClassicalGovernorConfig

OMEGA=120*np.pi
PHASES=np.array([0.,-2*np.pi/3,2*np.pi/3])


class Mixed39Circuit:
    def __init__(self,initialization: str='unconstrained_declared',*,case_name: str='case39',
        control_buses: tuple[int,...]=(4,12,18,21,26),vsg_rated_mva: float=30.,vsg_dispatch_mw: float=15.,
        sg_rated_mva: float=1000.,sg_maximum_mw: float=1500.,case_override=None,fixed_external_grid: bool=False,
        vsg_voltage_setpoints: dict[int,float] | None=None,physical_bus_table=None,
        initial_current_injections_mva: dict[int,complex] | None=None):
        if initialization not in {'unconstrained_declared','declared_limits_prepared'}:
            raise ValueError('Unknown mixed-map operating-point initialization')
        self.initialization=initialization;self.initial_limit_changes={}
        if not control_buses or len(set(control_buses))!=len(control_buses) or any(type(bus) is not int for bus in control_buses):
            raise ValueError('Mixed map requires distinct integer VSG buses')
        if not np.isfinite([vsg_rated_mva,vsg_dispatch_mw,sg_rated_mva,sg_maximum_mw]).all() or min(vsg_rated_mva,sg_rated_mva,sg_maximum_mw)<=0 or not 0<=vsg_dispatch_mw<=vsg_rated_mva:
            raise ValueError('Mixed source capacity and dispatch assumptions invalid')
        original=load_matpower_case(case_name) if case_override is None else case_override
        if any(bus<1 or bus>len(original.bus) or bus in original.gen[:,0] for bus in control_buses):
            raise ValueError('Added VSG must occupy a valid bus without an original generator')
        self.case_name=case_name;self.vsg_rated_mva=vsg_rated_mva;self.vsg_dispatch_mw=vsg_dispatch_mw
        self.sg_rated_mva=sg_rated_mva;self.sg_maximum_mw=sg_maximum_mw
        original_point=solve_operating_point(original)
        setpoints={} if vsg_voltage_setpoints is None else dict(vsg_voltage_setpoints)
        if any(node not in control_buses or not np.isfinite(value) or value<=0 for node,value in setpoints.items()):
            raise ValueError('Explicit VSG setpoints must target declared controls with positive finite voltage')
        self.control_buses=control_buses
        bus=original.bus.copy();generators=list(original.gen.copy())
        for node in self.control_buses:
            bus[node-1,1]=2
            generator=np.zeros(original.gen.shape[1]);generator[:10]=[node,vsg_dispatch_mw,0.,vsg_rated_mva,-vsg_rated_mva,
                setpoints.get(node,abs(original_point.voltage_pu[node-1])),vsg_rated_mva,1.,vsg_rated_mva,0.]
            generators.append(generator)
        self.case=replace(original,bus=bus,gen=np.array(generators))
        if initialization=='declared_limits_prepared':
            from .operating_limits import clip_voltage_setpoints_to_bus_limits,solve_reactive_limited_point,audit_operating_limits
            voltage_case,voltage_changes=clip_voltage_setpoints_to_bus_limits(self.case)
            candidate=solve_reactive_limited_point(voltage_case)
            self.case=candidate.case;self.operating_point=candidate.point
            audit=audit_operating_limits(self.case,self.operating_point)
            if not audit['declared_limits_passed']:raise ValueError('Prepared mixed-map initial state violates declared case limits')
            self.initial_limit_changes=dict(voltage_setpoints=voltage_changes,reactive_PV_to_PQ=candidate.conversions)
        else:self.operating_point=solve_operating_point(self.case)
        bus=self.case.bus if physical_bus_table is None else np.asarray(physical_bus_table,float)
        if bus.shape!=self.case.bus.shape or not np.isfinite(bus).all() or not np.array_equal(bus[:,0],self.case.bus[:,0]):
            raise ValueError('Physical RLC load table must preserve declared bus identity and dimensions')
        self.physical_bus=np.array(bus,copy=True);self.physical_bus.flags.writeable=False
        self.nb=len(bus);self.nl=len(original.branch);self.ng=len(generators)
        self.gen_buses=self.case.gen[:,0].astype(int)-1
        if len(set(self.gen_buses))!=self.ng:raise ValueError('Mixed39 prototype requires distinct source buses')
        original_sources=len(original.gen)
        self.control_indices=np.arange(original_sources,len(generators));self.sg_indices=np.arange(original_sources);self.external_indices=np.array([],int)
        self.base=original.base_mva*1e6;self.vref=22000.;self.zref=self.vref**2/self.base
        self.v0=self.operating_point.voltage_pu
        self.sgen=self.operating_point.bus_generation_mva[self.gen_buses]/original.base_mva
        self.pset_w=self.sgen.real*self.base
        self.vsg_apparent_mva=abs(self.sgen[self.control_indices])*original.base_mva
        if np.any(self.vsg_apparent_mva>vsg_rated_mva+1e-6):raise ValueError('Mixed map added VSG operating point exceeds its declared MVA capacity')
        self.sg_config=ClassicalGovernorConfig(rated_va=sg_rated_mva*1e6,maximum_power_w=sg_maximum_mw*1e6)
        self.baseline_M=np.zeros(self.ng);self.baseline_D=np.zeros(self.ng)
        self.baseline_M[self.sg_indices]=self.sg_config.inertia_w_s_per_rad/1e9
        self.baseline_D[self.sg_indices]=self.sg_config.damping_w_per_rad_s/1e9
        vsg=SwingBase(vsg_rated_mva*1e6)
        self.baseline_M[self.control_indices]=vsg.m_from_h(2.)
        self.baseline_D[self.control_indices]=vsg.d_from_droop(.05)
        if fixed_external_grid:
            if original_sources!=1:raise ValueError('Fixed external grid needs exactly one original source')
            self.sg_indices=np.array([],int);self.external_indices=np.array([0])
        self.r_source=.01;self.l_source=.001;self.open_r=1e6
        r=self.r_source/self.zref;x=OMEGA*self.l_source/self.zref
        currents=np.conj(self.sgen/self.v0[self.gen_buses])
        self.emf=self.v0[self.gen_buses]+complex(r,x)*currents
        self.load_g=bus[:,2]/original.base_mva/abs(self.v0)**2+bus[:,4]/original.base_mva
        inductive=np.maximum(bus[:,3],0)/original.base_mva/abs(self.v0)**2+np.maximum(-bus[:,5],0)/original.base_mva
        capacitive=np.maximum(-bus[:,3],0)/original.base_mva/abs(self.v0)**2+np.maximum(bus[:,5],0)/original.base_mva
        shunts=np.flatnonzero(inductive>0);self.shunt_buses=shunts
        size=self.nb+self.nl+self.ng+len(shunts)
        e=np.zeros(size);k=np.zeros((size,size));b=np.zeros((size,self.ng));initial=np.zeros(size,complex)
        initial[:self.nb]=self.v0;k[np.arange(self.nb),np.arange(self.nb)]=-self.load_g
        e[:self.nb]=capacitive/OMEGA
        for j,row in enumerate(self.case.branch):
            if row[9]!=0:raise ValueError('Mixed39 phase-shifting transformers require explicit three-phase components')
            f,t=row[:2].astype(int)-1;tap=row[8] or 1.;index=self.nb+j
            resistance=row[2] if row[10] else self.open_r/self.zref
            e[index]=row[3]/OMEGA;k[index,index]=-resistance
            k[index,f]=1/tap;k[index,t]=-1;k[f,index]=-1/tap;k[t,index]=1
            e[f]+=row[4]/(2*OMEGA*tap**2);e[t]+=row[4]/(2*OMEGA)
            initial[index]=(self.v0[f]/tap-self.v0[t])/complex(resistance,row[3])
        self.gen_index=np.arange(self.nb+self.nl,self.nb+self.nl+self.ng)
        for j,(node,index) in enumerate(zip(self.gen_buses,self.gen_index,strict=True)):
            e[index]=x/OMEGA;k[index,index]=-r;k[index,node]=-1;k[node,index]=1;b[index,j]=1;initial[index]=currents[j]
        for j,node in enumerate(shunts):
            index=self.nb+self.nl+self.ng+j;e[index]=1/(OMEGA*inductive[node]);k[index,node]=1;k[node,index]=-1
            initial[index]=-1j*inductive[node]*self.v0[node]
        self.e=np.repeat(e,3);self.k=kron(csr_matrix(k),csr_matrix(np.eye(3)),format='csc')
        self.b=kron(csr_matrix(b),csr_matrix(np.eye(3)),format='csc')
        self.initial=(initial[:,None]*np.exp(1j*PHASES)).reshape(-1)
        self.emf_abc=(self.emf[:,None]*np.exp(1j*PHASES)).reshape(-1);self.nx=len(self.e)
        residual=self.k@self.initial-1j*OMEGA*self.e*self.initial+self.b@self.emf_abc
        self.initial_norton_injection=np.zeros(self.nx,complex)
        self.initial_current_injections_mva=dict(initial_current_injections_mva or {})
        for node,power in self.initial_current_injections_mva.items():
            if type(node) is not int or not 1<=node<=self.nb or not np.isfinite([power.real,power.imag]).all():
                raise ValueError('Initial Norton injections require valid buses and finite complex MVA')
            current=np.conj(power/original.base_mva/self.v0[node-1])
            self.initial_norton_injection[3*(node-1):3*node]=current*np.exp(1j*PHASES)
        self.residual_without_norton=float(abs(residual).max())
        residual+=self.initial_norton_injection
        self.steady_residual=float(abs(residual).max())
        if self.steady_residual>1e-6:raise ValueError('Mixed39 full electrical operating point has a nonzero residual')

    def metadata(self):
        from .operating_limits import audit_operating_limits
        return dict(map_id='GRID39-K5_PREPARATION' if self.initialization=='unconstrained_declared' else 'GRID39-K5_LIMITED_PREPARATION',
            initialization=self.initialization,initial_limit_changes=self.initial_limit_changes,
            declared_initial_limit_audit=audit_operating_limits(self.case,self.operating_point),
            buses=self.nb,branches=self.nl,monitored_sources=self.ng,
            sg_buses=(self.gen_buses[self.sg_indices]+1).tolist(),vsg_buses=list(self.control_buses),agents=len(self.control_indices),
            electrical_coordinates=self.nx,electrical_residual_pu=self.steady_residual,
            operating_point=self.operating_point.metadata(),case=self.case.metadata(),
            sg_dynamics=self.sg_config.metadata(),source_power_mw=(self.pset_w/1e6).tolist(),
            vsg_initial_apparent_mva=self.vsg_apparent_mva.tolist(),vsg_initial_capacity_gate_passed=True,
            sg_initial_apparent_mva=(abs(self.sgen[self.sg_indices])*self.case.base_mva).tolist(),
            sg_physical_apparent_rating_verified=False,
            sg_controller_base_exceedance_slots=self.sg_indices[abs(self.sgen[self.sg_indices])*self.base>self.sg_config.rated_va].tolist(),
            baseline_M=self.baseline_M.tolist(),baseline_D=self.baseline_D.tolist(),
            load_switching_excluded_zero_storage_zero_shunt_buses=(np.flatnonzero((self.e[:3*self.nb:3]==0)&(self.load_g==0))+1).tolist(),
            voltage_reference_v=self.vref,network_base_va=self.base,
            status='electrical_preparation_requires_separate_coupled_runtime_qualification',
            assumptions=['MATPOWER39_topology_not_original_SLX_map',
                'added_5_VSGs_30MVA_15MW_each_voltage_setpoint_original_solved_bus_voltage',
                'SG_rated1000MVA_H4s_R5percent_tau0.4s_damping1pu_are_benchmark_assumptions',
                'SG_fixed_EMF_no_excitation_or_PSS',
                'balanced_operating_point_constant_Z_demands_Z0_equals_Z1',
                '22kV_per_unit_referred_voltage_not_original_transformer_grounding_reproduction'],
            exclusions=['coupled_dynamic_gate_passed','paper_device_parameter_reproduction','Q_thermal_limits_validated'])


class Mixed9Circuit(Mixed39Circuit):
    """Declared IEEE9 adaptation: three SGs plus four VSGs at4/5/7/9."""
    def __init__(self,initialization: str='declared_limits_prepared'):
        super().__init__(initialization,case_name='case9',control_buses=(4,5,7,9),vsg_rated_mva=50.,
            vsg_dispatch_mw=10.,sg_rated_mva=500.,sg_maximum_mw=500.)

    def metadata(self):
        result=super().metadata()
        result.update(map_id='GRID9-G4_PREPARATION',
            assumptions=['MATPOWER9_topology_with_3_original_SG_and_4_added_VSG_at4_5_7_9',
                'VSG50MVA_10MW_H2s_R5percent_voltage_original_solved_bus_are_benchmark_assumptions',
                'SG_controller_base500MVA_H4s_R5percent_tau0.4s_damping1pu_max500MW_are_benchmark_assumptions',
                'SG_fixed_EMF_no_excitation_or_PSS',
                'balanced_PV_PQ_point_declared_voltage_Q_limit_preparation_then_constant_Z',
                'grounded_phase_extension_Z0_equals_Z1',
                '22kV_per_unit_referred_voltage_not_original_grounding_reproduction',
                'paper_storage_locations_and_ratings_not_reported_so_not_exact_reproduction'])
        return result


def prepare(output: Path):
    from .provenance import save_provenance
    from .experiment import source_hashes,write_json
    circuit=Mixed39Circuit();output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,circuit.case.source_sha256)
    report=circuit.metadata();report['source_sha256']=source_hashes()
    write_json(output/'report.json',report)
    np.savez_compressed(output/'operating_point.npz',voltage=circuit.v0,initial=circuit.initial,
        emf=circuit.emf,pset_w=circuit.pset_w,sg_indices=circuit.sg_indices,control_indices=circuit.control_indices,
        e=circuit.e,k_data=circuit.k.data,k_indices=circuit.k.indices,k_indptr=circuit.k.indptr,k_shape=circuit.k.shape,
        b_data=circuit.b.data,b_indices=circuit.b.indices,b_indptr=circuit.b.indptr,b_shape=circuit.b.shape)
    return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    report=prepare(**vars(parser.parse_args()))
    print(json.dumps({k:report[k] for k in ['map_id','electrical_coordinates','electrical_residual_pu','status']}))


if __name__=='__main__':main()
