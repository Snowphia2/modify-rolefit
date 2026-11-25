"""Declared GRID39-Y8 preparation with physical loads and separate GFL ports."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import numpy as np
from .cases import load_matpower_case
from .operating_limits import clip_voltage_setpoints_to_bus_limits,solve_reactive_limited_point,audit_operating_limits
from .mixed39 import Mixed39Circuit
from .gfl_current import GFLCurrentConfig,NativeGFLCurrent
from .experiment import write_json
from .provenance import save_provenance

WIND_BUSES=(30,31,32,34,33,35,36,37)


class Wind39Circuit(Mixed39Circuit):
    def __init__(self,storage_dispatch_mw: float=15.,storage_rated_mva: float=30.,
                 wind_rating_margin: float=1.1,filter_capacitive_fraction: float=.01):
        if not np.isfinite([storage_dispatch_mw,storage_rated_mva,wind_rating_margin,filter_capacitive_fraction]).all() or not (
            0<storage_dispatch_mw<storage_rated_mva and wind_rating_margin>1 and 0<filter_capacitive_fraction<.1):
            raise ValueError('Wind39 dispatch, storage capacity, wind margin and terminal capacitance invalid')
        original=load_matpower_case('case39')
        reference_bus=original.bus.copy();reference_gen=original.gen.copy();dispatch_changes=[]
        reference_bus[30,1]=2;reference_bus[38,1]=3
        for index,row in enumerate(reference_gen):
            clipped=float(np.clip(row[1],row[9],row[8]))
            if clipped!=row[1]:dispatch_changes.append(dict(bus=int(row[0]),old_mw=float(row[1]),new_mw=clipped))
            reference_gen[index,1]=clipped
        reference_case=replace(original,bus=reference_bus,gen=reference_gen)
        voltage_case,voltage_changes=clip_voltage_setpoints_to_bus_limits(reference_case)
        limited=solve_reactive_limited_point(voltage_case)
        if not audit_operating_limits(limited.case,limited.point)['declared_limits_passed']:
            raise ValueError('Original39 wind preparation reference violates declared case limits')
        ref=limited.point;case=limited.case
        powers=ref.bus_generation_mva[np.array(WIND_BUSES)-1].copy()
        powers.real-=storage_dispatch_mw
        if np.any(powers.real<=0):raise ValueError('Wind dispatch must remain positive after storage allocation')
        ratings=wind_rating_margin*abs(powers)
        cap_mvar=filter_capacitive_fraction*ratings
        powers.imag-=cap_mvar*abs(ref.voltage_pu[np.array(WIND_BUSES)-1])**2
        physical=case.bus.copy();net=case.bus.copy()
        for bus,power,cap in zip(WIND_BUSES,powers,cap_mvar):
            physical[bus-1,5]+=cap
            net[bus-1,2]-=power.real;net[bus-1,3]-=power.imag;net[bus-1,5]+=cap
            net[bus-1,1]=1
        net[38,1]=3
        gen=case.gen[np.isin(case.gen[:,0],(38,39))].copy()
        for row in gen:
            node=int(row[0])-1;row[1]=ref.bus_generation_mva[node].real;row[5]=abs(ref.voltage_pu[node])
        identity=hashlib.sha256(json.dumps(dict(parent=original.source_sha256,wind_buses=WIND_BUSES,
            storage_dispatch_mw=storage_dispatch_mw,storage_rated_mva=storage_rated_mva,
            wind_rating_margin=wind_rating_margin,filter_capacitive_fraction=filter_capacitive_fraction),sort_keys=True).encode()).hexdigest()
        base=replace(case,name='declared_wind39_net_PQ_preparation',bus=net,gen=gen,source_sha256=identity,
            source_url='local_declared_wind39_from_pinned_MATPOWER39',source_commit='benchmark_wind39_v1_parent_'+original.source_commit,
            conversions=case.conversions+('wind_PQ_subtracted_only_for_power_flow_physical_RLC_loads_unchanged',))
        super().__init__('declared_limits_prepared',case_name=base.name,case_override=base,control_buses=WIND_BUSES,
            vsg_rated_mva=storage_rated_mva,vsg_dispatch_mw=storage_dispatch_mw,
            vsg_voltage_setpoints={bus:abs(ref.voltage_pu[bus-1]) for bus in WIND_BUSES},
            physical_bus_table=physical,initial_current_injections_mva=dict(zip(WIND_BUSES,powers)))
        self.wind_buses=np.array(WIND_BUSES)-1;self.wind_power_mva=powers;self.wind_rated_mva=ratings
        self.wind_filter_mvar=cap_mvar;self.parent_source_sha256=original.source_sha256
        self.preparation_reference_changes=dict(slack_bus=39,active_dispatch=dispatch_changes,
            voltage_setpoints=voltage_changes,reactive_PV_to_PQ=limited.conversions)
        self.wind_configs=tuple(GFLCurrentConfig(rated_va=rating*1e6,voltage_ll_rms_v=self.vref) for rating in ratings)
        self.initial_wind_currents=np.stack([np.conj(power/self.case.base_mva/self.v0[bus])*np.exp(1j*np.array([0,-2*np.pi/3,2*np.pi/3]))
            for bus,power in zip(self.wind_buses,powers)])

    def metadata(self):
        report=super().metadata()
        report.update(map_id='GRID39-Y8_PREPARATION',sg_buses=[38,39],vsg_buses=list(WIND_BUSES),
            wind_buses=list(WIND_BUSES),agents=8,frequency_sources=10,total_electrical_sources=18,
            wind_dispatch_mw=self.wind_power_mva.real.tolist(),wind_reactive_mvar=self.wind_power_mva.imag.tolist(),
            wind_rated_mva=self.wind_rated_mva.tolist(),wind_terminal_filter_mvar_at_1pu=self.wind_filter_mvar.tolist(),
            physical_load_mw=float(self.physical_bus[:,2].sum()),power_flow_net_demand_mw=float(self.case.bus[:,2].sum()),
            residual_without_wind_injection_pu=self.residual_without_norton,
            parent_matpower_sha256=self.parent_source_sha256,reference_changes=self.preparation_reference_changes,
            wind_models=[config.metadata() for config in self.wind_configs],
            status='full_RLC_operating_point_prepared_requires_coupled_native_and_EnvPool_runtime',
            envpool_integration_complete=False,coupled_grid_qualification=False,
            assumptions=['MATPOWER39_topology_wind_storage_bus_order_from_paper',
                '2_classical_SG_at38_39_with_declared_H4_governor_R5_tau0p4_fixed_EMF',
                '8_storage_VSG_at30_31_32_34_33_35_36_37_30MVA_15MW_H2_R5',
                'wind_P_is_prepared_original_generator_P_minus_storage_dispatch',
                'wind_rating_is1p1_times_pre_filter_dispatch_apparent_power_not_paper_capacity',
                'wind_PQ_current_sources_ideal_voltage_frame_no_PLL_or_inner_loop',
                'terminal_filter_capacitor1percent_wind_rating_remains_when_injection_disabled',
                'physical_positive_loads_retained_wind_not_negative_Z_load',
                'Z0_equals_Z1_grounded_phase_extension_no_single_phase_qualification'])
        return report


def prepare(output: Path):
    c=Wind39Circuit();output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    save_provenance(output,c.case.source_sha256)
    kernel_currents=[]
    scale=np.sqrt(2/3)*c.base/c.vref
    voltage_scale=np.sqrt(2/3)*c.vref
    for slot,node in enumerate(c.wind_buses):
        kernel=NativeGFLCurrent(c.wind_configs[slot])
        v=(c.initial[3*node:3*node+3].imag*voltage_scale)[None]
        out=kernel.injection(v,c.wind_power_mva[slot].real*1e6,c.wind_power_mva[slot].imag*1e6,
            c.wind_power_mva[slot].real*1e6)
        if out['capacity_limited'][0] or out['current_limited'][0]:raise ValueError('Wind initial state exceeds declared component limits')
        kernel_currents.append(out['current_abc_a'][0]/scale)
    currents=np.asarray(kernel_currents)
    error=float(abs(currents-c.initial_wind_currents.imag).max())
    if error>1e-10:raise ValueError('GFL C++ injection and prepared phasor current differ')
    report=c.metadata();report['initial_CXX_current_error_pu']=error
    write_json(output/'report.json',report)
    np.savez_compressed(output/'circuit.npz',e=c.e,initial=c.initial,emf=c.emf,pset_w=c.pset_w,
        k_data=c.k.data,k_indices=c.k.indices,k_indptr=c.k.indptr,k_shape=c.k.shape,
        b_data=c.b.data,b_indices=c.b.indices,b_indptr=c.b.indptr,b_shape=c.b.shape,
        control_indices=c.control_indices,sg_indices=c.sg_indices,wind_buses=c.wind_buses,
        wind_power_mva=c.wind_power_mva,initial_wind_currents=c.initial_wind_currents,
        physical_bus=c.physical_bus,power_flow_bus=c.case.bus)
    return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    result=prepare(parser.parse_args().output)
    print(json.dumps({key:result[key] for key in ['map_id','electrical_coordinates','electrical_residual_pu','initial_CXX_current_error_pu']}))


if __name__=='__main__':main()
