"""Declared radial2/4/8-VSG weak-grid maps with explicit grid-only SCR.

This star map is a benchmark adaptation. The paper does not specify a complete
bus topology. Other controlled VSGs are excluded from the nominal grid SCR;
their actual coupling and fault contributions remain in the full RLC network.
"""
from __future__ import annotations
import hashlib
import json
import re
import numpy as np
from .cases import PowerFlowCase
from .mixed39 import Mixed39Circuit


def parse_initialization(value: str) -> tuple[float,float]:
    match=re.fullmatch(r'scr([0-9]+(?:\.[0-9]+)?)_xr([0-9]+(?:\.[0-9]+)?)',value)
    if match is None:raise ValueError('Weak map initialization uses explicit scrVALUE_xrVALUE')
    scr,ratio=map(float,match.groups())
    if not np.isfinite([scr,ratio]).all() or scr<=0 or ratio<=0:raise ValueError('Positive finite SCR and X/R required')
    return scr,ratio


class WeakGridCircuit(Mixed39Circuit):
    def __init__(self,agents: int=4,initialization: str='scr2_xr10'):
        if type(agents) is not int or agents not in {2,4,8}:raise ValueError('Weak grid supports2/4/8 declared VSGs')
        scr,ratio=parse_initialization(initialization)
        base_mva=100.;vref=22000.;rated_mva=50.;zref=vref**2/(base_mva*1e6)
        zmag=vref**2/(rated_mva*1e6)/scr
        total_r=zmag/np.sqrt(1+ratio**2);total_x=ratio*total_r
        grid_r=.01;grid_l=.001;omega=120*np.pi
        line_r=total_r-grid_r;line_x=total_x-omega*grid_l
        if min(line_r,line_x)<=0:raise ValueError('Requested SCR/XR cannot be realized with the declared external source impedance')
        bus=np.zeros((agents+1,13));bus[:,0]=np.arange(1,agents+2);bus[:,1]=1
        bus[0,1]=3;bus[1:,2]=10.;bus[1:,3]=5.;bus[:,6]=1;bus[:,7]=1;bus[:,9]=22.;bus[:,10]=1;bus[:,11]=1.1;bus[:,12]=.9
        gen=np.zeros((1,21));gen[0,:10]=[1,10*agents,0,1000,-1000,1,1000,1,1000,-1000]
        branch=np.zeros((agents,13));branch[:,0]=1;branch[:,1]=np.arange(2,agents+2)
        branch[:,2]=line_r/zref;branch[:,3]=line_x/zref;branch[:,5:8]=100.;branch[:,10]=1;branch[:,11]=-360;branch[:,12]=360
        declaration=dict(agents=agents,scr=scr,x_over_r=ratio,voltage_v=vref,network_base_mva=base_mva,
            vsg_capacity_mva=rated_mva,local_load_mw=10.,local_load_mvar=5.,external_source_r_ohm=grid_r,
            external_source_l_h=grid_l,line_r_ohm=line_r,line_x_ohm=line_x)
        identity=hashlib.sha256(json.dumps(declaration,sort_keys=True).encode()).hexdigest()
        case=PowerFlowCase('declared_weak_star',base_mva,bus,gen,branch,identity,
            'local_declared_benchmark_weak_grid_star','benchmark_assumption_v1',('generated_from_explicit_SCR_XR_and_source_impedance',))
        super().__init__('declared_limits_prepared',case_name='declared_weak_star',case_override=case,
            control_buses=tuple(range(2,agents+2)),vsg_rated_mva=rated_mva,vsg_dispatch_mw=10.,
            fixed_external_grid=True)
        self.weak_initialization=initialization;self.declaration=declaration

    def metadata(self):
        result=super().metadata();d=self.declaration
        result.update(map_id=f'WEAKGRID-Y{len(self.control_indices)}',initialization=self.weak_initialization,
            weak_grid=d,external_grid_buses=[1],SG_mechanical_states=0,
            reference_grid_short_circuit_mva=d['vsg_capacity_mva']*d['scr'],
            scr_definition='grid_only_Thevenin_magnitude_at_each_VSG_PCC_without_other_controlled_VSG_contributions',
            external_frequency_hz=60.,external_frequency_fixed=True,
            assumptions=['declared_star_topology_paper_full_weak_grid_network_missing',
                'one_fixed_frequency_Thevenin_external_source_not_SG_or_RL_agent',
                'VSG50MVA_10MW_H2s_R5percent_each',
                '10MW_5Mvar_local_load_at_each_VSG_PCC_converted_to_constant_Z',
                'grid_source0.01ohm_1mH_and_each_line_set_from_grid_only_SCR_XR',
                'VSG_source_impedance0.01ohm_1mH',
                'nominal_SCR_excludes_other_VSG_sources_actual_electrical_coupling_is_retained',
                'balanced_grounded_phase_extension_Z0_equals_Z1',
                'no_energy_state_no_current_limit_no_paper_exact_reproduction'])
        return result
