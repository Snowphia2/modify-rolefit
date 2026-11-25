import numpy as np
import pytest
from vsg_bench.export39_load import generate
from vsg_bench.operating39 import solve_periodic_point


def test_original39_nominal_load_calibration_uses_actual_bus_voltage_and_original_nodes():
    source,loads,data=generate({8:26.1,4:10.})
    assert source.index('end StaticFault;')<source.index('model NominalLoad3')<source.index('\nequation\n')
    point=solve_periodic_point();names=data['output_names'].tolist()
    for load in loads:
        indices=[names.index(f'nodeVoltage[{i}]') for i in load['phase_node_indices_one_based']]
        power=.5*load['added_phase_conductance_s']*sum(abs(point.output_phasor[indices])**2)
        assert abs(power/1e6-load['nominal_delta_mw'])<1e-7
        assert load['semantics']=='constant_Z_nominal_MW_at_periodic_initial_voltage'
    bus8=next(row for row in loads if row['bus']==8)
    assert bus8['phase_node_indices_one_based']==[49,50,51]
    for bad in ({8:-10000.},{40:1.},{8:0.},{}):
        with pytest.raises(ValueError):generate(bad)


def test_original39_reduction_changes_existing_load_and_preserves_passivity():
    from vsg_bench.load39_reduction import load_inventory
    source,rows,_=generate({8:-26.1})
    row=rows[0]
    assert row['reduction']['implementation']=='reduce_existing_passive_resistive_demand'
    assert 0<row['reduction']['retained_fraction']<1
    assert 'benchLoad8(' not in source
    baseline=sum(r['g_s'] for r in load_inventory()[8])
    assert baseline+row['added_phase_conductance_s']>0
    assert abs(baseline*(row['reduction']['retained_fraction']-1)-row['added_phase_conductance_s'])<1e-12
