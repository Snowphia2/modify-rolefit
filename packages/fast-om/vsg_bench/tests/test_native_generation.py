from vsg_bench.controllers import FixedController
from vsg_bench.native118 import generate_reference
from vsg_bench.specs import ScenarioSpec, EventSpec, TaskSpec


def test_independent_native_reference_contains_both_pulse_edges_and_source_offset():
    spec = ScenarioSpec("pulse", "GRID118-A54",
        (EventSpec("load", "load_z", 59, .2, .4, amplitude=10),
         EventSpec("source", "source_power", 69, .3, amplitude=-20)), TaskSpec(end_s=1, confirmation_s=.2))
    source, _ = generate_reference(spec, FixedController())
    assert "within VSGGridBench;" in source
    assert "and time < 0.40000000000000002" in source
    assert "(-20000000)*(if time >=" in source
    assert "enableFault=false" in source


def test_source_exit_overrides_command_independently_of_event_list_order():
    from dataclasses import replace
    load = EventSpec("command", "source_power", 69, .1, amplitude=-20)
    trip = EventSpec("exit", "source_trip", 69, .2)
    spec = ScenarioSpec("exit", "GRID118-A54", (load, trip),
                        TaskSpec(end_s=1, confirmation_s=.2))
    source, circuit = generate_reference(spec, FixedController())
    reversed_source, _ = generate_reference(replace(spec, events=(trip, load)), FixedController())
    assert source == reversed_source
    machine = list(circuit.gen_buses).index(68)+1
    line = next(line for line in source.splitlines() if f"der(deltaOmega[{machine}])=" in line)
    assert "then 0 else" in line
    assert "(-20000000)*(if time >=" in line
    assert f"else M[{machine}])" in line
    assert f"else D[{machine}])" in line


def test_native33_fault_safety_uses_actual_contacts_and_tie_model_uses_resolved_size():
    from vsg_bench.native33 import generate_reference as generate33
    spec=ScenarioSpec('tie','GRID33-K2-TIE',(EventSpec('fault','three_phase_ground_fault',11,.2,.3),),
                      TaskSpec(end_s=1,confirmation_s=.1),integration_s=.0001)
    source,c=generate33(spec)
    assert c.nx==318
    assert 'Real x[318]' in source
    assert 'faultActive=if fault.closed[1] or fault.closed[2] or fault.closed[3]' in source
    assert 'operatingMaxDisplacement' in source
    assert 'sourceCurrentRms[3]' in source


def test_native118_substep_monitor_uses_initial_angles_and_excludes_retired_source():
    import numpy as np
    spec=ScenarioSpec('monitor','GRID118-A54',(EventSpec('exit','source_trip',69,.2),),
                      TaskSpec(end_s=1,confirmation_s=.2))
    source,c=generate_reference(spec,FixedController())
    index=list(c.gen_buses).index(68)+1
    assert 'discrete Real firstSlip(start=-1,fixed=true)' in source
    assert f'Boolean operating[{c.ng}]' in source
    assert f'operating[{index}]=not (time >= 0.20000000000000001)' in source
    value=format(np.angle(c.emf[index-1]),'.17g')
    assert f'theta[{index}]-({value})' in source
    assert f'if operating[{index}] then theta' in source
    assert 'else -Modelica.Constants.inf' in source and 'else Modelica.Constants.inf' in source
    assert 'if pre(firstSlip)<0 then time else pre(firstSlip)' in source
    assert 'No operating source remains' in source


def test_native118_diagnostics_and_fmi_share_one_sticky_slip_monitor():
    from vsg_bench.fmu118 import generate_feedback_reference
    spec=ScenarioSpec('fmi118_structure','GRID118-A54',(),TaskSpec(end_s=.1,confirmation_s=.02))
    source,c=generate_reference(spec,FixedController())
    fmi,_=generate_feedback_reference(spec)
    assert 'output Real voltage[118]' in source
    assert f'output Real sourceCurrentRms[{c.ng}]' in source
    assert 'faultActive=if fault1.closed[1]' in source
    assert fmi.count('Real firstSlip(start=')==1
    assert fmi.count('then firstSlip=')==1
    assert fmi.count('Real voltage[118]')==1
    assert fmi.count('voltage[1]=')==1
    assert 'input Real M[54]' in fmi
    from vsg_bench.checkpoint_state import electrical_source_hashes
    for family in ('GRID118-A54','GRID33-K2'):
        hashes=electrical_source_hashes(family)
        assert 'vsg_bench/envpool_backend.py' in hashes
        assert any('envpool_native/' in name for name in hashes)
