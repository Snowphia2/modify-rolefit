"""Original39 periodic operating point, separated electrical-event suites."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .specs import ScenarioSpec,TaskSpec,EventSpec
from .suite import Suite,assert_disjoint
from .envpool39 import validate_scenario
from .operating39 import solve_periodic_point


def original39_suite(split: str) -> Suite:
    if split not in {'train','validation','test'}:raise ValueError('Unknown original39 split')
    rows=[];task=TaskSpec(end_s=45.,confirmation_s=2.)
    def add(label,events):
        spec=ScenarioSpec(f'original39_{split}_{label}','GRID39-A10',tuple(events),task,
            integration_s=.0001,initialization='periodic_original39',provenance='original39_benchmark_catalog_v1',
            assumptions=('original_SLX_traced_topology_not_MATPOWER39_substitution',
                'common_frequency_droop_balance_not_rated60Hz',
                'constant_Z_nominal_MW_at_solved_initial_voltage',
                'negative_load_removes_existing_passive_resistive_demand',
                'ideal_VSG_no_verified_capacity_SOC_or_current_limit',
                'numerical_qualification_required'))
        validate_scenario(spec);rows.append(spec)
    def load(bus,delta,pulse):
        return EventSpec('load','load_z',bus,2.,7. if pulse else None,amplitude=delta)
    def fault(duration):
        return EventSpec('fault31','three_phase_ground_fault',31,2.,2.+duration)
    def source(bus,delta,pulse=False):
        return EventSpec('source','source_power',bus,2.,7. if pulse else None,amplitude=delta)
    if split=='train':
        for delta in (26.1,-26.1):
            for pulse in (False,True):add(f'load8_{delta:g}_{"pulse" if pulse else "step"}',[load(8,delta,pulse)])
        for duration in (.05,.1):add(f'fault31_{round(duration*1000)}ms',[fault(duration)])
        for delta in (10.,-10.):add(f'source31_{delta:g}MW',[source(31,delta)])
    elif split=='validation':
        for delta in (20.,-20.):add(f'load4_{delta:g}MW_pulse',[load(4,delta,True)])
        add('load_two_bus_pulse',[EventSpec('increase8','load_z',8,2.,7.,amplitude=30.),
            EventSpec('reduce4','load_z',4,2.,7.,amplitude=-15.)])
        add('fault31_75ms',[fault(.075)])
        add('source31_minus15MW_pulse',[source(31,-15.,True)])
    else:
        for bus in (3,23):
            for delta in (40.,-40.):
                for pulse in (False,True):add(f'load{bus}_{delta:g}_{"pulse" if pulse else "step"}',[load(bus,delta,pulse)])
        for duration in (.125,.15):add(f'fault31_{round(duration*1000)}ms',[fault(duration)])
        for delta in (20.,-20.):add(f'source32_{delta:g}MW_pulse',[source(32,delta,True)])
    return Suite(f'original39_synchronize_v1_{split}',split,tuple(rows))


def write_catalog(output: Path):
    suites=tuple(original39_suite(split) for split in ('train','validation','test'));assert_disjoint(suites)
    output.mkdir(parents=True,exist_ok=False)
    for suite in suites:
        (output/(suite.split+'.json')).write_text(json.dumps(dict(suite_id=suite.suite_id,split=suite.split,
            scenarios=[s.to_dict() for s in suite.scenarios]),indent=2,allow_nan=False))
    report=dict(counts={s.split:len(s.scenarios) for s in suites},map=solve_periodic_point().metadata(),
        task='synchronize',last_command_s=7.,minimum_observation_after_last_command_s=38.,
        status='registered_configuration_requires_whole_suite_native_qualification',
        exclusions=['line_or_source_trip_not_yet_supported','other_fault_buses','constant_PQ_ZIP',
            'arbitrary_policy_numerical_qualification','communication_faults','charging_station'])
    (output/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False));return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(write_catalog(parser.parse_args().output)['counts']))


if __name__=='__main__':main()
