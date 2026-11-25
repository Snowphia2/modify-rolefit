"""GRID39-Y8 scenario split; full numerical suite qualification is pending."""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .specs import EventSpec,ScenarioSpec,TaskSpec
from .suite import Suite,assert_disjoint


def wind39_suite(split: str) -> Suite:
    if split not in {'train','validation','test'}:raise ValueError('Unknown wind39 split')
    task=TaskSpec(end_s=45.,confirmation_s=2.); rows=[]
    faults={'train':(31,.05,.1),'validation':(34,.075),'test':(37,.125,.15)}[split]
    exits={'train':(1.0,2.0),'validation':(1.5,),'test':(0.5,2.5)}[split]
    loads={'train':(20.,40.),'validation':(30.,),'test':(10.,50.)}[split]
    bus={'train':30,'validation':34,'test':37}[split]
    assumptions=('GRID39-Y8_wind39_preparation_only',
        '2SG_at38_39_8GFL_and_8storageVSG_at30_31_32_34_33_35_36_37',
        'GFL_PLL10Hz_voltage5ms_current2ms_power100ms',
        'wind_exit_stops_Norton_injection_retains_terminal_filter',
        'EnvPool_execution_adapter_available_full_numerical_suite_pending')
    def add(label,events):
        rows.append(ScenarioSpec(f'wind39_{split}_{label}','GRID39-Y8',tuple(events),task,
            integration_s=.0001,initialization='wind39_declared_pll_prepared',
            provenance='wind39_catalog_preparation_v3',assumptions=assumptions))
    for amount in loads:
        add(f'load{bus}_{amount:g}MW',[EventSpec('load','load_z',bus,10.,15.,amplitude=amount)])
    for duration in faults[1:]:add(f'fault{faults[0]}_{round(duration*1000)}ms',[EventSpec('fault','three_phase_ground_fault',faults[0],10.,10.+duration)])
    for slot in exits:add(f'wind_exit_{slot:g}s',[EventSpec('wind_exit','wind_trip',2,10.+slot,unit='wind_index')])
    if split=='validation':add('load_wind_exit',[EventSpec('load','load_z',34,10.,15.,amplitude=30.),EventSpec('wind_exit','wind_trip',2,12.,unit='wind_index')])
    if split=='test':add('fault_wind_exit',[EventSpec('fault','three_phase_ground_fault',37,10.,10.125),EventSpec('wind_exit','wind_trip',2,12.,unit='wind_index')])
    target={'train':8,'validation':5,'test':12}[split]
    index=0
    while len(rows)<target:
        amount=loads[index%len(loads)]+float(index+1)
        add(f'load_variant_{index}',[EventSpec('load','load_z',bus,10.,15.,amplitude=amount)])
        index+=1
    if len(rows)!=target:raise AssertionError('Wind39 catalog count construction changed')
    return Suite(f'grid39_y8_wind_preparation_v3_{split}',split,tuple(rows))


def write_catalog(output: Path):
    suites=tuple(wind39_suite(split) for split in ('train','validation','test'));assert_disjoint(suites)
    output.mkdir(parents=True,exist_ok=False)
    for suite in suites:
        (output/(suite.split+'.json')).write_text(json.dumps(dict(suite_id=suite.suite_id,split=suite.split,
            scenarios=[s.to_dict() for s in suite.scenarios]),indent=2))
    report=dict(map='GRID39-Y8',counts={s.split:len(s.scenarios) for s in suites},status='executable_unqualified',
        execution_gate='EnvPool_adapter_available_event_specific_step_and_full_horizon_qualification_pending',
        exclusions=['communication_faults','charging_station','formal_effectiveness','exact_paper_reproduction'])
    (output/'manifest.json').write_text(json.dumps(report,indent=2));return report


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    print(json.dumps(write_catalog(parser.parse_args().output)))


if __name__=='__main__':main()
