"""Two-VSG33 electrical scenarios, separate synchronization/rated protocols.

Map topology and dynamic assumptions are explicit adaptations. Reference-time
cases are probe configurations and do not enter cross-split exact-replay claims.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
from .specs import EventSpec,ScenarioSpec,TaskSpec
from .suite import Suite,assert_disjoint


def grid33_suite(split: str, mode: str = 'synchronize', tie: bool = False) -> Suite:
    if split not in {'train','validation','test'}:raise ValueError('Unknown split')
    if mode not in {'synchronize','rated_frequency'}:raise ValueError('Unknown33 task')
    nodes={'train':(11,),'validation':(28,),'test':(8,15)}[split]
    amplitudes={'train':(2.5,5.),'validation':(3.75,),'test':(1.25,7.5)}[split]
    durations={'train':(.05,.1),'validation':(.075,),'test':(.125,.15)}[split]
    fault_bus={'train':11,'validation':28,'test':15}[split]
    map_id='GRID33-K2-TIE' if tie else 'GRID33-K2'
    task=TaskSpec(mode=mode,end_s=45.)
    scenarios=[]
    assumptions=('adapted_map_added_dispatch_1MW_per_VSG','constant_Z_nominal_MW_at_initial_voltage',
                 'ideal_voltage_sources_no_SOC_or_current_limit','100us_integration')
    def add(label,events):
        scenarios.append(ScenarioSpec(f'33_{"tie_" if tie else ""}{mode}_{split}_{label}',map_id,tuple(events),task,
            integration_s=.0001,provenance='bench_extension_33_v1',assumptions=assumptions))
    for bus in nodes:
        for amplitude in amplitudes:
            for pulse in (False,True):
                add(f'load{bus}_{amplitude:g}MW_{"pulse5s" if pulse else "step"}',
                    [EventSpec('load','load_z',bus,10.,15. if pulse else None,amplitude=amplitude)])
    for duration in durations:
        add(f'fault{fault_bus}_{round(duration*1000)}ms',
            [EventSpec('fault','three_phase_ground_fault',fault_bus,10.,10.+duration)])
    # Different electrical precursor amplitudes separate island cases across
    # splits. The post-exit deficit is measured, not inferred from rated capacity.
    preload={'train':.1,'validation':.2,'test':.3}[split]
    add(f'island_preload{preload:g}MW',
        [EventSpec('preload','load_z',11,5.,amplitude=preload),EventSpec('grid_exit','source_trip',1,10.)])
    delta={'train':-.1,'validation':-.2,'test':-.3}[split]
    add(f'source18_delta{delta:g}MW',[EventSpec('source','source_power',18,10.,amplitude=delta)])
    return Suite(f'grid33_{"tie_" if tie else ""}{mode}_v1_{split}',split,tuple(scenarios))


def write_catalog(output: Path,mode='synchronize',tie=False):
    from .grid33 import Circuit33
    suites=tuple(grid33_suite(split,mode,tie) for split in ('train','validation','test'))
    assert_disjoint(suites)
    c=Circuit33(tie=tie)
    output.mkdir(parents=True,exist_ok=False)
    for suite in suites:
        (output/(suite.split+'.json')).write_text(json.dumps(dict(suite_id=suite.suite_id,split=suite.split,
            scenarios=[s.to_dict() for s in suite.scenarios]),indent=2))
    report=dict(map_manifest=c.manifest(),task=mode,counts={s.split:len(s.scenarios) for s in suites},
                status='configuration_only_requires_per_case_native_gate_and_task_feasibility',
                minimum_observation_after_last_command_s=30.,
                exclusions=['single_phase_fault_pending_zero_sequence_qualification','communication','charging_station'],
                feasibility='rated_frequency_success_is_not_guaranteed_by_synchronization_success')
    (output/'manifest.json').write_text(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=('synchronize','rated_frequency'),default='synchronize');p.add_argument('--tie',action='store_true')
    a=p.parse_args();r=write_catalog(a.output,a.mode,a.tie);print(json.dumps(dict(counts=r['counts'],task=r['task'],map=r['map_manifest']['map_id'])))

if __name__=='__main__':main()
