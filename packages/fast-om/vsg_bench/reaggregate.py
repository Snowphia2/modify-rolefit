"""Rescore existing raw evaluation traces under one current metric implementation.

Source runs are immutable. All requested scenarios must have exactly one valid
artifact, matching the full canonical scenario and the same frozen controller.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .metrics import Trace,score
from .provenance import save_provenance
from .specs import ScenarioSpec
from .suite import Suite,summarize


def aggregate_artifacts(suite: Suite, roots: tuple[Path,...], output: Path) -> dict:
    if any(s.map_id != "GRID118-A54" for s in suite.scenarios):
        raise ValueError("Rescore source qualification currently covers the 118 map")
    selected=[]
    control=None
    electrical_sources=None
    for spec in suite.scenarios:
        candidates=[root/spec.scenario_id for root in roots if (root/spec.scenario_id/'result.json').is_file()]
        if len(candidates)!=1:
            raise ValueError(f'Expected exactly one artifact for {spec.scenario_id}, found {len(candidates)}')
        directory=candidates[0].resolve()
        recorded=ScenarioSpec.read(directory/'scenario.json')
        if recorded.to_dict()!=spec.to_dict():
            raise ValueError(f'Canonical scenario differs: {spec.scenario_id}')
        result=json.loads((directory/'result.json').read_text())
        identity=(result['controller'],result.get('checkpoint_sha256'),result['backend'])
        if control is None:control=identity
        elif identity!=control:raise ValueError('Controller/checkpoint/backend identities differ across artifacts')
        provenance=json.loads((directory/'provenance.json').read_text())
        physics={key:provenance['source_sha256'][key] for key in
                 ('openmodelica_vsg/ieee118/network.py','openmodelica_vsg/ieee118/data/case118.m')}
        for key,digest in physics.items():
            if hashlib.sha256((directory/'source_snapshot'/key).read_bytes()).hexdigest()!=digest:
                raise ValueError('Electrical source snapshot hash differs')
        if electrical_sources is None:electrical_sources=physics
        elif physics!=electrical_sources:raise ValueError('Electrical circuit or case source changed across artifacts')
        with np.load(directory/'signals.npz') as arrays:
            trace=Trace(arrays['time'],arrays['frequency'],arrays['theta'],arrays['power'],
                        arrays.get('voltage'),arrays.get('source_current_rms_a'),arrays.get('fault_active'),arrays.get('active_agents'))
        if trace.frequency.shape[1]!=54:
            raise ValueError('118 artifact must retain all 54 source slots')
        if trace.time[-1]<spec.task.end_s-1e-8 and result['first_slip_s'] is None and result.get('safety_pass',True):
            raise ValueError('Shortened artifact has neither physical failure nor the requested deadline')
        fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
        if fault:
            entries=[e for e in result.get('event_log',[]) if e.get('event_id')==fault.event_id and 'actual_open_s' in e]
            opened=entries[0]['actual_open_s'] if len(entries)==1 else result.get('native_open_s')
            if opened is None or len(opened)!=3:
                raise ValueError('Fault artifact lacks three actual contact clearing times')
            cleared=bool(min(opened)>=0)
        else:cleared=True
        metrics=score(trace,spec.task,start_s=result['start_s'],first_slip_s=result['first_slip_s'],cleared=cleared)
        selected.append(dict(scenario_id=spec.scenario_id,artifact=str(directory),
            raw_signals_sha256=hashlib.sha256((directory/'signals.npz').read_bytes()).hexdigest(),
            original_result_sha256=hashlib.sha256((directory/'result.json').read_bytes()).hexdigest(),
            controller=result['controller'],checkpoint_sha256=result.get('checkpoint_sha256'),metrics=metrics))
    output.mkdir(parents=True,exist_ok=False)
    source_hash=hashlib.sha256(json.dumps([s.to_dict() for s in suite.scenarios],sort_keys=True).encode()).hexdigest()
    save_provenance(output,source_hash)
    summary=summarize([r['metrics'] for r in selected])
    summary.update(suite_id=suite.suite_id,split=suite.split,requested_scenarios=len(suite.scenarios),
                   controller=control[0],checkpoint_sha256=control[1],backend=control[2],
                   scoring_source_sha256=hashlib.sha256((Path(__file__).parent/'metrics.py').read_bytes()).hexdigest(),
                   status='current_metric_rescore_of_existing_raw_runs_not_new_simulations',
                   electrical_source_sha256=electrical_sources)
    (output/'suite.json').write_text(json.dumps(dict(suite_id=suite.suite_id,split=suite.split,
        scenarios=[s.to_dict() for s in suite.scenarios]),indent=2))
    (output/'results.json').write_text(json.dumps(selected,indent=2,allow_nan=False))
    (output/'aggregate.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return summary


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('suite',type=Path)
    parser.add_argument('--roots',nargs='+',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(aggregate_artifacts(Suite.read(args.suite),tuple(args.roots),args.output),indent=2))

if __name__=='__main__':main()
