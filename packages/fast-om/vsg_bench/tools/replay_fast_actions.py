"""Real EnvPool precision replay of the exact recorded applied actions."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from vsg_bench.specs import ScenarioSpec
from vsg_bench.native_backend import native_backend
from vsg_bench.metrics import Trace,score,signals_unsafe
from vsg_bench.experiment import write_json,digest
from vsg_bench.provenance import save_provenance
from vsg_bench.validate import compare


def run(recorded: Path,reference: Path,output: Path,h: float):
    recorded=recorded.resolve();reference=reference.resolve();output=output.resolve()
    spec=replace(ScenarioSpec.read(recorded/'scenario.json'),integration_s=h)
    original=json.loads((recorded/'result.json').read_text())
    with np.load(recorded/'signals.npz') as data:
        commands=data['applied_parameters'].copy();times=data['parameter_time'].copy();indices=data['control_source_indices'].copy()
    output.mkdir(parents=True,exist_ok=False);backend=None
    try:
        backend=native_backend(spec)
        if (commands.shape!=(len(times),backend.n_agents,2) or not np.array_equal(indices,backend.control_indices) or
            not np.allclose(times,np.arange(len(times))*spec.decision_s,rtol=0,atol=1e-8)):
            raise ValueError('Recorded actions do not match native grid/decision clock')
        save_provenance(output,spec.digest);write_json(output/'scenario.json',spec.to_dict())
        write_json(output/'runtime_manifest.json',backend.runtime_manifest)
        write_json(output/'registration.json',dict(recorded=str(recorded),recorded_sha256={n:digest(recorded/n) for n in
            ('scenario.json','signals.npz','result.json')},native_reference=str(reference),
            scope='recorded_applied_actions_no_policy_recomputation',integration_s=h))
        history=[backend.reset()];applied=[]
        for command in commands:
            signals=backend.advance(command[None]);history.append(signals);applied.append(backend.applied_parameters[0].copy())
            if backend.plant.first_slip[0]>=0 or signals_unsafe(signals,spec.task):break
        arrays={key:np.concatenate([row[key] for row in history]) for key in history[0] if key not in {'control_indices'}}
        np.savez_compressed(output/'signals.npz',**arrays,control_source_indices=indices,applied_parameters=np.asarray(applied),parameter_time=arrays['time'][:-1])
        trace=Trace(arrays['time'],arrays['frequency'],arrays['theta'],arrays['power'],arrays.get('voltage'),
            arrays.get('source_current_rms_a'),arrays.get('fault_active'),arrays.get('active_agents'))
        fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
        opened=backend.plant.actual_open[0];cleared=not fault or bool(np.all(opened>=0))
        start=float(opened.max()) if fault and cleared else fault.on_s if fault else min((e.on_s for e in spec.events),default=0.)
        if start>=arrays['time'][-1]:start=float(arrays['time'][0])
        slip=float(backend.plant.first_slip[0]) if backend.plant.first_slip[0]>=0 else None
        result=score(trace,spec.task,start_s=start,cleared=cleared,first_slip_s=slip)
        result.update(scenario_id=spec.scenario_id,controller=original['controller'],checkpoint_sha256=original.get('checkpoint_sha256'),
            event_log=backend.event_log(),controller_execution='recorded_applied_parameters_open_loop')
        write_json(output/'result.json',result)
        report=compare(reference,output,output/'gate.json');return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(error_type=type(error).__name__,error=str(error)));raise
    finally:
        if backend is not None:backend.close()


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('recorded',type=Path);parser.add_argument('reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--h',type=float,required=True)
    report=run(**vars(parser.parse_args()));print(json.dumps(dict(passed=report['passed'],frequency_hz=report['max_frequency_error_hz'])))


if __name__=='__main__':main()
