"""Native EnvPool precision ladder against an existing independent IDA trace."""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from vsg_bench.envpool39 import Native39Backend
from vsg_bench.experiment import digest,write_json
from vsg_bench.specs import ScenarioSpec


def run(reference: Path,output: Path,steps: tuple[float,...]=(.0001,.00005,.000025,.0000125)):
    reference=reference.resolve();output=output.resolve()
    spec=ScenarioSpec.read(reference/'scenario.json')
    native_report=json.loads((reference/'report.json').read_text())
    with np.load(reference/'native.npz') as saved:native={k:saved[k].copy() for k in saved.files}
    if not steps or len(set(steps))!=len(steps) or any(x<=0 for x in steps):raise ValueError('Distinct positive precision steps required')
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'registration.json',dict(reference=str(reference),steps=list(steps),
        reference_sha256={n:digest(reference/n) for n in ('scenario.json','native.npz','report.json')},
        controller='original_per_machine_M_D_fixed',contact_clock_s=.0001))
    rows=[]
    for h in steps:
        case=output/f'h{h:g}';case.mkdir();scenario=replace(spec,integration_s=h)
        backend=None
        try:
            backend=Native39Backend(scenario,num_threads=2)
            write_json(case/'runtime_manifest.json',backend.runtime_manifest)
            history=[backend.reset()]
            for _ in native['time'][1:]:history.append(backend.advance(backend.baseline[None]))
            signals={k:np.concatenate([s[k] for s in history]) for k in ('frequency','theta','power')}
            np.savez_compressed(case/'signals.npz',time=native['time'],**signals)
            fault=next((e for e in spec.events if e.kind=='three_phase_ground_fault'),None)
            original_contacts=[r for r in native_report['event_log'] if 'actual_open_s' in r]
            contact_error=float(abs(backend.plant.actual_open[0]-np.asarray(original_contacts[0]['actual_open_s'])).max()) if fault else 0.
            # Existing native report records the100us reference/old native
            # contact discrepancy. Keep that uncertainty visible as well.
            uncertainty=float(native_report['errors'].get('contact_s',0.))
            frequency=float(abs(native['frequency']-signals['frequency']).max())
            angle=float(abs((native['theta']-native['theta'][:,:1])-(signals['theta']-signals['theta'][:,:1])).max()*180/np.pi)
            row=dict(integration_s=h,status='executed',frequency_hz=frequency,relative_angle_deg=angle,
                power_w=float(abs(native['power']-signals['power']).max()),
                contact_difference_from_recorded_old_native_s=contact_error,reference_contact_uncertainty_s=uncertainty,
                passed_frequency_angle_contact_gate=frequency<.001 and angle<.1 and contact_error+uncertainty<.00011,
                event_log=backend.event_log(),artifact=str(case))
        except Exception as error:
            row=dict(integration_s=h,status='invalid',error_type=type(error).__name__,error=str(error),artifact=str(case))
        finally:
            if backend is not None:backend.close()
        write_json(case/'report.json',row);rows.append(row);write_json(output/'progress.json',dict(cases=rows))
        print(json.dumps(row),flush=True)
    report=dict(cases=rows,scope='recorded_fixed_control_precision_ladder',
        excludes=['power_gate_pass_without_declared_power_threshold','arbitrary_policy_actions','unobserved_EMT_peak_current'])
    write_json(output/'report.json',report);return report


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('reference',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--steps',type=float,nargs='+',default=[.0001,.00005,.000025,.0000125])
    args=vars(parser.parse_args());args['steps']=tuple(args['steps']);run(**args)


if __name__=='__main__':main()
