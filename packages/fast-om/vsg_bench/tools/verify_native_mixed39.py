"""Run the real mixed EnvPool model against an existing independent IDA reference."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from vsg_bench.envpool_mixed39 import NativeMixed39Prototype
from vsg_bench.experiment import write_json,digest
from vsg_bench.specs import EventSpec


def verify(reference: Path,output: Path,h: float | None=None):
    reference=reference.resolve();output=output.resolve()
    registration=json.loads((reference/'registration.json').read_text())
    events=tuple(EventSpec(**e) for e in registration['events'])
    with np.load(reference/'native.npz') as saved:native={key:saved[key].copy() for key in saved.files}
    output.mkdir(parents=True,exist_ok=False);backend=None
    try:
        backend=NativeMixed39Prototype(events,num_threads=2,h=registration['integration_s'] if h is None else h,dt=registration['decision_s'],
            initialization=registration['map'].get('initialization','unconstrained_declared'),map_id=registration.get('map_id','GRID39-K5'))
        write_json(output/'registration.json',dict(reference=str(reference),
            reference_integration_s=registration['integration_s'],actual_integration_s=backend.plant.h,
            decision_s=registration['decision_s'],contact_command_clock_s=.0001,
            reference_sha256={name:digest(reference/name) for name in ('registration.json','native.npz','report.json')},
            runtime=backend.runtime_manifest,map=backend.circuit.metadata(),scope='recorded_fixed_controls_coupled_mixed_native_reference'))
        from vsg_bench.controllers import FixedController
        controller=FixedController(**registration.get('controller',{}))
        parameters=controller.parameters(backend.baseline,1)
        history=[backend.reset()]
        for _ in native['time'][1:]:history.append(backend.advance(parameters))
        observed={key:np.concatenate([row[key] for row in history]) for key in native if key!='time'}
        np.savez_compressed(output/'signals.npz',time=native['time'],**observed)
        errors=dict(frequency_hz=float(abs(native['frequency']-observed['frequency']).max()),
            relative_angle_deg=float(abs((native['theta']-native['theta'][:,:1])-(observed['theta']-observed['theta'][:,:1])).max()*180/np.pi),
            power_w=float(abs(native['power']-observed['power']).max()),
            mechanical_power_w=float(abs(native['sg_mechanical_power_w']-observed['sg_mechanical_power_w']).max(initial=0)))
        live=native.get('active_agents',np.ones_like(native['frequency'],bool))
        masks_equal=bool(np.array_equal(live,observed.get('active_agents',live)))
        angle_error=observed['theta']-native['theta']
        pair_span=np.max(np.where(live,angle_error,-np.inf),axis=1)-np.min(np.where(live,angle_error,np.inf),axis=1)
        if np.any(live.sum(axis=1)<2):raise ValueError('Mixed comparison needs at least two operating sources for pair angles')
        errors.update(operating_frequency_hz=float(np.max(np.where(live,abs(native['frequency']-observed['frequency']),0))),
            operating_pair_angle_deg=float(pair_span.max()*180/np.pi))
        for key,unit in [('voltage','voltage_v'),('source_current_rms_a','source_current_rms_a'),('source_current_peak_a','source_current_peak_a')]:
            if key in native:errors[unit]=float(abs(native[key]-observed[key]).max())
        reference_report=json.loads((reference/'report.json').read_text())
        contacts=reference_report.get('actual_open_s')
        contact_valid=True
        if contacts is not None:
            errors['contact_s']=float(abs(backend.plant.actual_open[0]-np.asarray(contacts)).max())
            contact_valid=bool(np.all(backend.plant.actual_open[0]>=0) and np.all(np.asarray(contacts)>=0) and errors['contact_s']<.00011)
        report=dict(passed_frequency_angle_gate=errors['frequency_hz']<.001 and errors['relative_angle_deg']<.1,
            passed_operating_frequency_angle_contact_gate=masks_equal and contact_valid and errors['operating_frequency_hz']<.001 and errors['operating_pair_angle_deg']<.1,
            operating_masks_equal=masks_equal,actual_open_s=backend.plant.actual_open[0].tolist() if contacts is not None else None,
            integration_s=backend.plant.h,errors=errors,source_monitors=backend.n_sources,VSG_control_slots=backend.n_agents,SG_mechanical_states=len(backend.circuit.sg_indices),
            exclusions=['physical_SG_capacity_verified','long_horizon_qualification','arbitrary_learned_controls','all_electrical_gates_passed'])
        write_json(output/'report.json',report);return report
    except BaseException as error:
        write_json(output/'invalid.json',dict(type=type(error).__name__,error=str(error)));raise
    finally:
        if backend is not None:backend.close()


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('reference',type=Path);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--h',type=float,help='Explicit EnvPool electrical step; preserves the100us contact command clock')
    print(json.dumps(verify(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
