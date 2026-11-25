"""Freeze and execute independent OpenModelica/EnvPool wind-grid comparison.

This validates a recorded fixed-controller trajectory. It does not grant
qualification to other scenarios, learned actions, or unsampled EMT peaks.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from vsg_bench.envpool_build import native_sources
from vsg_bench.experiment import digest,source_hashes,write_json
from vsg_bench.qualify import snapshot_runtime
from vsg_bench.wind_probe_events import read_events,validate_events

ROOT=Path(__file__).resolve().parents[2]


def import_reference(reference,output,events,end_s,tolerance,native_max_step_s):
    """Reuse an independently executed reference only after exact model identity."""
    import numpy as np
    from vsg_bench.native_wind39 import generate
    from vsg_bench.wind39 import Wind39Circuit
    from vsg_bench.compare_wind39 import canonical_events
    reference=reference.resolve()
    report=json.loads((reference/'report.json').read_text())
    registration=json.loads((reference/'registration.json').read_text())
    if not report['integration_completed'] or report['horizon_s']!=end_s or registration['wind_exit_s'] is not None:
        raise ValueError('Wind imported reference horizon or execution differs')
    if report['native_tolerance']!=tolerance or report['native_max_step_s']!=native_max_step_s:
        raise ValueError('Wind imported reference precision differs')
    if canonical_events(registration.get('events',[]))!=[vars(e) for e in events]:
        raise ValueError('Wind imported reference events differ')
    if (reference/'build/Network.mo').read_bytes()!=generate(Wind39Circuit(),events=events).encode():
        raise ValueError('Wind imported reference generated Network.mo differs')
    if 'The simulation finished successfully.' not in (reference/'native.log').read_text():
        raise ValueError('Wind imported reference has no successful simulation log')
    with np.load(reference/'signals.npz') as values:
        expected=np.arange(round(end_s/.001)+1)*.001
        if values['time'].shape!=expected.shape or not np.allclose(values['time'],expected,rtol=0,atol=1e-9):
            raise ValueError('Wind imported reference recorded horizon incomplete')
    names=('report.json','registration.json','signals.npz','native.csv','native.log','build/Network.mo')
    hashes={name:digest(reference/name) for name in names}
    output.mkdir(parents=True,exist_ok=False)
    for name in names:
        destination=output/name;destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(reference/name,destination)
        if digest(destination)!=hashes[name]:raise ValueError('Imported wind reference changed during copying')
    write_json(output/'import_manifest.json',dict(reference=str(reference),reference_artifact_sha256=hashes,
        execution='imported_original_independent_native_reference_no_new_simulation',
        model_identity='exact_generated_Network_mo_bytes',event_identity='EventSpec_defaults_normalized'))
    return hashes


def run(output: Path,end_s: float=45.,h: float=.00001,events: Path | None=None,
        tolerance: float=1e-9,native_max_step_s: float=.0001,native_reference: Path | None=None,
        build: Path | None=None):
    import math
    if not math.isfinite(end_s) or end_s<=0 or abs(end_s/.001-round(end_s/.001))>1e-8:
        raise ValueError('Wind validation requires a finite millisecond horizon')
    if not math.isfinite(h) or h<=0 or h>.0001 or abs(.001/h-round(.001/h))>1e-8:
        raise ValueError('Wind validation step must divide one millisecond')
    if not math.isfinite(tolerance) or not 0<tolerance<=1e-5 or not math.isfinite(native_max_step_s) or not 0<native_max_step_s<=.0001:
        raise ValueError('Invalid native wind precision')
    event_rows=read_events(events);validate_events(event_rows,end_s)
    # Verify the extension before publishing a capsule or starting simulations.
    build=(build or ROOT/'outputs/vsg_bench/envpool_build').resolve()
    manifest=json.loads((build/'build_manifest.json').read_text())
    binary=build/manifest['extension_file']
    expected=source_hashes()
    if manifest['source_sha256']!=native_sources() or manifest['extension_sha256']!=digest(binary):
        raise ValueError('Wind validation requires a verified native extension')
    output=output.resolve();output.mkdir(parents=True,exist_ok=False)
    runtime=output/'runtime';snapshot_runtime(runtime,expected)
    laboratory=(ROOT/'envpool_openmodelica_lab').resolve()
    (runtime/'envpool_openmodelica_lab').symlink_to(laboratory,target_is_directory=True)
    frozen_build=runtime/'outputs/vsg_bench/envpool_build';frozen_build.mkdir(parents=True)
    shutil.copy2(binary,frozen_build/binary.name)
    shutil.copy2(build/'build_manifest.json',frozen_build/'build_manifest.json')
    frozen_events=output/'events.json'
    write_json(frozen_events,[vars(e) for e in event_rows])
    capsule=dict(version=1,horizon_s=end_s,integration_s=h,native_tolerance=tolerance,
        native_max_step_s=native_max_step_s,events_sha256=digest(frozen_events),
        source_sha256=expected,extension_sha256=digest(binary),
        runtime_files_sha256={str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts},
        laboratory_readonly_dependency=str(laboratory),controller='fixed_baseline_M_D',
        scope='registered_recorded_wind_grid_trajectory_not_full_suite_or_arbitrary_controls')
    write_json(output/'capsule.json',capsule)
    native=output/'native';candidate=output/'envpool';comparison=output/'comparison.json'
    commands=[('native',[sys.executable,'-m','vsg_bench.native_wind39','--output',str(native),
        '--end',str(end_s),'--events',str(frozen_events),'--tolerance',str(tolerance),
        '--native-max-step',str(native_max_step_s)]),
        ('envpool',[sys.executable,'-m','vsg_bench.envpool_wind39_probe','--output',str(candidate),
        '--build',str(frozen_build),'--end',str(end_s),'--events',str(frozen_events),'--h',str(h)]),
        ('comparison',[sys.executable,'-m','vsg_bench.compare_wind39',str(native),str(candidate),
        '--output',str(comparison)])]
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    completed=[]
    if native_reference is not None:
        hashes=import_reference(native_reference,native,event_rows,end_s,tolerance,native_max_step_s)
        completed.append(dict(stage='native',execution='imported_original_independent_reference',reference_artifact_sha256=hashes))
        commands=commands[1:]
    for stage,command in commands:
        # Recheck immutable files between stages; changed live workspace is irrelevant.
        for name,sha in capsule['runtime_files_sha256'].items():
            if digest(runtime/name)!=sha:raise ValueError('Frozen wind runtime changed: '+name)
        if digest(frozen_events)!=capsule['events_sha256']:
            raise ValueError('Frozen wind event registration changed')
        with (output/(stage+'.worker.log')).open('w') as log:
            worker=subprocess.Popen(command,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
            write_json(output/'worker_status.json',dict(stage=stage,pid=worker.pid,status='running',completed=completed))
            returncode=worker.wait()
        completed.append(dict(stage=stage,returncode=returncode))
        write_json(output/'worker_status.json',dict(stage=stage,pid=worker.pid,status='failed' if returncode else 'stage_completed',completed=completed))
        if returncode:
            raise RuntimeError('Frozen wind '+stage+' failed; retained output includes failure evidence')
    report=json.loads(comparison.read_text())
    write_json(output/'worker_status.json',dict(status='completed',completed=completed,
        passed=report['passed'],comparison_sha256=digest(comparison)))
    return report


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--end-s',type=float,default=45.)
    parser.add_argument('--h',type=float,default=.00001)
    parser.add_argument('--events',type=Path)
    parser.add_argument('--tolerance',type=float,default=1e-9)
    parser.add_argument('--native-max-step-s',type=float,default=.0001)
    parser.add_argument('--native-reference',type=Path)
    parser.add_argument('--build',type=Path)
    result=run(**vars(parser.parse_args()));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
