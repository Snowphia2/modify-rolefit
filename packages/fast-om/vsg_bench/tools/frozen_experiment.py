"""Execute a registered experiment from an immutable source/binary capsule.

The capsule keeps training continuations independent of later workspace edits.
Its output/run directory uses the existing experiment lock and artifact ledger.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from vsg_bench.envpool_build import native_sources
from vsg_bench.experiment import ExperimentPlan,digest,source_hashes,write_json
from vsg_bench.qualify import snapshot_runtime

ROOT=Path(__file__).resolve().parents[2]


def run(plan: Path,output: Path,resume: bool=False):
    plan=plan.resolve();output=output.resolve()
    if output.exists() and not resume:raise FileExistsError(output)
    if resume and not (output/'capsule.json').is_file():raise ValueError('Resume requires a frozen experiment capsule')
    output.mkdir(parents=True,exist_ok=resume)
    with (output/'capsule.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as error:raise RuntimeError('Frozen experiment already executing') from error
        capsule_path=output/'capsule.json';runtime=output/'runtime'
        if not capsule_path.exists():
            registration=ExperimentPlan.read(plan)
            registration.resolve()  # Validate complete splits/evidence before freezing anything.
            expected=source_hashes();snapshot_runtime(runtime,expected)
            laboratory=(ROOT/'envpool_openmodelica_lab').resolve()
            (runtime/'envpool_openmodelica_lab').symlink_to(laboratory,target_is_directory=True)
            # Native backends read the private binary/manifest; vendor/dependencies are read-only.
            build=ROOT/'outputs/vsg_bench/envpool_build'
            manifest=json.loads((build/'build_manifest.json').read_text())
            binary=build/manifest['extension_file']
            if manifest['source_sha256']!=native_sources() or manifest['extension_sha256']!=digest(binary):
                raise ValueError('Cannot freeze an unverified native extension')
            frozen_build=runtime/'outputs/vsg_bench/envpool_build';frozen_build.mkdir(parents=True)
            shutil.copy2(binary,frozen_build/binary.name)
            shutil.copy2(build/'build_manifest.json',frozen_build/'build_manifest.json')
            # Preserve39's original export too, so the same capsule supports its backend.
            legacy=ROOT/'openmodelica_vsg/build/marl_fault'
            destination=runtime/'openmodelica_vsg/build/marl_fault';destination.mkdir(parents=True,exist_ok=True)
            for source in legacy.glob('*.npz'):shutil.copy2(source,destination/source.name)
            topology=ROOT/'openmodelica_vsg/data/extracted/topology.json'
            frozen_topology=runtime/'openmodelica_vsg/data/extracted/topology.json'
            frozen_topology.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(topology,frozen_topology)
            raw=asdict(registration)
            for key in ('train_source','validation','test'):raw[key]=str(raw[key])
            raw['numerical_qualifications']=[str(p) for p in raw['numerical_qualifications']]
            write_json(output/'plan.json',raw)
            files={str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
            # Original suites are outside the capsule, so pin their exact input bytes as well.
            inputs={str(p):digest(p) for p in (registration.train_source,registration.validation,registration.test)}
            write_json(capsule_path,dict(version=1,plan_sha256=digest(output/'plan.json'),
                original_plan=str(plan),original_plan_sha256=digest(plan),runtime_files_sha256=files,
                input_files_sha256=inputs,source_sha256=expected,extension_sha256=digest(binary),
                laboratory_readonly_dependency=str(laboratory),status='frozen_not_yet_completed'))
        capsule=json.loads(capsule_path.read_text())
        if capsule['version']!=1 or digest(output/'plan.json')!=capsule['plan_sha256']:
            raise ValueError('Frozen experiment plan identity changed')
        if plan!=Path(capsule['original_plan']) or digest(plan)!=capsule['original_plan_sha256']:
            raise ValueError('Requested original plan differs from frozen experiment')
        for name,sha in capsule['runtime_files_sha256'].items():
            if digest(runtime/name)!=sha:raise ValueError('Frozen experiment runtime changed: '+name)
        for name,sha in capsule['input_files_sha256'].items():
            if digest(Path(name))!=sha:raise ValueError('Frozen input suite changed')
        lab=runtime/'envpool_openmodelica_lab'
        if not lab.is_symlink() or lab.resolve()!=Path(capsule['laboratory_readonly_dependency']):
            raise ValueError('Frozen read-only dependency target changed')
        command=[sys.executable,'-m','vsg_bench.experiment',str(output/'plan.json'),'--output',str(output/'run')]
        if resume and (output/'run/experiment.json').exists():command.append('--resume')
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
        with (output/'worker.log').open('a') as log:
            completed=subprocess.run(command,cwd=runtime,env=env,stdout=log,stderr=subprocess.STDOUT)
        write_json(output/'worker_status.json',dict(returncode=completed.returncode,
            report=str(output/'run/experiment_report.json'),complete=(output/'run/experiment_report.json').is_file()))
        if completed.returncode:raise RuntimeError('Frozen experiment worker failed; evidence retained in worker.log')
        return json.loads((output/'run/experiment_report.json').read_text())


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('plan',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--resume',action='store_true')
    result=run(**vars(parser.parse_args()));print(json.dumps(dict(experiment_id=result['experiment_id'],
        all_requested_seed_runs_scored=result['all_requested_seed_runs_scored'])))


if __name__=='__main__':main()
