"""Run complete qualified EnvPool alignment from a private immutable runtime."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from .frozen_experiment import ROOT
from vsg_bench.envpool_build import native_sources
from vsg_bench.experiment import source_hashes,digest,write_json
from vsg_bench.qualify import snapshot_runtime,load_qualified_suites


def run(qualification: Path,output: Path,threads: int=2):
    qualification=qualification.resolve();output=output.resolve()
    load_qualified_suites(qualification)
    if type(threads) is not int or threads<1:raise ValueError('Positive native threads required')
    output.mkdir(parents=True,exist_ok=False);runtime=output/'runtime'
    expected=source_hashes();snapshot_runtime(runtime,expected)
    laboratory=ROOT/'envpool_openmodelica_lab'
    (runtime/'envpool_openmodelica_lab').symlink_to(laboratory,target_is_directory=True)
    build=ROOT/'outputs/vsg_bench/envpool_build'
    manifest=json.loads((build/'build_manifest.json').read_text());binary=build/manifest['extension_file']
    if manifest['source_sha256']!=native_sources() or manifest['extension_sha256']!=digest(binary):
        raise ValueError('Cannot freeze unverified native extension for alignment')
    destination=runtime/'outputs/vsg_bench/envpool_build';destination.mkdir(parents=True)
    for source in (binary,build/'build_manifest.json'):shutil.copy2(source,destination/source.name)
    files={str(p.relative_to(runtime)):digest(p) for p in runtime.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    write_json(output/'capsule.json',dict(qualification=str(qualification),threads=threads,
        source_sha256=expected,extension_sha256=digest(binary),runtime_files_sha256=files,
        qualification_files_sha256={n:digest(qualification/n) for n in ('qualification.json','qualification_report.json','ledger.json')}))
    command=[sys.executable,'-m','vsg_bench.tools.align_qualified_envpool',str(qualification),
        '--threads',str(threads),'--output',str(output/'run')]
    with (output/'worker.log').open('w') as log:
        completed=subprocess.run(command,cwd=runtime,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'),stdout=log,stderr=subprocess.STDOUT)
    write_json(output/'worker_status.json',dict(returncode=completed.returncode,report=str(output/'run/report.json')))
    if completed.returncode:raise RuntimeError('Frozen alignment failed; all evidence retained')
    return json.loads((output/'run/report.json').read_text())


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('qualification',type=Path)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--threads',type=int,default=2)
    print(json.dumps(run(**vars(parser.parse_args())),indent=2))


if __name__=='__main__':main()
