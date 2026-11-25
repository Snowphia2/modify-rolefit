"""Build isolated benchmark EnvPool extension without mutating the laboratory."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]


def native_sources() -> dict[str,str]:
    paths=[p for p in (ROOT/'vsg_bench/envpool_native').rglob('*') if p.is_file()]
    paths.extend(ROOT/'vsg_bench/components'/name for name in ('gfl_bank.h','gfl_pll.h'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def build(output: Path, jobs: int=3) -> dict:
    if type(jobs) is not int or not 1<=jobs<=3: raise ValueError('Build jobs must be between1 and3')
    output=output.resolve();output.mkdir(parents=True,exist_ok=True)
    sources=native_sources()
    cmake=ROOT/'envpool_openmodelica_lab/.venv/bin/cmake'
    commands=[[str(cmake),'-S',str(ROOT/'vsg_bench/envpool_native'),'-B',str(output),
               '-DCMAKE_BUILD_TYPE=Release','-DPython_EXECUTABLE='+sys.executable],
              [str(cmake),'--build',str(output),'-j',str(jobs)]]
    with (output/'verified_build.log').open('w') as log:
        for command in commands: subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
    if native_sources()!=sources: raise ValueError('Native source changed during build')
    extensions=list(output.glob('vsg_bench_envpool*.so'))
    if len(extensions)!=1: raise ValueError('Ambiguous built extension')
    extension=extensions[0]
    manifest=dict(source_sha256=sources,extension_file=extension.name,
        extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),python=sys.version,
        commands=commands,dependencies='read_only_envpool_openmodelica_lab_vendor_and_system_SuperLU',
        limitation='local_CPython312_Linux_build_not_portable_wheel')
    frozen=output/'artifacts'/manifest['extension_sha256']
    frozen.mkdir(parents=True,exist_ok=True)
    saved=frozen/extension.name
    if saved.exists() and hashlib.sha256(saved.read_bytes()).hexdigest()!=manifest['extension_sha256']:
        raise ValueError('Archived EnvPool binary was modified')
    if not saved.exists(): shutil.copy2(extension,saved)
    for name,sha in sources.items():
        target=frozen/'source_snapshot'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=sha:
            raise ValueError('Archived native source was modified')
        if not target.exists(): shutil.copy2(ROOT/name,target)
    manifest['archived_extension']=str(saved)
    archived=frozen/'build_manifest.json'
    if not archived.exists(): archived.write_text(json.dumps(manifest,indent=2))
    (output/'build_manifest.json').write_text(json.dumps(manifest,indent=2))
    return manifest


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/vsg_bench/envpool_build')
    parser.add_argument('--jobs',type=int,default=3)
    args=parser.parse_args();print(json.dumps(build(args.output,args.jobs),indent=2))

if __name__=='__main__': main()
