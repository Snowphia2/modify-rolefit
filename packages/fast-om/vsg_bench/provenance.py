"""Small reproducibility manifest plus exact source snapshots."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import importlib.metadata
import os
import platform


ROOT = Path(__file__).resolve().parents[1]


def save_provenance(output: Path, scenario_hash: str) -> None:
    sources = sorted((ROOT/"vsg_bench").rglob("*.py"))
    sources += sorted(p for p in (ROOT/"vsg_bench/data").rglob("*") if p.is_file())
    sources += list((ROOT/"openmodelica_vsg/ieee118").glob("*.py"))
    sources += [ROOT/"openmodelica_vsg/marl"/n for n in ("fault_plant.py", "plant.py", "mappo.py", "build_fault.py")]
    sources += list((ROOT/"openmodelica_vsg/modelica/VSG39").glob("*.mo"))
    sources += [ROOT/"openmodelica_vsg/ieee118/data/case118.m"]
    sources += list((ROOT/"openmodelica_vsg/ieee118/modelica").glob("*.mo"))
    matrix_manifest = ROOT/"openmodelica_vsg/build/marl_fault/manifest.json"
    if matrix_manifest.exists():
        sources.append(matrix_manifest)
    sources += sorted(p for p in (ROOT/"vsg_bench/envpool_native").rglob("*") if p.is_file())
    sources += sorted(p for p in (ROOT/'vsg_bench/components').rglob('*') if p.is_file())
    hashes = {}
    for source in sources:
        data = source.read_bytes()
        relative = source.relative_to(ROOT)
        target = output/"source_snapshot"/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    diff = subprocess.run(["git", "diff", "--binary"], cwd=ROOT, capture_output=True)
    (output/"working_tree.patch").write_bytes(diff.stdout)
    packages = {}
    for name in ("numpy", "scipy", "torch", "pandas", "fmpy", "pytest"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    try:
        omc = subprocess.run(["omc", "--version"], capture_output=True, text=True)
        openmodelica_version = omc.stdout.strip() if omc.returncode == 0 else None
    except FileNotFoundError:
        openmodelica_version = None
    (output/"provenance.json").write_text(json.dumps(dict(git_head=head.stdout.strip(),
        python=sys.version, scenario_sha256=scenario_hash, source_sha256=hashes,
        software=packages, openmodelica=openmodelica_version, platform=platform.platform(),
        cpu_count=os.cpu_count(), thread_settings={k: os.environ.get(k) for k in
            ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        dirty_patch_sha256=hashlib.sha256(diff.stdout).hexdigest()), indent=2))
