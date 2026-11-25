"""把本机已编译扩展及冻结模型打包为 Linux CPython 3.12 wheel。"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
stage = ROOT / "build/wheel_stage"
if stage.exists():
    shutil.rmtree(stage)
pkg = stage / "envpool"
pkg.mkdir(parents=True)
source = ROOT / "vendor/envpool/envpool"
for name in ["__init__.py", "entry.py", "registration.py"]:
    shutil.copy2(source / name, pkg / name)
shutil.copytree(source / "python", pkg / "python", ignore=shutil.ignore_patterns("__pycache__"))
family = pkg / "openmodelica"
shutil.copytree(
    source / "openmodelica",
    family,
    ignore=shutil.ignore_patterns("__pycache__", "*.h", "*.cc", "BUILD"),
)
assets = family / "assets"
assets.mkdir()
for name in [
    "fault39_h0.001.bin",
    "fault39_h0.0001.bin",
    "load39_harmonic_foh_h0.0001_warmup20.bin",
    "fault118_69.bin",
    "fault118_69_89.bin",
    "fmu39.bin",
]:
    shutil.copy2(ROOT / "artifacts" / name, assets / name)
fmu = assets / "fmu39"
fmu.mkdir()
for name in ["guid.txt", "interface.json"]:
    shutil.copy2(ROOT / "artifacts/fmu39" / name, fmu / name)
for folder in ["binaries", "resources"]:
    shutil.copytree(ROOT / "artifacts/fmu39" / folder, fmu / folder)
shutil.copytree(ROOT / "vendor/blas", family / "lib")
shutil.copy2("/lib/x86_64-linux-gnu/libsuperlu.so.5", family / "lib/libsuperlu.so.5")
for library in family.glob("*.so"):
    subprocess.run(
        [str(ROOT / ".venv/bin/patchelf"), "--set-rpath", "$ORIGIN/lib", str(library)], check=True
    )
# FMU 的运行时库使用包内相对路径，避免 wheel 依赖实验目录。
for library in (fmu / "binaries/linux64").glob("*.so*"):
    subprocess.run(
        [str(ROOT / ".venv/bin/patchelf"), "--set-rpath", "$ORIGIN", str(library)], check=True
    )
licenses = family / "licenses"
licenses.mkdir()
shutil.copy2(ROOT / "vendor/envpool/LICENSE", licenses / "EnvPool.txt")
shutil.copy2(ROOT / "vendor/+repositories+com_google_absl/LICENSE", licenses / "Abseil.txt")
shutil.copy2(ROOT / "vendor/+repositories+pybind11/LICENSE", licenses / "pybind11.txt")
scipy_path = ROOT / ".venv/lib/python3.12/site-packages/scipy-1.18.1.dist-info/licenses/LICENSE.txt"
if scipy_path.exists():
    shutil.copy2(scipy_path, licenses / "SciPy_OpenBLAS.txt")
(stage / "setup.py").write_text("""from setuptools import setup
from setuptools.dist import Distribution
class BinaryDistribution(Distribution):
    def has_ext_modules(self):return True
setup(name="openmodelica-envpool-lab",version="0.1.0",packages=["envpool","envpool.python","envpool.openmodelica"],
      package_data={"envpool.openmodelica":["**/*"]},include_package_data=True,distclass=BinaryDistribution,
      install_requires=["numpy==2.5.3","gymnasium==1.4.0","dm-env==1.6","optree==0.20.0"],
      description="OpenModelica C++ EnvPool 本机验证版本")
""")
subprocess.run(
    [sys.executable, "setup.py", "bdist_wheel", "--dist-dir", str(ROOT / "artifacts/wheels")],
    cwd=stage,
    check=True,
)
print(
    json.dumps(
        {"wheel_files": [str(p) for p in (ROOT / "artifacts/wheels").glob("*.whl")]},
        ensure_ascii=False,
    )
)
