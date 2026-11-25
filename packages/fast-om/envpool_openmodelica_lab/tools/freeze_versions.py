"""保存实际编译环境、源码摘要和模型摘要。"""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
result = {
    "python": sys.version,
    "packages": {
        name: importlib.metadata.version(name)
        for name in [
            "numpy",
            "scipy",
            "pybind11",
            "gymnasium",
            "dm-env",
            "optree",
            "fmpy",
            "pytest",
        ]
    },
    "compiler": subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
    "openmodelica": subprocess.check_output(["omc", "--version"], text=True).strip(),
    "envpool_source_commit": "197a3523552ddbe180b1733a3c70d49a5895c62f",
    "models": {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "artifacts").glob("*.bin")
    },
    "native_sources": {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "native").rglob("*")
        if p.is_file() and "__pycache__" not in str(p)
    },
}
result["envpool_core_sha256"] = {
    str(p.relative_to(ROOT / "vendor/envpool")): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in (ROOT / "vendor/envpool/envpool/core").glob("*.h")
}
result["compiled_artifacts"] = {
    str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
    for p in list((ROOT / "vendor/envpool/envpool/openmodelica").glob("*.so"))
    + [ROOT / "build/vsg_native_probe"]
}
(ROOT / "reports/versions.json").write_text(json.dumps(result, indent=2) + "\n")
print("版本与源码摘要已保存")
