"""核对原目录与冻结参照；运行前后的文件内容以 SHA-256 比较。"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / "oracle_manifest.json").read_text())["files"]
changed = []
for name, expected in manifest.items():
    copy = ROOT / "oracle" / name
    if not copy.exists() or hashlib.sha256(copy.read_bytes()).hexdigest() != expected:
        changed.append({"file": name, "location": "冻结副本"})
    original = ROOT.parent / name
    # 原目录可能有其他工作继续修改；记录变化，迁移程序没有该目录写入权限需求。
    if original.exists() and hashlib.sha256(original.read_bytes()).hexdigest() != expected:
        changed.append({"file": name, "location": "原目录"})
result = {"changed_files": changed, "snapshot_files": len(manifest)}
(ROOT / "reports/isolation.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
)
print(json.dumps(result, ensure_ascii=False))
if changed:
    raise SystemExit(1)
