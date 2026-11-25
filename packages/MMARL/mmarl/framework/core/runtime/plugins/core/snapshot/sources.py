"""可复用的源代码快照；保留模块路径和内容散列，不加载模型权重。"""

import hashlib
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
from collections.abc import Sequence


def capture_sources(destination: Path, modules: Sequence[str], files: Sequence[Path] = ()) -> None:
    """复制声明的模块及场景文件；历史快照不覆盖，散列用于检查内容。"""
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for name in dict.fromkeys(modules):
        spec = importlib.util.find_spec(name)
        if spec is None:
            raise ValueError(f'Cannot snapshot module {name}')
        package = spec.submodule_search_locations is not None
        if package:
            roots = dict.fromkeys(Path(p).resolve() for p in spec.submodule_search_locations or ())
            sources = [(path, Path(*name.split('.')) / path.relative_to(root))
                       for root in roots for path in sorted(root.rglob('*.py'))]
        elif spec.origin is not None and Path(spec.origin).is_file():
            sources = [(Path(spec.origin).resolve(), Path(*name.split('.')).with_suffix('.py'))]
        else:
            raise ValueError(f'Cannot snapshot source for module {name}')
        for path, relative in sources:
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            records.append(dict(module=name, source=str(path), snapshot=str(relative),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    for index, path in enumerate(dict.fromkeys(p.resolve() for p in files)):
        relative = Path('inputs') / str(index) / path.name
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        records.append(dict(source=str(path), snapshot=str(relative),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (destination / 'manifest.json').write_text(json.dumps(records, indent=2))
    (destination / 'runtime.json').write_text(json.dumps(dict(
        python=sys.version, platform=platform.platform(),
        packages={d.metadata['Name']: d.version for d in importlib.metadata.distributions()
                  if d.metadata['Name']},
    ), indent=2))
