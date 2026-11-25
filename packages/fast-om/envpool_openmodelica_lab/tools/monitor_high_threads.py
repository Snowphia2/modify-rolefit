"""各线程档采样 CPU，占用记录与被测配置对应。"""

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
seen = set()
while len(seen) < 4:
    p = ROOT / "reports/parallel_high_threads.json"
    if p.exists():
        rows = json.loads(p.read_text())
        for threads in [32, 48, 64, 80]:
            # 当前档第一个配置完成后，下一阶段测量仍使用相同工作线程数。
            if threads not in seen and any(r["threads_per_process"] == threads for r in rows):
                target = ROOT / f"reports/cpu_sample_{threads}.log"
                with target.open("w") as f:
                    result = subprocess.run(
                        [
                            str(ROOT / ".venv/bin/python"),
                            str(ROOT / "tools/sample_cpu.py"),
                            f"cpu_sample_{threads}",
                        ],
                        cwd=ROOT,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                    )
                if result.returncode == 0:
                    seen.add(threads)
    time.sleep(5)
