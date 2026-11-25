"""区分线程运行时间与可运行但未获CPU的排队时间。"""

import json
import time
from pathlib import Path


def locate():
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                c = (p / "cmdline").read_bytes().split(b"\0")
                if len(c) > 1 and c[1] == b"tools/parallel_near_capacity.py":
                    return p.name
            except OSError:
                pass
    raise RuntimeError("未找到96线程测试进程")


def sample(pid):
    d = {}
    for p in Path("/proc/" + pid + "/task").iterdir():
        try:
            d[p.name] = list(map(int, (p / "schedstat").read_text().split()))
        except OSError:
            pass
    return d


pid = locate()
a = sample(pid)
start = time.monotonic()
time.sleep(5)
b = sample(pid)
elapsed = time.monotonic() - start
run = sum((v[0] - a[k][0]) / 1e9 for k, v in b.items() if k in a)
wait = sum((v[1] - a[k][1]) / 1e9 for k, v in b.items() if k in a)
r = dict(
    pid=pid,
    elapsed=elapsed,
    thread_count=len(b),
    aggregate_running_cpu_seconds=run,
    aggregate_runnable_wait_seconds=wait,
    running_cpu_cores=run / elapsed,
    waiting_thread_equivalents=wait / elapsed,
)
Path("reports/scheduler_sample_96.json").write_text(json.dumps(r, indent=2) + "\n")
print(r)
