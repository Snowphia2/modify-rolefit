"""读取 proc 采样 CPU 与线程状态，不改变被测程序。"""

import collections
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def locate():
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                cmd = (p / "cmdline").read_bytes().split(b"\0")
                if len(cmd) > 1 and cmd[1] in [
                    b"tools/parallel_high_threads.py",
                    b"tools/parallel_near_capacity.py",
                ]:
                    return int(p.name)
            except OSError:
                pass
    raise RuntimeError("未找到基准进程")


def cpu():
    return [
        list(map(int, l.split()[1:]))
        for l in Path("/proc/stat").read_text().splitlines()
        if l.startswith("cpu")
    ]


def threads(pid):
    result = {}
    for p in Path(f"/proc/{pid}/task").iterdir():
        try:
            f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            result[int(p.name)] = (
                int(f[11]) + int(f[12]),
                f[0],
                (p / "wchan").read_text().strip(),
                int(f[36]),
            )
        except OSError:
            pass
    return result


pid = locate()
hz = os.sysconf("SC_CLK_TCK")
rows = []
for _ in range(5):
    start = time.monotonic()
    a = cpu()
    ta = threads(pid)
    ca = Path("/sys/fs/cgroup/cpu.stat").read_text()
    time.sleep(2)
    elapsed = time.monotonic() - start
    b = cpu()
    tb = threads(pid)
    cb = Path("/sys/fs/cgroup/cpu.stat").read_text()
    use = {tid: (value[0] - ta[tid][0]) / hz / elapsed for tid, value in tb.items() if tid in ta}
    diff = [y - x for x, y in zip(a[0], b[0])]
    busy = 1 - (diff[3] + diff[4]) / sum(diff)
    parse = lambda s: dict(l.split() for l in s.splitlines())
    c1, c2 = parse(ca), parse(cb)
    row = dict(
        pid=pid,
        process_cpu_cores=sum(use.values()),
        host_busy_fraction=busy,
        host_busy_logical_cpus=busy * (len(a) - 1),
        thread_count=len(tb),
        active_threads=sum(v > 0.5 for v in use.values()),
        main_thread_cpu=use.get(pid, 0),
        states=dict(collections.Counter(v[1] for v in tb.values())),
        wait_channels=dict(collections.Counter(v[2] for v in tb.values())),
        cgroup_throttled_seconds=(int(c2["throttled_usec"]) - int(c1["throttled_usec"])) / 1e6,
        hottest_threads=sorted(
            [
                dict(tid=t, cpu_cores=u, state=tb[t][1], wchan=tb[t][2], processor=tb[t][3])
                for t, u in use.items()
            ],
            key=lambda x: -x["cpu_cores"],
        )[:8],
        benchmark_latest=(ROOT / "reports/parallel_high_threads.log").read_text().splitlines()[-1],
    )
    rows.append(row)
    print(json.dumps(row, ensure_ascii=False), flush=True)
(ROOT / ("reports/" + (sys.argv[1] if len(sys.argv) > 1 else "cpu_sample") + ".json")).write_text(
    json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
)
