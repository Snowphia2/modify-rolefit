"""扩展大批量环境数，并增加固定资源配置的重复测量。"""

import json
from pathlib import Path

from parallel_sweep import measure

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
        for phase in ["steady", "events"]:
            for n in [128, 256]:
                for threads in [8, 16]:
                    row = measure(task, n, 1, threads, phase, 24, 3)
                    rows.append(row)
                    (ROOT / "reports/parallel_large.json").write_text(
                        json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
                    )
                    print(task, phase, n, threads, round(row["throughput_median"]), flush=True)
    # 相同总资源下比较进程划分，九次重复用于观察排名稳定性。
    rows = []
    for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
        for phase in ["steady", "events"]:
            for processes, threads in [(1, 16), (2, 8), (4, 4)]:
                row = measure(task, 64, processes, threads, phase, 24, 9)
                rows.append(row)
                (ROOT / "reports/parallel_confirm.json").write_text(
                    json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
                )
                print(
                    "复测",
                    task,
                    phase,
                    processes,
                    threads,
                    round(row["throughput_median"]),
                    flush=True,
                )


if __name__ == "__main__":
    main()
