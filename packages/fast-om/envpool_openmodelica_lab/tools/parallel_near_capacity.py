"""已有80线程测量完成后，检查96线程的118节点吞吐与CPU占用。"""

import json
import time
from pathlib import Path

from parallel_sweep import measure

ROOT = Path(__file__).resolve().parents[1]


def main():
    while "完成 24 个配置" not in (ROOT / "reports/parallel_high_threads.log").read_text():
        time.sleep(5)
    rows = []
    for task in ["VSG118Fault-v0", "VSG118TwoFault-v0"]:
        for phase in ["steady", "events"]:
            row = measure(task, 2048, 1, 96, phase, 24, 3)
            rows.append(row)
            (ROOT / "reports/parallel_near_capacity.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
            print(task, phase, round(row["throughput_median"]), flush=True)


if __name__ == "__main__":
    main()
