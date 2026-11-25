"""2048 个环境下扩展 EnvPool 工作线程，保留其他任务 CPU 余量。"""

import json
from pathlib import Path

from parallel_sweep import measure

ROOT = Path(__file__).resolve().parents[1]


def report(rows):
    baseline = [
        x
        for x in json.loads((ROOT / "reports/parallel_high_envs.json").read_text())
        if x["total_envs"] == 2048
    ]
    all_rows = baseline + rows
    lines = [
        "# 2048个环境的线程扩展基准",
        "",
        "　　固定单进程、2048个环境，比较16、32、48、64、80个工作线程。数值库线程数为1。每个配置测量三次，每次24个批次，采用1 ms积分、10 ms决策间隔，返回完整观测与诊断。初始化、预热和重置不计入吞吐。16线程数据来自上一轮，其余为本轮实测。同机训练任务继续运行。",
        "",
        "| 后端 | 阶段 | 工作线程 | 步每秒 中位数 | 最低至最高 | 相对16线程 | 批次P95 毫秒 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
        for phase in ["steady", "events"]:
            group = sorted(
                [x for x in all_rows if x["task"] == task and x["phase"] == phase],
                key=lambda x: x["threads_per_process"],
            )
            first = group[0]["throughput_median"]
            for r in group:
                lines.append(
                    f"| {task} | {phase} | {r['threads_per_process']} | {r['throughput_median']:.0f} | {r['throughput_min']:.0f}–{r['throughput_max']:.0f} | {r['throughput_median'] / first:.2f} | {r['batch_latency_p95_ms']:.1f} |"
                )
    (ROOT / "reports/parallel_high_threads.md").write_text("\n".join(lines) + "\n")


def main():
    target = ROOT / "reports/parallel_high_threads.json"
    rows = json.loads(target.read_text()) if target.exists() else []
    done = {(r["task"], r["phase"], r["threads_per_process"]) for r in rows}
    for threads in [32, 48, 64, 80]:
        for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
            for phase in ["steady", "events"]:
                if (task, phase, threads) in done:
                    continue
                row = measure(task, 2048, 1, threads, phase, 24, 3)
                rows.append(row)
                temp = target.with_suffix(".tmp")
                temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
                temp.replace(target)
                report(rows)
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in [
                                "task",
                                "phase",
                                "threads_per_process",
                                "throughput_median",
                                "batch_latency_p95_ms",
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    print(f"完成 {len(rows)} 个配置", flush=True)


if __name__ == "__main__":
    main()
