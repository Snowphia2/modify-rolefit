"""按 2048、1024、512 顺序比较环境数量，保持 16 个工作线程。"""

import json
from pathlib import Path

from parallel_sweep import measure

ROOT = Path(__file__).resolve().parents[1]


def report(rows):
    previous = json.loads((ROOT / "reports/parallel_large.json").read_text())
    base = json.loads((ROOT / "reports/parallel_sweep.json").read_text())["results"]
    combined = [
        r for r in base + previous if r["processes"] == 1 and r["threads_per_process"] == 16
    ] + rows
    lines = [
        "# 2048、1024、512 个并行环境基准",
        "",
        "　　固定单进程、16 个 EnvPool 工作线程和一条数值库线程。各配置依次执行，采用零动作、1 ms 积分、10 ms 决策间隔。每个配置测量三次，每次 24 个批次，吞吐按联合电网决策步统计。完整观测、critic 与诊断状态回传包含在计时中；初始化、24 步预热及重置不计入吞吐。初始化列包含建池与预热。",
        "",
        "　　稳定阶段仿真区间为 0 至 0.24 秒，故障在 10 秒；故障阶段在 0.08 秒施加故障，0.15 秒发出开断命令。64 至 256 个环境的数据来自前一轮，512 至 2048 个环境为本轮实测。同机其他任务继续运行，读数包含系统负载波动。",
        "",
    ]
    for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
        for phase in ["steady", "events"]:
            lines += [
                f"## {task} {'稳定阶段' if phase == 'steady' else '故障阶段'}",
                "",
                "| 环境数 | 吞吐中位数 步每秒 | 最低至最高 | 批次 P95 毫秒 | 建池与预热 秒 |",
                "| --- | --- | --- | --- | --- |",
            ]
            for r in sorted(
                [
                    x
                    for x in combined
                    if x["task"] == task and x["phase"] == phase and x["total_envs"] >= 64
                ],
                key=lambda x: x["total_envs"],
            ):
                lines.append(
                    f"| {r['total_envs']} | {r['throughput_median']:.0f} | {r['throughput_min']:.0f}–{r['throughput_max']:.0f} | {r['batch_latency_p95_ms']:.2f} | {r['startup_seconds']:.2f} |"
                )
            lines += [""]
    (ROOT / "reports/parallel_high_envs.md").write_text("\n".join(lines))


def main():
    target = ROOT / "reports/parallel_high_envs.json"
    rows = json.loads(target.read_text()) if target.exists() else []
    done = {(r["total_envs"], r["task"], r["phase"]) for r in rows}
    for n in [2048, 1024, 512]:
        for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
            for phase in ["steady", "events"]:
                if (n, task, phase) in done:
                    continue
                row = measure(task, n, 1, 16, phase, 24, 3)
                rows.append(row)
                tmp = target.with_suffix(".tmp")
                tmp.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
                tmp.replace(target)
                report(rows)
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in [
                                "task",
                                "phase",
                                "total_envs",
                                "throughput_median",
                                "batch_latency_p95_ms",
                                "startup_seconds",
                            ]
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    print(f"完成 {len(rows)} 个配置", flush=True)


if __name__ == "__main__":
    main()
