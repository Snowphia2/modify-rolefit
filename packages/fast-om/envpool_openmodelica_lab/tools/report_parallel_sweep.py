"""汇总同批次吞吐、尾延迟及进程通信代价。"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
source = json.loads((ROOT / "reports/parallel_sweep.json").read_text())
rows = source["results"]
large_path = ROOT / "reports/parallel_large.json"
if large_path.exists():
    rows += json.loads(large_path.read_text())
confirm_path = ROOT / "reports/parallel_confirm.json"
confirm = json.loads(confirm_path.read_text()) if confirm_path.exists() else []
tasks = list(dict.fromkeys(r["task"] for r in rows))
lines = [
    "# EnvPool 并行环境、线程与进程数量基准",
    "",
    "　　各配置使用相同零动作与 0.01 秒决策间隔。每个配置测量三次，每次 24 个批次，报告吞吐中位数。吞吐计数为联合电网决策步，未乘 VSG 数量。初始化、一次预热和重置位于计时区间之外。",
    "",
    "　　稳定阶段覆盖仿真 0 至 0.24 秒，故障时间配置为 10 秒；故障阶段在 0.08 秒施加故障，持续 0.07 秒后发出三相开断命令。两阶段均返回完整观测、critic、电气状态与诊断。多进程模式每批次通过 multiprocessing Pipe 向主进程传回完整结果，其序列化和通信时间计入测量。",
    "",
    "　　每个子进程持有一个真实 EnvPool，各进程拥有相同数量的环境。环境总数保持一致。工作线程总数最高 16，数值库线程数为 1。不同配置依次执行；同机其他任务继续运行，因此读数包含系统负载波动。",
    "",
    f"　　原始记录包含 {len(rows)} 个配置，每个配置均检查数值有效性和回合结束标记。本基准未包含策略网络推理。",
    "",
    "## 每种后端与阶段的最高吞吐",
    "",
    "| 后端 | 阶段 | 总环境数 | 进程 × 每进程线程 | 步每秒 | 批次 P95 毫秒 |",
    "| --- | --- | --- | --- | --- | --- |",
]
for task in tasks:
    for phase in ["steady", "events"]:
        group = [r for r in rows if r["task"] == task and r["phase"] == phase]
        if not group:
            continue
        best = max(group, key=lambda r: r["throughput_median"])
        lines.append(
            f"| {task} | {'稳定' if phase == 'steady' else '故障'} | {best['total_envs']} | {best['processes']} × {best['threads_per_process']} | {best['throughput_median']:.0f} | {best['batch_latency_p95_ms']:.2f} |"
        )
for task in tasks:
    for phase in ["steady", "events"]:
        group = [r for r in rows if r["task"] == task and r["phase"] == phase]
        if not group:
            continue
        lines += [
            "",
            f"## {task} {'稳定阶段' if phase == 'steady' else '故障阶段'}",
            "",
            "| 总环境数 | 进程数 | 每进程线程数 | 总工作线程数 | 吞吐中位数 步每秒 | 批次 P95 毫秒 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in sorted(
            group, key=lambda r: (r["total_envs"], r["processes"], r["threads_per_process"])
        ):
            lines.append(
                f"| {r['total_envs']} | {r['processes']} | {r['threads_per_process']} | {r['total_worker_threads']} | {r['throughput_median']:.0f} | {r['batch_latency_p95_ms']:.2f} |"
            )
lines += [
    "",
    "## 同资源进程对照",
    "",
    "| 后端 | 阶段 | 总环境数 | 总工作线程数 | 单进程步每秒 | 多进程配置 | 多进程步每秒 | 多进程除以单进程 |",
    "| --- | --- | --- | --- | --- | --- | --- | --- |",
]
for r in rows:
    if r["processes"] == 1:
        continue
    match = next(
        (
            x
            for x in rows
            if x["task"] == r["task"]
            and x["phase"] == r["phase"]
            and x["total_envs"] == r["total_envs"]
            and x["processes"] == 1
            and x["threads_per_process"] == r["total_worker_threads"]
        ),
        None,
    )
    if match:
        a = match["throughput_median"]
        b = r["throughput_median"]
        lines.append(
            f"| {r['task']} | {r['phase']} | {r['total_envs']} | {r['total_worker_threads']} | {a:.0f} | {r['processes']} × {r['threads_per_process']} | {b:.0f} | {b / a:.2f} |"
        )
lines += [
    "",
    "　　多进程采用完整结果传递，不能据此否定共享内存、减少诊断输出或每进程独立推理的方案。各方案需要另行测量。批次总环境数增加时，每批次延迟与总吞吐可能同时增加；训练配置需结合策略网络批量效率选择。",
    "",
]
if confirm:
    lines += [
        "",
        "## 九次重复的固定资源复测",
        "",
        "| 后端 | 阶段 | 总环境数 | 进程 × 每进程线程 | 吞吐中位数 | 最低吞吐 | 最高吞吐 | 批次 P95 毫秒 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in confirm:
        lines.append(
            f"| {r['task']} | {r['phase']} | {r['total_envs']} | {r['processes']} × {r['threads_per_process']} | {r['throughput_median']:.0f} | {r['throughput_min']:.0f} | {r['throughput_max']:.0f} | {r['batch_latency_p95_ms']:.2f} |"
        )
(ROOT / "reports/parallel_sweep.md").write_text("\n".join(lines))
fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 4 * len(tasks)), squeeze=False)
for i, task in enumerate(tasks):
    for j, phase in enumerate(["steady", "events"]):
        ax = axes[i, j]
        for n in [1, 4, 16, 64, 128, 256]:
            g = sorted(
                [
                    r
                    for r in rows
                    if r["task"] == task
                    and r["phase"] == phase
                    and r["total_envs"] == n
                    and r["processes"] == 1
                ],
                key=lambda r: r["threads_per_process"],
            )
            if g:
                ax.plot(
                    [r["threads_per_process"] for r in g],
                    [r["throughput_median"] for r in g],
                    marker="o",
                    label=f"{n} envs",
                )
        ax.set_title(f"{task} / {phase}")
        ax.set_xlabel("EnvPool worker threads (one process)")
        ax.set_ylabel("Joint environment steps / second")
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.grid(alpha=0.3)
        ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "reports/parallel_sweep.png", dpi=150)
plt.close(fig)
print(f"已汇总 {len(rows)} 个配置")
