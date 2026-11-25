"""汇总全部实测配置；保留原始来源与重复测量范围。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]
FILES = [
    "parallel_sweep",
    "parallel_large",
    "parallel_high_envs",
    "parallel_high_threads",
    "parallel_near_capacity",
]
rows = []
for name in FILES:
    data = json.loads((ROOT / f"reports/{name}.json").read_text())
    for row in data["results"] if isinstance(data, dict) else data:
        rows.append(dict(row, source=name))
confirm = json.loads((ROOT / "reports/parallel_confirm.json").read_text())
index = {
    (r["total_envs"], r["processes"], r["threads_per_process"], r["task"], r["phase"]): r
    for r in rows
}


def table(configs, source_index=index):
    lines = [
        "| 总环境数 | 进程数 | 每进程线程 | 39节点 稳定 / 故障 | 118单故障 稳定 / 故障 | 118双故障 稳定 / 故障 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for n, p, t in configs:
        values = []
        for task in TASKS:
            pair = []
            for phase in ["steady", "events"]:
                r = source_index.get((n, p, t, task, phase))
                pair.append(f"{r['throughput_median']:.0f}" if r else "未测")
            values.append(" / ".join(pair))
        lines.append(f"| {n} | {p} | {t} | " + " | ".join(values) + " |")
    return lines


configs = sorted(set((r["total_envs"], r["processes"], r["threads_per_process"]) for r in rows))
lines = [
    "# 39与118节点C++ EnvPool完整吞吐报告",
    "",
    "　　本报告汇总256个配置测量，其中238个常规扫描配置、18个九次重复复测配置。覆盖39节点故障、118节点单故障和118节点双故障三个C++后端。稳定阶段与故障阶段分别统计。原生FMU、负荷任务和完整策略训练未纳入本报告。",
    "",
    "## 测量口径",
    "",
    "　　吞吐单位为联合电网决策步每秒。一份电网完成一次决策推进计为一步，39节点的十个智能体和118节点的54个智能体不额外乘入计数。积分步长1 ms，决策间隔10 ms，每次测量24个同步批次。常规配置重复三次，报告吞吐中位数；固定资源复测重复九次。",
    "",
    "　　稳定阶段仿真区间为0至0.24秒，故障时间配置为10秒。故障阶段在0.08秒施加故障，0.15秒发出开断命令，测量区间包含接点事件和精细子步。两阶段均返回完整观测、critic、电气状态及诊断，检查数值有效性与回合结束标记。",
    "",
    "　　吞吐不包含初始化、预热、重置及策略推理。每个进程内部数值库线程数为1。多进程使用multiprocessing Pipe回传完整结果，通信与序列化计入耗时。各配置依次执行，同机其他任务继续运行。不同轮次有系统负载变化，因此三次扫描读数和九次复测分开报告。",
    "",
    "　　各表单元格采用“稳定阶段 / 故障阶段”，全部数值为步每秒。未测表示该配置未运行，不能用插值补全。",
    "",
    "## 环境数量与单进程线程数",
    "",
]
lines += table([c for c in configs if c[1] == 1 and c[0] <= 256])
lines += ["", "## 512至2048个环境与高线程数", ""]
lines += table([c for c in configs if c[1] == 1 and c[0] >= 512])
lines += [
    "",
    "## 多进程完整结果回传",
    "",
    "　　总工作线程数等于进程数乘以每进程线程数，总环境数平均分配到各进程。",
    "",
]
lines += table([c for c in configs if c[1] > 1])
ci = {
    (r["total_envs"], r["processes"], r["threads_per_process"], r["task"], r["phase"]): r
    for r in confirm
}
lines += ["", "## 64个环境、16个总工作线程的九次复测", ""]
lines += table([(64, 1, 16), (64, 2, 8), (64, 4, 4)], ci)
lines += [
    "",
    "## 延迟与测量波动完整明细",
    "",
    "| 后端 | 阶段 | 环境 / 进程 / 线程 | 吞吐中位数 | 最低—最高 | 批次P95毫秒 |",
    "| --- | --- | --- | --- | --- | --- |",
]
for r in rows + [dict(x, source="parallel_confirm") for x in confirm]:
    label = f"{r['total_envs']} / {r['processes']} / {r['threads_per_process']}" + (
        " 复测" if r["source"] == "parallel_confirm" else ""
    )
    lines.append(
        f"| {r['task']} | {r['phase']} | {label} | {r['throughput_median']:.0f} | {r['throughput_min']:.0f}—{r['throughput_max']:.0f} | {r['batch_latency_p95_ms']:.2f} |"
    )
lines += [
    "",
    "## CPU占用与结论",
    "",
    "　　硬件可见112个逻辑CPU，对应56个物理核心，cgroup配额为100个逻辑CPU的运行时间。32、48、64、80线程采样中，基准进程分别使用约31、46、62、78个逻辑CPU。96线程故障阶段的5秒schedstat采样相当于90.3个逻辑CPU持续运行，可运行但未获CPU的排队时间相当于0.02条线程。未观察到配额限流。",
    "",
    "　　118节点能够利用增加的工作线程。2048个环境下，单故障稳定阶段从16线程的5399增至80线程的14018、96线程的14021；故障阶段从1651增至4613和4662。80至96线程的新增收益有限，当前优先采用80线程有助于保留其他任务余量。双故障呈现相近趋势。",
    "",
    "　　39节点在2048个环境下增加工作线程没有收益，稳定阶段从16线程的8959降至80线程的6782。其原因尚未通过性能剖析确定；线程状态和CPU占用不能区分有效计算、内存等待和自旋竞争。",
    "",
    "　　增大环境数量与增大工作线程数量是不同操作。固定16线程时，118节点512至2048个环境的吞吐接近，批次延迟随环境数增大。39节点在这个区间的吞吐下降。2048个环境提供更大的任务队列，实际同时执行环境数量由工作线程数约束。",
    "",
    "　　固定64个环境、16个总工作线程的九次复测，118节点单进程领先；39节点故障阶段四进程各四线程为7089步每秒，相比单进程5039高约41%。该结论限定于完整结果经Pipe回传，不代表共享内存进程通信的性能。",
    "",
    "　　256个配置均完成仿真有效性检查。原目录与冻结副本3570个文件核对无变化。对拍正确性证据见原迁移验收报告，本轮性能测量不能替代完整训练或跨平台验收。",
    "",
    "## 原始结果文件",
    "",
]
for name in FILES + ["parallel_confirm"]:
    lines.append(f"- [{name}.json]({(ROOT / f'reports/{name}.json').resolve()})")
(ROOT / "reports/complete_throughput.md").write_text("\n".join(lines) + "\n")
(ROOT / "reports/complete_throughput.json").write_text(
    json.dumps(dict(results=rows, confirmation=confirm), ensure_ascii=False, indent=2) + "\n"
)
print("常规配置", len(rows), "复测配置", len(confirm), "表格配置行", len(configs))
# 供对话使用的主要完整表格。
print("\n".join(table([c for c in configs if c[1] == 1 and c[0] >= 64])))
print("\n".join(table([(64, 1, 16), (64, 2, 8), (64, 4, 4)], ci)))

if __name__ == "__main__":
    pass
