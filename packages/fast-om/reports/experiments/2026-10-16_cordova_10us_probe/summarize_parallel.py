"""Summarize the completed parallel measurements and declared comparisons."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
folder = HERE / "parallel_8_100_v1"
data = json.loads((folder / "results.json").read_text())
rows = data["records"]
summary = {}
for workers in (1, 8, 100):
    selected = [row for row in rows if row["workers"] == workers]
    values = lambda key: [min(r[key] for r in selected), max(r[key] for r in selected)]
    summary[workers] = dict(
        simulated_ms_per_wall_s=values("simulated_ms_per_wall_s"),
        median_wall_s=values("median_wall_s"),
        aggregate_wall_ms_per_10ms=values("aggregate_wall_ms_per_10ms"),
        allocated_cpu_ms_per_10ms=values("allocated_cpu_ms_per_10ms"),
        median_effective_cpu_count=values("median_effective_cpu_count"),
    )

rate8 = summary[8]["simulated_ms_per_wall_s"]
comparisons = dict(
    naps_coder=dict(reported_episode_wall_s=3636, simulated_episode_ms=100000,
                    simulated_ms_per_wall_s=100000 / 3636,
                    envpool8_equivalent_aggregate_wall_s=[100000 / rate8[1], 100000 / rate8[0]],
                    reported_training_to_measured_physics_rate_ratio=[v / (100000 / 3636) for v in rate8],
                    caveat="different model, timing scope, CPUs; baseline effective solver and actual core use not separately disclosed"),
    td3=dict(reported_wall_s=9000, assumed_nominal_decisions=20000,
             hardware_cores_assumed=4, normalized_hardware_cores=8,
             normalized_nominal_wall_s=4500, normalized_nominal_wall_ms_per_decision=225,
             normalized_allocated_cpu_ms_per_decision=1800,
             caveat="user-requested ideal 2x throughput; actual decisions and decision duration unreported; cannot derive simulated ms/s or comparable EnvPool wall time"),
)
result = dict(measured=summary, comparisons=comparisons)
(folder / "comparison.json").write_text(json.dumps(result, indent=2))

def span(values, decimals=2):
    return f"{values[0]:.{decimals}f}–{values[1]:.{decimals}f}"

lines = [
    "# 10 μs EnvPool 八核与百逻辑 CPU 吞吐实测", "",
    "　　本次使用与单核探针相同的原始 39 节点电气模型及已验证摘要的 C++ 扩展。内部积分步长 10 μs，决策间隔 10 ms。每个环境独立推进 0.2 秒；每组预热一次，正式重复三次并取墙钟中位数。计时包含电气推进、完整信号返回、非有限值和时间检查，不包含重置、初始化、导出及 RL 训练。", "",
    "　　8 工作线程绑定逻辑 CPU 0–7，对应 8 个不同物理核心。100 工作线程绑定逻辑 CPU 0–99，对应 56 个物理核心及部分 SMT 线程；机器配额为 100 个逻辑 CPU 的运行时间。100 工作线程不能表述为 100 个物理核心。每组环境数量等于工作线程数。", "",
    "| 工作线程 | 每秒合计推进仿真时间 | 聚合每次推进 10 ms 的耗时 | 分配 CPU 时间预算每次推进 10 ms | 实际平均 CPU 占用 |",
    "|---|---:|---:|---:|---:|",
]
for workers in (1, 8, 100):
    r = summary[workers]
    lines.append(f"| {workers} | {span(r['simulated_ms_per_wall_s'])} ms | {span(r['aggregate_wall_ms_per_10ms'])} ms | {span(r['allocated_cpu_ms_per_10ms'])} ms | {span(r['median_effective_cpu_count'])} 个逻辑 CPU |")
lines += ["", "　　8 工作线程的聚合吞吐高于本次 100 工作线程。高线程配置的性能下降原因尚未通过剖析确定，未依据线程数进行线性外推。两种工况均未发生求解失败，所有槽位最终频率、相角、功率、电压及实际开断时刻与此前单环境同精度参照逐值一致。", "",
          "　　NAPS Coder 基线每回合物理时长 100 秒、训练耗时 3636 秒，折合 27.50 仿真毫秒/墙钟秒。本地 8 核与该数值的比值为 " + span(comparisons['naps_coder']['reported_training_to_measured_physics_rate_ratio']) + "。这项比值比较不同模型的训练耗时与环境耗时，不能作为同任务纯求解器加速比。将 100 秒物理总量按本地多环境聚合速度折算，需要 " + span(comparisons['naps_coder']['envpool8_equivalent_aggregate_wall_s']) + " 秒；该计算不代表单条 100 秒轨迹的延迟。", "",
          "　　TD3 使用 9000 秒、最多 20000 次决策的论文设置，按要求将 4 核吞吐理想翻倍至 8 核，名义总耗时为 4500 秒、每决策 225 ms。决策推进时长缺失，因此没有计算本地执行其等量物理仿真的耗时。", "",
          "　　分配 CPU 时间预算以 C×T/N 计算，C 为声明的分配 CPU 数，T 为墙钟，N 为全部实例合计推进次数。它与实际 CPU 时间不同，实际进程 CPU 时间已记录在 results.json。论文未报告实际用核数，NAPS 按 8 核整机预算折算的值不能解释为实际 CPU 消耗。", "",
          "　　原始每轮耗时、CPU 拓扑、摘要与正确性检查保存在 results.json；comparison.json 保存换算结果。复现入口为上级目录 benchmark_parallel.py，输出目录要求不存在。"]
(folder / "report.md").write_text("\n".join(lines) + "\n")
print(json.dumps(result, indent=2))
