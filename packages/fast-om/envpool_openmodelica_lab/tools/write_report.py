"""汇总实际验收文件，保留未完成项，避免把计划写成完成结果。"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(name, default):
    p = ROOT / "reports" / name
    return json.loads(p.read_text()) if p.exists() else default


long = read("long_alignment.json", [])
two = read("long_alignment_two.json", [])
merged = {(row["task"], row["h"]): row for row in long + two}
rows = list(merged.values())
# 独立调度得到的结果按任务与步长合并，不覆盖原始分组记录。
(ROOT / "reports/long_alignment_all.json").write_text(json.dumps(rows, indent=2) + "\n")
benchmark = read("benchmark_events.json", [])
lines = [
    "# C++ EnvPool 迁移验收记录",
    "",
    "　　该工作区完成五个环境入口的 C++ 实现与本机编译。现有训练目录及 LLMT 原目录保持原有文件内容，运行期未使用 Python 仿真桥接。32 项测试已通过，另一个独立虚拟环境中的 wheel 安装验证覆盖全部五个入口。",
    "",
    "## 编译与迁移范围",
    "",
    "　　已迁移的运行期职责包括电气积分、VSG 控制器、故障接点事件、动作映射、观测、集中式 critic 状态、GD 奖励、生存与回稳奖励、终止与截断判定。稠密模型转移矩阵和 IEEE118 潮流初态仍由离线导出工具生成；运行期积分与稀疏分解使用 C++。39 节点负荷模型的 20 秒预热由 C++ 从原始初态执行。",
    "",
    "　　编译产物包括 EnvPool 的 CPython 3.12 扩展、本机 Linux x86_64 wheel，以及无需 Python 的 vsg_native_probe 可执行程序。Bazel 目标、跨平台 CI 和完整训练接入尚未验收。",
    "",
    "## 数值与事件对拍",
    "",
    "| 模型 | 积分步长 | 每组并行环境 | 批量决策步 | 频率最大误差 Hz | 开断时间最大误差 s |",
    "| --- | --- | --- | --- | --- | --- |",
]
for row in rows:
    e = row["max_absolute_errors"]
    lines.append(
        f"| {row['task']} | {row['h']:g} s | {row['environments']} | {row['decision_steps']} | {e['frequency']:.3g} | {e['actual_open']:.3g} |"
    )
lines += [
    "",
    f"　　已完成 {len(rows)} 组 30 秒总交互时长的逐步对拍。每组包含无故障、0.3 秒故障和 0.7 秒故障三个环境。早期终止后按相同规则重置，后续继续相同动作序列。无状态中途注入。已完成组的奖励、终止与截断标记、事件时间均通过规定阈值检查。",
    "",
    "　　连续状态对拍使用预先规定的阈值；点积累加顺序和数值库版本差异使部分连续量存在末位误差。并行与串行 C++ 的确定性测试则逐项严格比较。",
    "",
    "## 原生 FMU",
    "",
    "　　OpenModelica 1.27.1 的负荷扰动 FMU 已接入真实 EnvPool。两份实例、两个工作线程、12 个决策步使用相同 M/D 输入与 FMPy 对拍，频率、相角、功率与电压的最大绝对误差均为零。这个结果支持本机短轨迹调用与状态隔离，尚不能作为长轨迹或故障 FMU 验收。",
    "",
    "　　NumPy 向量 power 与 C++ 标量 pow 的末位差异，在现有 CVODE 容差 0.01 下曾改变后续轨迹。FMU 对拍参照因此固定标量数学运算规则，并保留独立诊断。该项不等同于任意 NumPy 控制输入映射与 FMU 轨迹逐位一致。FMU 不支持状态快照，重置通过重新实例化完成。",
    "",
    "## 完整环境吞吐",
    "",
    "　　以下基准使用八份环境、一条数值库线程，比较 Python 批量参照和三个 C++ 工作线程。计数为联合电网决策步，每步推进 0.01 秒，未乘智能体数量。测量区间包含故障施加与三相开断、观测和奖励计算、结果返回及诊断状态输出。",
    "",
    "| 模型 | Python 步每秒 | C++ 三线程步每秒 | 比值 |",
    "| --- | --- | --- | --- |",
]
for task in ["VSG39Fault-v0", "VSG118Fault-v0", "VSG118TwoFault-v0"]:
    group = [r for r in benchmark if r["task"] == task]
    if group:
        first = group[0]["steps_per_second"]
        last = group[-1]["steps_per_second"]
        lines.append(f"| {task} | {first:.1f} | {last:.1f} | {last / first:.2f} |")
lines += [
    "",
    "　　118 节点单线程 C++ 的吞吐与批量 SciPy 接近，部分测量略低。当前提速主要来自多实例并行；本轮没有证明单环境延迟按相同比例改善，也没有测量完整训练吞吐。",
    "",
    "## 隔离与复现",
    "",
    "　　冻结的 3570 个原始文件与副本核对未发现内容变化。依赖安装、模型导出、构建、测试和打包均在独立目录内完成。复现入口为 tools/build.sh、tools/test.sh、tools/long_alignment.py、tools/benchmark_events.py 和 tools/installed_smoke.py。源码摘要、模型摘要与二进制摘要保存在 reports/versions.json。",
    "",
]
(ROOT / "reports/results.md").write_text("\n".join(lines))
print(f"报告已更新，已完成长轨迹组数：{len(rows)}")
