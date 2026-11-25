# 架构与数据流

　　仓库以 [`IEEEcase39_全VSG/NE39bus.slx`](../IEEEcase39_全VSG/NE39bus.slx) 和 [`NE39bus_data.m`](../IEEEcase39_全VSG/NE39bus_data.m) 为十台 VSG 迁移源。主要实现位于 [`openmodelica_vsg/`](../openmodelica_vsg/)。另一套三台同步机、七台 VSG 的 SLX 保留为源资料，不是当前十台 VSG 运行入口。

```text
SLX + MATLAB 参数脚本
  ├─ scripts/extract_topology.py   → data/extracted/topology.json
  ├─ scripts/extract_components.py → data/extracted/components.json
  └─ scripts/extract_controls.py   → data/extracted/controls.json
                 ↓
  scripts/generate_network.py → modelica/VSG39/Network.mo
                 ↓
  scripts/run_case.py → omc 编译与原生仿真 → build/ 原始产物
                 ↓
  results/ 标准化信号和元数据 → scripts/analyze_*.py / 绘图脚本
```

　　三个提取文件保存源文件哈希、实例参数和连接关系。生成器核对三个来源的 SLX 哈希，并要求 120 个逐相网络、34 条线路、13 台变压器、19 个负荷、10 台 VSG 和 1 个三相故障。源码与输出的映射依据见[拓扑记录](../openmodelica_vsg/reports/topology.md)、[元件记录](../openmodelica_vsg/reports/components.md)和[控制记录](../openmodelica_vsg/reports/controls.md)。

## Modelica 边界

　　[`Components.mo`](../openmodelica_vsg/modelica/VSG39/Components.mo)实现线路、变压器、负荷、受控电压源、源支路和故障元件。[`Controls.mo`](../openmodelica_vsg/modelica/VSG39/Controls.mo)实现十台 VSG 所用控制方程。[`Network.mo`](../openmodelica_vsg/modelica/VSG39/Network.mo)由生成器写出，连接各元件并加入 Bus 8 的电阻负荷阶跃支路。源负荷块的 `constant PQ` 用于负荷流初始化；运行时负荷按并联 RLC 参数实现，当前 19 个负荷的额定无功为零。

　　控制器按每台机器的 Mask 作用域解析有效参数。当前提取值为 VSG1 和 VSG3 的 $M=0.2,D=0.2$，VSG2 的 $M=0.02,D=0.02$，VSG4 至 VSG10 的 $M=0.02,D=0.2$。功率设定也逐机保存。控制方程使用 $10^9$ W 公共归一化基准；参数名 M、D 不代表未经换算的机械惯量与 SI 阻尼。[参数修复记录](../openmodelica_vsg/reports/2026-10-09_15-22_mask_parameter_correction.md)说明了原错误与溯源方法。

## 运行、分析与近似环境

　　[`run_case.py`](../openmodelica_vsg/scripts/run_case.py)为每次运行保存 Modelica、提取数据和源 SLX 的快照，生成 `.mos` 脚本并通过 `omc` 命令行编译、仿真。原始 CSV、日志及 `run.json` 位于 `openmodelica_vsg/build/`。通过终点、有限值等检查后，标准化信号和 `metadata.json` 位于 `openmodelica_vsg/results/`。[`analyze_runs.py`](../openmodelica_vsg/scripts/analyze_runs.py)、[`analyze_mask_corrected_fault.py`](../openmodelica_vsg/scripts/analyze_mask_corrected_fault.py)及绘图脚本读取这些运行产物。源码快照、编译参数、原始 CSV 和标准化 CSV 的哈希共同用于排查版本混用。

　　[`marl/build_linear.py`](../openmodelica_vsg/marl/build_linear.py)另从 Modelica 网络导出指定负荷工况的电气矩阵；[`marl/plant.py`](../openmodelica_vsg/marl/plant.py)在 Python 中耦合电气矩阵与 VSG 控制器，[`marl/env.py`](../openmodelica_vsg/marl/env.py)和[`marl/train.py`](../openmodelica_vsg/marl/train.py)供多智能体实验使用。这是独立的近似运行路径，需要用原生轨迹验证。现有矩阵、验证报告、训练记录和策略来自修复 Mask 参数前的模型；继续使用前须重新生成并验证。详见[MARL 目录说明](../openmodelica_vsg/marl/README.md)，其中旧实验成绩仅是历史记录。

## 验收状态

　　2026 年 10 月 9 日的逐机参数修复后，10 秒投入、10.7 秒切除的 F0 原生运行已重新编译。VSG2 频率呈持续失步，定性形态接近用户提供的 MATLAB Scope1 截图；具体指标见[故障复现记录](../openmodelica_vsg/reports/2026-10-09_15-39_simulink_mask_debug_review.md)。尚无机器可读的 MATLAB 参考轨迹完成逐点误差比较，也未验证 10.59 秒切除或精确临界切除时间。连续 Modelica 方程、DASSL 积分与源模型 SPS 的离散电气网络和初始化机制仍有差别。因此当前实现是迁移候选，不能宣称已达到 SPS 等价。

　　修复前的 `final_v2`、负荷扫描、故障扫描和 MARL 结果均采用十机统一 $M=0.02,D=0.2$。它们可用于追查旧版本的运行过程，不支持源 SLX 的稳定边界、故障临界时间或策略收益结论。
