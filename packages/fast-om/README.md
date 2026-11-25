# IEEE 39 母线十台 VSG 模型迁移与实验

　　本仓库的仿真环境统一名称为 **Fast-OM**，对应 Fast OpenModelica。分区说明、Git 管理边界和目录对应见 [Fast-OM 环境说明](docs/fast-om.md)。

　　本仓库保存原始 Simulink 模型、参数提取工具、OpenModelica 三相电磁暂态候选实现，以及历史多智能体强化学习实验代码。当前主线是复现全 VSG 模型的故障动态。状态记录截至 2026-10-09，详见[当前状态](docs/status.md)。

　　2026-10-09 修复了逐机掩码参数作用域漏提：VSG1、VSG3 的有效 M 为 0.2，VSG2 的有效 D 为 0.02。重新编译后，10 秒投入、10.7 秒切除的故障导致 VSG2 持续失步。末五秒频率为 1.019225–1.036740 pu，与用户提供的 MATLAB Scope1 截图主要形态接近。尚无 MATLAB 原始轨迹的逐点误差验收。

![修正参数后的十机频率](docs/assets/mask_corrected_fault_10p7_full.png)

## 文档导航

| 文档 | 内容 |
|---|---|
| [当前状态](docs/status.md) | 有效参数、已验证结果、历史实验边界和待完成工作 |
| [使用说明](docs/usage.md) | 环境、提取、生成、运行、分析与测试命令 |
| [架构说明](docs/architecture.md) | 原模型到 Modelica 的数据链、模块职责和产物来源 |
| [IEEE118 MAPPO 训练说明](docs/ieee118_training.md) | 54智能体、回稳任务、单 minibatch、窄窗口课程、续训与精细验收 |
| [IEEE118 EnvPool 训练对照](docs/ieee118_envpool_training.md) | 0–1.5秒5M端到端、0–0.8秒起步的1M课程、原参数与精细评估 |
| [39 节点 MAPPO 训练](docs/vsg39_mappo_training.md) | 纯生存任务、单 minibatch 课程、最佳权重、复现命令与 EnvPool 实验方案 |
| [EnvPool 迁移与吞吐测试](docs/envpool_migration_performance.md) | Python 初始速度、C++ 并行峰值、CPU 占用与行为一致性验证 |
| [调试复盘](openmodelica_vsg/reports/2026-10-09_15-39_simulink_mask_debug_review.md) | Mask 作用域错误、MATLAB 核查工具与复核方法 |
| [四份技术材料](10VSG_技术材料/02_OpenModelica代码库使用说明.md) | 原文件记录、使用说明、修改指南和历史测试报告 |
| [历史计划](PLAN.md) | 初始迁移计划；完成状态以当前文档为准 |

## 最小运行入口

　　运行需要 Python 3.12、OpenModelica 及 Modelica Standard Library。已验证版本为 OpenModelica 1.27.1 和 MSL 4.1.0。下列命令从仓库根目录执行；完整安装与数据说明见[使用说明](docs/usage.md)。

```bash
.venv/bin/python openmodelica_vsg/scripts/extract_topology.py
.venv/bin/python openmodelica_vsg/scripts/extract_components.py
.venv/bin/python openmodelica_vsg/scripts/extract_controls.py
.venv/bin/python openmodelica_vsg/scripts/generate_network.py
.venv/bin/python openmodelica_vsg/scripts/run_case.py --case F0 --stop 20 \
  --interval 0.001 --max-step 0.0001 --tolerance 1e-6 \
  --tag mask_corrected_20261009 --timeout 2400
.venv/bin/python openmodelica_vsg/scripts/analyze_mask_corrected_fault.py
```

　　最后一个分析脚本针对上述标签与 10.7 秒切除场景。重新运行同一标签会更新对应产物；保存独立实验时应使用新标签并同步分析入口。运行脚本默认容差为 0.01，当前复核显式使用 $10^{-6}$；输出间隔与内部最大积分步长分别控制。

## 仓库与数据范围

　　两个 `IEEEcase39_*` 目录保存原始 `.slx`、R2022a 备份和 MATLAB 参数脚本。`openmodelica_vsg/` 保存实现；`docs/` 保存当前说明和少量关键实验图、分析摘要；`reports/` 保存技术审查与实验记录。新实验报告使用真实时间戳命名。完整 `build/`、`results/`、虚拟环境、Simulink 缓存和重复 ZIP 不纳入 Git，原文件继续保留在本地。

　　此前负荷扫描、故障持续时间扫描和 MAPPO 训练采用了错误的统一 M/D 基线。它们可以作为历史代码和数值实验记录，不能代表原 Simulink 的稳定边界或控制收益。历史负荷 MARL 入口仍含统一基线；新增独立短路后端和 MAPPO 环境采用修正逐机参数，已完成训练试验与数值检查，见[短路实验报告](openmodelica_vsg/reports/fault_mappo_implementation_results.md)及[运行说明](openmodelica_vsg/marl/FAULT_README.md)。新目标已取消回稳阈值，采用 0.3→0.4→0.5→0.6 秒纯生存课程和 30 秒回合，见[课程结果](openmodelica_vsg/reports/survival_curriculum_results.md)。三台同步机加七台 VSG 的混合模型尚未移植为可运行的 OpenModelica 模型。

　　最新实验使用 0.6–0.7 秒随机故障时长和 0.01 秒网格评估，见 [随机时长训练结果](openmodelica_vsg/reports/survival_random_0p6_0p7.md)。
