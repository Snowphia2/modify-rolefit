# 10 台 VSG 三相 EMT 迁移实现

　　当前入口为根目录 [README](../README.md)、[使用说明](../docs/usage.md)和[状态记录](../docs/status.md)。2026-10-09 已修复掩码作用域参数漏提，当前 VSG1/VSG3 M=0.2、VSG2 D=0.02。修正后的 10.7 秒切除仿真显示 VSG2 持续失步。下文 `final_v2`、旧负荷扫描和相关精度记录属于修复前历史实验，不能用于原模型稳定性结论。

　　本目录按根目录 `PLAN.md` 提取 `IEEEcase39_全VSG/NE39bus.slx` 的实例参数和电气端口连线，生成 OpenModelica 连续时间三相模型。原始 SLX 与 MATLAB 参数文件保持原状。当前模型为迁移候选，跨工具一致性尚未验收；实施状态与限制见 `reports/execution_status.md`。

## 环境与入口

　　已验证环境为 Ubuntu 22.04 amd64、OpenModelica 1.27.1、Modelica Standard Library 4.1.0、Python 3.12。精确 Python 依赖在 `environment/requirements.lock`，硬件与编译器记录在 `environment/environment.json`。Ubuntu 安装脚本为 `environment/install_ubuntu.sh`，运行前需已有 `uv` 且具备 apt 安装权限；该脚本会配置官方 apt 软件源并安装指定版本。Python 通过 `subprocess` 调用 `omc` 命令行；OpenModelica 禁止 root 启动 OMPython ZMQ 服务，因此本实现采用 CLI。

```bash
.venv/bin/python openmodelica_vsg/scripts/check_environment.py
.venv/bin/python openmodelica_vsg/scripts/extract_topology.py
.venv/bin/python openmodelica_vsg/scripts/extract_components.py
.venv/bin/python openmodelica_vsg/scripts/extract_controls.py
.venv/bin/python openmodelica_vsg/scripts/generate_network.py
.venv/bin/python openmodelica_vsg/scripts/run_case.py --case B0 --stop 2
```

　　以上示例以项目根目录为当前目录。业务脚本内部使用脚本位置定位文件，从其他目录启动时可使用脚本绝对路径。运行入口的完整参数由 `run_case.py --help` 提供；输出间隔与积分最大步长分别配置。`build/` 保存生成程序、原始结果及编译日志，`results/` 保存标准化 CSV 和实验元数据；二者均不纳入源码版本管理。

## 验证与来源

```bash
.venv/bin/python openmodelica_vsg/scripts/test_controls.py --require-omc
.venv/bin/python openmodelica_vsg/scripts/test_components.py
.venv/bin/python openmodelica_vsg/scripts/test_transformers.py
.venv/bin/python openmodelica_vsg/scripts/test_single_machine.py
.venv/bin/python -m pytest -q openmodelica_vsg/tests
```

　　`data/extracted/` 保存可追溯的拓扑、控制器和元件清单，`reports/topology.md`、`reports/controls.md`、`reports/components.md` 说明映射依据。Modelica 根包为 `modelica/VSG39/package.mo`，包含元件、控制器、生成网络及独立测试模型。

　　源负荷模块的 `LoadType=constant PQ` 用于 powergui 负荷流初始化；运行时为被动并联 RLC。当前 19 个负荷的额定无功参数均为零，负荷阶跃采用额外电阻支路。D1-Yg 的相移方向按 SPS 官方 Dy11 定义核查，实际参数独立测试测得二次侧领先约 30 度。连续 Modelica 电路仍与源模型 powergui 100 微秒 Tustin 存在数值方法差别。

## MATLAB 参考与验收

　　`matlab/export_effective_parameters.m` 用于在兼容 MATLAB/SPS 环境导出实际参数；`matlab/export_reference.m` 在副本中增加测量并导出参考结果。两份脚本尚未在 MATLAB 执行，使用说明和信号单位见 `reports/reference_protocol.md`。`scripts/compare_reference.py` 检查实验、初始化和信号元数据，计算频率、相角、RMS 与功率误差；候选阈值保存在 `data/cases/thresholds_candidate.json`，尚未冻结。

　　当前启动方式标记为 `source_startup_candidate`，SPS 隐含初态与未连接 Sum 输入行为仍需核实。稳态初始化、MATLAB 波形对照及通过对照后的性能基准尚未完成，内部仿真成功不代表完整迁移验收通过。

## 修复前历史产物

　　本轮内部运行使用 `final_v2` 标识。`results/B0_20s_final_v2` 与 `results/F0_20s_final_v2` 保存20秒轨迹；`results/L5_11s_final_v2`、`results/L10_11s_final_v2`、`results/L20_11s_final_v2` 保存11秒负荷阶跃。对应 `build/network_*_final_v2/source_snapshot/` 保存编译时源码和数据。未带该标识的旧版运行、失败快照和短时检查保留供排查，不能替代最终版本证据。

　　`scripts/verify_artifacts.py --tag final_v2` 校验完成状态、源码快照及原始/标准化CSV哈希；该脚本通过只表示产物完整性，不表示SPS等价性。轨迹图和观测指标见 `reports/dynamics.md`，短时精度记录见 `reports/convergence.json`。

## 本地源模型精度基准

　　当前默认精度依据原始 `NE39bus.slx`：powergui使用Tustin、100微秒采样，连续控制使用ode23tb、相对容差1e-2、绝对容差0.1、最大步长1/60秒。原始值及来源哈希保存在 `environment/source_solver_settings.json`。OpenModelica运行入口默认采用相对容差1e-2和100微秒最大步长，不自动执行更细步长或加严容差试验。此默认设置尚未重新仿真验证；已有结果的原设置保存在各自快照与元数据中，未重新标记为新精度结果。

　　未来调用负荷扫描脚本时，源码快照与结果写入 `build/load_sweep_source_precision` 和 `results/load_sweep_source_precision`，避免覆盖此前 `load_sweep_v1` 的实验。先前更严设置的复核配置保留用于追溯，60秒延长运行已按范围调整中断。DASSL与源文件的混合求解机制不同，源绝对容差未被机械复制为DASSL全状态绝对容差。

　　现有分析器默认读取历史 `load_sweep_v1` 数据。分析未来新精度的扫描时，可通过 `--root openmodelica_vsg/results/load_sweep_source_precision/full` 指定新结果，并通过 `--output` 指定独立分析目录；`--no-report` 可保留历史报告。
