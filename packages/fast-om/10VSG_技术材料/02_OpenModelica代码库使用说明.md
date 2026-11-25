# OpenModelica 代码库使用说明

## 适用范围

　　本代码库位于 [`openmodelica_vsg/`](../openmodelica_vsg/)。Python 脚本提取原模型、生成网络、启动计算并整理结果。三相电路和 10 台 VSG 的动态方程由 Modelica 描述。电路求解由 OpenModelica 完成。

　　本文全部命令以仓库根目录为当前目录。这里的“仓库根目录”指包含 `PLAN.md`、`IEEEcase39_全VSG/` 和 `openmodelica_vsg/` 的目录。

## 环境安装

　　已验证环境为 Ubuntu 22.04 amd64、OpenModelica 1.27.1、Modelica Standard Library 4.1.0 和 Python 3.12。[依赖锁定文件](../openmodelica_vsg/environment/requirements.lock)记录 Python 包版本。[环境记录](../openmodelica_vsg/environment/environment.json)记录本次实验环境。

　　安装脚本要求系统已有 `uv`，并具有执行 `apt-get` 的权限。该脚本安装指定版本的 `omc`、Python 依赖和 Modelica 标准库。安装脚本还执行一个三相 RL 环境检查。

```bash
bash openmodelica_vsg/environment/install_ubuntu.sh
```

　　环境已经安装时，以下命令检查当前 `omc` 和 Python 环境。`check_environment.py` 会运行短时 RL 算例，并核对解析解。

```bash
.venv/bin/python openmodelica_vsg/scripts/check_environment.py
```

　　脚本使用 Python 的 `subprocess` 调用 `omc` 命令行。本机以 root 身份运行时，OpenModelica 不开放未认证的 OMPython ZMQ 服务。因此，这套入口使用 `omc` 命令行。

## 目录和数据流

| 位置 | 内容 |
|---|---|
| [`IEEEcase39_全VSG/`](../IEEEcase39_全VSG/) | 原始 `NE39bus.slx` 和 `NE39bus_data.m` |
| [`data/extracted/`](../openmodelica_vsg/data/extracted/) | 从原始文件提取的拓扑、元件和控制参数 JSON |
| [`data/cases/`](../openmodelica_vsg/data/cases/) | 单案例、负荷扫描及候选阈值配置 |
| [`modelica/VSG39/`](../openmodelica_vsg/modelica/VSG39/) | 元件、控制器和三相网络 Modelica 源码 |
| [`scripts/`](../openmodelica_vsg/scripts/) | 提取、生成、运行、分析和检查入口 |
| `openmodelica_vsg/build/` | 编译程序、原始结果、日志和源码快照 |
| `openmodelica_vsg/results/` | 标准化结果或负荷扫描的原始信号及元数据 |
| [`reports/`](../openmodelica_vsg/reports/) | 实验记录和验证记录 |

　　`build/` 和 `results/` 不纳入源码版本管理。运行结果的 `metadata.json` 记录参数、状态和哈希。源码快照记录该次编译实际使用的输入。

## 提取和生成网络

　　下列命令从当前原始文件更新三个 JSON，然后生成 `Network.mo`。脚本从自身路径定位项目目录。

```bash
.venv/bin/python openmodelica_vsg/scripts/extract_topology.py
.venv/bin/python openmodelica_vsg/scripts/extract_components.py
.venv/bin/python openmodelica_vsg/scripts/extract_controls.py
.venv/bin/python openmodelica_vsg/scripts/generate_network.py
```

　　三个提取结果分别保存为 `topology.json`、`components.json` 和 `controls.json`。[网络生成器](../openmodelica_vsg/scripts/generate_network.py)写入 [`Network.mo`](../openmodelica_vsg/modelica/VSG39/Network.mo)。重新生成会覆盖该文件。因此，网络修改需要进入原始数据、提取逻辑或生成器。

　　[单案例配置](../openmodelica_vsg/data/cases/cases.json)保存原始 SLX 与 MATLAB 数据文件的 SHA-256。运行入口会核对两个原始文件。源文件发生变化时，运行入口会因来源不匹配而退出。

## 单案例运行

　　`run_case.py` 支持 `B0`、`F0`、`L5`、`L10` 和 `L20`。`B0` 为无故障基线。`F0` 为故障案例。三个 `L` 案例是原有单案例配置中的负荷阶跃，具体比例和时刻见 [`cases.json`](../openmodelica_vsg/data/cases/cases.json)。

```bash
.venv/bin/python openmodelica_vsg/scripts/run_case.py --case B0 --stop 2 --tag example
```

　　`--stop` 单位为秒。`--tag` 给产物目录增加后缀，便于区分运行。`--interval` 控制结果输出间隔。`--max-step` 控制积分最大步长。`--tolerance` 控制相对容差。`--check-only` 只执行 Modelica 模型检查。`--full-output` 保存内部变量，适合短时诊断。`--timeout` 单位为秒。

　　默认相对容差为 `1e-2`，默认积分最大步长为 `0.0001 s`。这两个默认值取自[原模型设置记录](../openmodelica_vsg/environment/source_solver_settings.json)。默认输出间隔为 `0.0001 s`。输出间隔与积分最大步长是两个参数。原 Simulink 的混合求解设置与 DASSL 参数没有逐项等价关系。

　　上述示例的编译目录为 `openmodelica_vsg/build/network_B0_2_example/`。标准化结果目录为 `openmodelica_vsg/results/B0_2s_example/`。结果目录保存 `signals.csv` 和 `metadata.json`。编译目录保存 `run.mos`、`omc.log`、`run.json`、原始 CSV 和 `source_snapshot/`。

　　分析已经存在的标准化结果时，使用以下命令。图和指标写入所指定目录。

```bash
.venv/bin/python openmodelica_vsg/scripts/analyze_runs.py \
  openmodelica_vsg/results/B0_20s_final_v2 \
  --output-dir openmodelica_vsg/results/B0_20s_final_v2/analysis
```

## 母线 8 负荷扫描

　　[扫描配置](../openmodelica_vsg/data/cases/load_sweep.json)指定母线 8 的新增恒阻抗支路。额定基准负荷为 522 MW。阶跃时刻为 20 s，终止时刻为 40 s。配置中的 `fractions` 表示新增电导相对原负荷额定电导的比例。功率实际值由运行信号测量，随电压变化。

　　完整扫描会编译一个参数化模型。脚本先运行三个短时检查，再运行配置中的七组负荷。`--jobs` 控制并行运行数。以下两条命令将短时检查与完整扫描分开执行。

```bash
.venv/bin/python openmodelica_vsg/scripts/run_load_sweep.py --smoke-only
.venv/bin/python openmodelica_vsg/scripts/run_load_sweep.py --run-only --jobs 2
```

　　`--run-only` 跳过短时检查。单独执行该参数前，必须核对已有短时检查的状态。新扫描的编译产物写入 `openmodelica_vsg/build/load_sweep_source_precision/`。结果写入 `openmodelica_vsg/results/load_sweep_source_precision/`。完整组逐案例保存 `signals.csv`、`metadata.json` 和 `simulator.log`，汇总文件为 `runs.json`。

　　当前扫描配置使用 DASSL，相对容差为 `1e-2`，积分最大步长为 `0.0001 s`，输出间隔为 `0.001 s`。脚本在运行命令中显式传入 `-stepSize=0.001`。输出间隔不等于积分最大步长。

　　以下命令分析**新扫描**。`--no-report` 使分析器保留历史报告。[分析器源码](../openmodelica_vsg/scripts/analyze_load_sweep.py)定义了 `--root`、`--output` 和 `--no-report` 参数。

```bash
.venv/bin/python openmodelica_vsg/scripts/analyze_load_sweep.py \
  --root openmodelica_vsg/results/load_sweep_source_precision/full \
  --output openmodelica_vsg/results/load_sweep_source_precision/analysis \
  --no-report
```

　　分析器输出每组 JSON、`summary.json`、`comparison.png` 和 `trajectories.png`。分析器的默认输入仍为历史目录 `results/load_sweep_v1/full/`。历史目录保存了先前较严数值设置的结果。它们不能写成新默认设置的运行结果。

## 已有证据与限制

　　已完成的五个主要单案例位于 `results/*_final_v2/`。其中，`B0` 与 `F0` 运行至 20 s；`L5`、`L10` 和 `L20` 运行至 11 s。[产物检查脚本](../openmodelica_vsg/scripts/verify_artifacts.py)核对完成状态、源码快照和 CSV 哈希。

```bash
.venv/bin/python openmodelica_vsg/scripts/verify_artifacts.py --tag final_v2
.venv/bin/python -m pytest -q openmodelica_vsg/tests
```

　　这些检查不提供 Simulink 与 OpenModelica 的波形等价证明。当前初始化方式标记为 `source_startup_candidate`。[MATLAB 导出脚本](../openmodelica_vsg/matlab/)尚未在 MATLAB 中执行。源模型对照状态见[参考协议](../openmodelica_vsg/reports/reference_protocol.md)。本说明列出的新默认精度命令只核对了脚本参数，尚未用该默认精度重新运行全网实验。

　　已验证：本次材料整理核对了脚本参数和本地链接。分析器帮助文本中的百分号转义已修复，`analyze_load_sweep.py --help` 正常退出。本次没有重新运行全网仿真。
