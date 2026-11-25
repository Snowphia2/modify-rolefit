# 环境、运行与核验

　　下列命令以仓库根目录为当前目录。环境记录见[`environment/environment.json`](../openmodelica_vsg/environment/environment.json)，已验证组合为 Ubuntu 22.04 amd64、OpenModelica 1.27.1、Modelica Standard Library 4.1.0 和 Python 3.12。安装脚本要求 `uv` 和 apt 权限，会配置 OpenModelica 软件源并安装固定版本；执行前宜核对[`install_ubuntu.sh`](../openmodelica_vsg/environment/install_ubuntu.sh)及[`requirements.lock`](../openmodelica_vsg/environment/requirements.lock)。

```bash
bash openmodelica_vsg/environment/install_ubuntu.sh
.venv/bin/python openmodelica_vsg/scripts/check_environment.py
```

　　安装脚本已经运行环境检查，第二条命令用于重新核验。当前 Python 入口通过 `subprocess` 调用 `omc` 命令行。`check_environment.py` 编译 RL 解析解探针，并把本机版本和测试结果写入 `environment/environment.json`。

## 提取与生成

```bash
.venv/bin/python openmodelica_vsg/scripts/extract_topology.py
.venv/bin/python openmodelica_vsg/scripts/extract_components.py
.venv/bin/python openmodelica_vsg/scripts/extract_controls.py
.venv/bin/python openmodelica_vsg/scripts/generate_network.py
.venv/bin/python openmodelica_vsg/scripts/test_controls.py --require-omc
```

　　源文件路径由脚本定位至 [`IEEEcase39_全VSG/`](../IEEEcase39_全VSG/)。提取结果写入 [`data/extracted/`](../openmodelica_vsg/data/extracted/)，生成器改写 [`Network.mo`](../openmodelica_vsg/modelica/VSG39/Network.mo)。控制器检查覆盖 VSG1、VSG3 的 $M=0.2$ 和 VSG2 的 $D=0.02$。源 SLX 或参数脚本变更后，应重新提取、生成和检查；[`cases.json`](../openmodelica_vsg/data/cases/cases.json)中的来源哈希也须与所用源文件对应。

## 原生仿真

```bash
.venv/bin/python openmodelica_vsg/scripts/run_case.py --case B0 --stop 2 --tag local_probe
.venv/bin/python openmodelica_vsg/scripts/run_case.py --case F0 --stop 20 --interval 0.001 --max-step 0.0001 --tolerance 1e-6 --tag local_fault --timeout 2400
```

　　B0 是无扰动启动案例；F0 默认在 10 秒投入故障、10.7 秒发出切除命令。L5、L10、L20 在 1 秒增加 Bus 8 原负荷额定功率的 5%、10%、20%；`--case` 支持 `B0/F0/L5/L10/L20`，不支持 `cases.json` 中尚待工作点的 B1。F0 命令中的精度值用于复核修正后故障示例；默认容差和最大步长取自[`source_solver_settings.json`](../openmodelica_vsg/environment/source_solver_settings.json)，输出间隔由 `--interval` 单独控制。全部参数见 `run_case.py --help`。

　　每次运行在 [`build/`](../openmodelica_vsg/build/) 创建编译目录，在 [`results/`](../openmodelica_vsg/results/) 创建标准化结果目录。`--tag` 可区分修订版本；脚本按目录名存放产物，同名运行可能改写该目录内容。正式记录应使用新 tag，保存 `run.json`、`metadata.json`、源码快照和日志。`--check-only` 仅调用结构检查；`--full-output` 保留更多内部变量，适于短时诊断。

## 测试和结果读取

```bash
.venv/bin/python openmodelica_vsg/scripts/test_components.py
.venv/bin/python openmodelica_vsg/scripts/test_transformers.py
.venv/bin/python openmodelica_vsg/scripts/test_single_machine.py
.venv/bin/python -m pytest -q openmodelica_vsg/tests
.venv/bin/python openmodelica_vsg/scripts/analyze_runs.py openmodelica_vsg/results/B0_2s_local_probe
```

　　前几项包含 OpenModelica 编译或仿真，运行时间高于纯 Python 检查。`pytest` 中的 MARL 测试可能要求独立依赖和已生成矩阵；其环境步骤见[`marl/README.md`](../openmodelica_vsg/marl/README.md)。分析器读取指定运行目录的 `signals.csv` 和元数据，输出分析指标与图。旧 `final_v2` 产物可用[`verify_artifacts.py`](../openmodelica_vsg/scripts/verify_artifacts.py)按其原 tag 核查完整性；通过哈希核对不表示通过 MATLAB/SPS 等价验收。

## MATLAB 参考与调试

　　[`matlab/export_effective_parameters.m`](../openmodelica_vsg/matlab/export_effective_parameters.m)用于在兼容 MATLAB、Simulink 和 SPS 的环境读取有效参数；[`matlab/export_reference.m`](../openmodelica_vsg/matlab/export_reference.m)用于导出参考轨迹。两者的执行状态和输入约束见[参考协议](../openmodelica_vsg/reports/reference_protocol.md)。取得参考与候选结果后，可用下列入口比较；候选阈值尚未冻结，因此输出不等同验收结论。

```bash
.venv/bin/python openmodelica_vsg/scripts/compare_reference.py --reference 参考运行目录 --candidate 候选运行目录 --output 比较结果目录
```

　　遇到曲线差异时，先核对 Scope 信号单位、故障触点实际开断时刻、逐机 Mask 有效值和编译后 `*_init.xml`。`get_param` 读取表达式，MATLAB `slResolve` 在对应模块作用域求值。随后核对源码快照、CSV 哈希、输出间隔、最大积分步长与容差。[调试复盘](../openmodelica_vsg/reports/2026-10-09_15-39_simulink_mask_debug_review.md)提供了逐机查询代码及修复后的 F0 观察。

## 目录与结果边界

| 路径 | 内容 |
|---|---|
| [`IEEEcase39_全VSG/`](../IEEEcase39_全VSG/) | 十 VSG 原始 SLX 与参数脚本 |
| [`openmodelica_vsg/scripts/`](../openmodelica_vsg/scripts/) | 提取、生成、仿真、检查、分析和绘图入口 |
| [`openmodelica_vsg/modelica/VSG39/`](../openmodelica_vsg/modelica/VSG39/) | 三相元件、控制器和生成网络 |
| [`openmodelica_vsg/data/`](../openmodelica_vsg/data/) | 提取数据、案例定义及参考数据位置 |
| [`openmodelica_vsg/marl/`](../openmodelica_vsg/marl/) | 矩阵导出和多智能体实验代码 |
| [`openmodelica_vsg/reports/`](../openmodelica_vsg/reports/) | 追溯报告、测试记录和参数修复说明 |
| [`openmodelica_vsg/build/`](../openmodelica_vsg/build/) | 本地编译、原始 CSV、日志和源码快照 |
| [`openmodelica_vsg/results/`](../openmodelica_vsg/results/) | 本地标准化轨迹、图和实验输出 |

　　`build/` 与 `results/` 含大量可再生产物，不纳入 Git。修复前的负荷扫描、故障扫描和 MARL 结果仍保存在这些目录，但使用错误的统一控制参数。其历史运行完成状态不构成源模型动态结论；修复后的 F0 仍缺少 MATLAB 原始数值轨迹的逐点对照。
