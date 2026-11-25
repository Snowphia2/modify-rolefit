# OpenModelica 的 C++ EnvPool 迁移工作区

　　迁移结果与性能结论见 [专门记录](../docs/envpool_migration_performance.md)，其中汇总原 Python 吞吐、EnvPool 并行峰值、512～2048 环境与高线程扫描、CPU 占用和验证边界。各配置的完整结果见 [完整吞吐报告](reports/complete_throughput.md)。

　　该目录保存 EnvPool 副本、冻结的 Python 参照、C++ 后端、模型数组、编译产物和验证记录。现有 `openmodelica_vsg` 与 LLMT EnvPool 原目录保持原有文件内容，迁移工作未启动训练。冻结文件的 SHA-256 记录在 `oracle_manifest.json`，隔离核对结果保存在 `reports/isolation.json`。

## 实现范围

| 环境 ID | C++ 后端 | 行为参照 |
| --- | --- | --- |
| VSG39Load-v0 | 稠密电气状态推进、VSG 控制器、GD 奖励、C++ 预热 | marl/plant.py、env.py、reward.py |
| VSG39Fault-v0 | 三相故障接点、混合步长积分、相角滑移、生存或回稳任务 | marl/fault_plant.py、fault_env.py |
| VSG118Fault-v0 | 1350 个电气坐标、旋转坐标 SDIRK、SuperLU、单母线故障 | ieee118/plant.py、env.py |
| VSG118TwoFault-v0 | 同一电网中的两处独立三相故障 | ieee118/plant.py、env.py |
| VSG39FMU-v0 | OpenModelica 1.27.1 导出的 FMI 2.0 Co-Simulation、CVODE | 冻结 MARLEnv.fmu 与 FMPy |

　　电气积分、控制器积分、故障事件、动作平滑与 M/D 映射、观测与集中式 critic 状态、奖励、终止和截断判定均由 C++ 执行。每个环境对应一份电网，联合动作包括该电网中的全部 VSG。Python 负责批量动作提交、结果读取与训练接口的数组适配。`tests/test_runtime_boundary.py` 在禁用 Python 仿真模块导入的进程中检查各后端。

　　运行期使用复制的真实 `AsyncEnvPool`、动作队列与状态缓冲。一次策略交互仍需跨越 Python/C++ 接口，状态缓冲通过 NumPy 数组接口返回；迁移减少环境子步内的语言边界调用，不承诺策略推理与环境之间完全没有数据传递。

## 目录职责

| 路径 | 内容 |
| --- | --- |
| native/envpool/openmodelica | 本次迁移的 C++ 环境、积分器、任务与注册定义 |
| native/adapter.py | 训练所需的联合环境接口适配，支持课程参数更新与局部重置 |
| vendor/envpool | 从 LLMT 复制的 EnvPool，修改限定在该副本 |
| oracle/openmodelica_vsg | 冻结的 Python 参照与原始模型产物 |
| tools | 离线模型导出、构建、对拍、基准、打包与隔离核对入口 |
| artifacts | 模型数组、独立 FMU 与本机 wheel |
| build | CMake 编译目录与独立 C++ 可执行程序 |
| reports | 测试、误差、版本、吞吐和安装记录 |

　　稠密状态转移矩阵及 IEEE118 潮流初态由离线工具生成。这个准备阶段允许使用 Python/SciPy。运行期的矩阵求解和子步循环使用 C++ 与原生数值库。39 节点负荷任务的 20 秒预热由 C++ 从原始初态计算，并缓存各负荷场景的结果；运行期不读取 Python 生成的预热快照。

## 构建与使用

　　本机使用独立 `.venv`，没有修改原项目的 Python 环境。依赖与源码摘要见 `reports/versions.json`。编译限制为 3 个任务，验证程序将数值库线程数限制为 1。

```bash
cd /root/autodl-tmp/proj_elc/261008-100-vsg/envpool_openmodelica_lab
./tools/build.sh
./tools/test.sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python tools/demo.py --task VSG118Fault-v0
OPENBLAS_NUM_THREADS=1 build/vsg_native_probe artifacts/fault118_69.bin .001 30 artifacts/fmu39
```

　　C++ 可执行程序 `build/vsg_native_probe` 不依赖 Python。EnvPool 扩展位于 `vendor/envpool/envpool/openmodelica/openmodelica_envpool.cpython-312-x86_64-linux-gnu.so`。本机 wheel 位于 `artifacts/wheels`；其模型与数值库存放在包内，已使用另一个独立虚拟环境验证安装与运行。wheel 当前面向 Linux x86_64、CPython 3.12，跨平台 CI、manylinux 合规和上游 Bazel 构建尚未验收。

```python
import sys
sys.path[:0] = ["/root/autodl-tmp/proj_elc/261008-100-vsg/envpool_openmodelica_lab/vendor/envpool",
               "/root/autodl-tmp/proj_elc/261008-100-vsg/envpool_openmodelica_lab/native"]
from adapter import NativeVectorEnv
import numpy as np

env = NativeVectorEnv("VSG118TwoFault-v0", 8, num_threads=3,
                      horizon_s=30, survival_only=True)
obs, critic = env.reset(durations=np.linspace(.3, .7, 8))
obs, critic, reward, terminated, truncated, info = env.step(np.zeros((8, 54, 2)))
finished = np.flatnonzero(terminated | truncated)
if len(finished):
    obs, critic = env.reset(finished, durations=np.full(len(finished), .5))
env.close()
```

　　Gymnasium 接口保留 EnvPool 的下一步自动重置行为；手动局部重置也可使用。场景参数修改要求同步模式且已接收全部结果。适配层更新故障时长后调用 C++ 重置，未重置环境保留原有状态。原生结果中的 `solver_error` 与 `invalid_transition` 是不同标记，求解接口异常不会作为普通物理失稳通过。

## 验证边界

　　矩阵后端对拍使用固定随机动作与饱和动作，回合内没有状态注入。检查覆盖电气状态、频率、相角、功率、电压、开断时间、相角滑移、动作命令、观测、critic、奖励、结束标记、回合原因、并行确定性和独立重置。短回合同时覆盖生存与回稳目标，并检查非整采样网格的故障时长。六组长轨迹已完成，共 54000 个联合电网决策步，汇总记录在 `reports/long_alignment_all.json`。

　　矩阵点积累加顺序、数学库和 SuperLU 版本不同，因此连续数值使用预先规定的物理量误差阈值。频率阈值为 $10^{-8}$ Hz，相角为 $2\times10^{-7}$ rad，功率为 0.5 W，电压为 0.002 V。离散事件和终止标记逐步比较，开断时间允许的浮点误差为 $10^{-10}$ 秒。测试没有根据结果扩大这些阈值。

　　原生 FMU 使用相同 C 标准数学库的标量 `pow` 规则生成参照控制量，随后与 FMPy 对拍。2 个并行实例共 12 个决策步的频率、相角、功率和电压一致。该结果支持本机 FMU 调用与短轨迹并行隔离，不构成长期故障模型或完整训练验收。该 FMU 是负荷扰动模型，39/118 节点故障训练对应前述矩阵积分后端。

　　NumPy 向量 `power` 与 C++ 标量 `pow` 的末位舍入不同。约 $10^{-17}$ 的 M/D 差异在现有 FMU 的 CVODE 容差 $10^{-2}$ 下曾引起后续频率轨迹差异。诊断记录保存在 `reports/fmu_pool_getter_diagnostic.log`。参照测试要求相同控制输入，未通过放宽输出误差隐藏该现象。FMU 不支持 FMI 状态快照，重置采用重新实例化；实例生命周期操作串行保护，步进由各 EnvPool 工作线程执行。

　　吞吐按联合电网决策步统计，一个决策步推进 0.01 秒仿真时间。计数不乘 VSG 数量。基准包含 C++ 观测与奖励计算、接口返回和诊断状态输出。稳定段基准见 `reports/benchmark.json`，故障施加与三相开断基准见 `reports/benchmark_events.json`。单线程 C++ 的速度不保证超过原有批量 SciPy 后端，线程数增加后的收益以本机测量为依据。

## 并行数量基准

　　环境数量 1、4、16、64、128、256，工作线程 1、2、4、8、16，进程数 1、2、4 的测试结果保存在 `reports/parallel_sweep.md`。原始扫描记录为 `parallel_sweep.json`，大批次补测为 `parallel_large.json`，九次重复复测为 `parallel_confirm.json`。曲线保存在 `parallel_sweep.png`。本轮使用 1 ms 积分、10 ms 决策间隔，进程通信返回完整观测及诊断结果。
