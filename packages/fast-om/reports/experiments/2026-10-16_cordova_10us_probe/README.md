# Cordova 模型来源核查与 10 μs 运行探针

　　记录时间为 2026-10-16，Asia/Shanghai。本次查找 NAPS 2024 Cordova 七机微电网源模型，并在已有原始 39 节点 EnvPool 后端完成独立的 10 μs 单核试跑。尚未获得 Cordova 七机三相 EMT 源模型，因此本次没有复刻该模型，也没有测量它迁移至 EnvPool 后的加速比。

## 模型来源

　　论文承诺的地址为 https://github.com/PAslami/Co-simulation-framework-for-RL-accelerated-training 。本次网页读取返回 CRAWL_NOT_FOUND，随后 GitHub API 请求返回 403，不能据此断言该仓库不存在或从未发布。搜索返回的作者公开仓库列表包含 https://github.com/PAslami/SAC_RL-based_FFR_for_power_system ，已经下载，固定提交为 `40c33a687385843238f0ad8ad9a04ab43ad63929`。

　　可下载仓库 README 对应 NAPS 2023《A Soft Actor-Critic Approach for Power System Fast Frequency Response》，属于 NAPS 2024 引用的前期工作。它含 `Freq_model.slx`、`Final_model_RL.slx`、Simulink Coder 生成源码和 Python 接口。两个 SLX 的库引用和模块类型显示，它们采用状态空间、传递函数、Kalman 滤波和控制器结构；没有 powergui、同步机或三相逆变器电路。公开模型不能作为 NAPS 2024 图 3 七机微电网的 EMT 复刻。

　　复刻完整 EMT 模型仍缺少七台发电机的动态参数与励磁/调速器配置、支路阻抗、变压器参数、动态负荷、储能逆变器与控制器实现、PLL、初态以及有效求解器设置。论文图示容量和连接关系不足以确定这些参数。来源核查与 SLX 静态提取保存在 `source_audit.json`，上游文件保存在 `upstream/`。

## 原始 39 节点单核试跑

　　本次使用现有 C++ AsyncEnvPool 电气后端，电路与原始 `NE39bus.slx` 的已导出矩阵保持一致，采用 harmonic FOH 电气状态转移与 VSG 预测校正。Python 只在探针脚本中导出 10 μs 和 5 μs 转移矩阵，生产入口的步长白名单没有改变。该后端不包含显式 PWM 开关，本次结果不能推广到详细开关逆变器模型。

　　进程绑定逻辑 CPU 0，EnvPool 为一个环境、一个工作线程，数值库线程数设为 1；墙钟与 CPU 时间接近。每组独立预热一次，正式重复三次，取墙钟中位数。每次推进 0.2 秒物理时间，决策间隔 10 ms。计时包括 C++ 电气推进、Python 调用、完整状态返回、有限值与错误标记检查，不包括模型导出、初始化、重置或策略网络训练。

| 工况 | 内部步长 | 0.2 秒仿真耗时 | 每墙钟秒推进仿真时间 | 推进 10 ms 的平均耗时 |
|---|---:|---:|---:|---:|
| 周期稳态 | 10 μs | 1.1923 s | 167.74 ms | 59.62 ms |
| 三相故障投入与切除 | 10 μs | 1.1852 s | 168.74 ms | 59.26 ms |
| 周期稳态参照 | 5 μs | 2.3644 s | 84.59 ms | 118.22 ms |
| 三相故障参照 | 5 μs | 2.3830 s | 83.93 ms | 119.15 ms |

　　故障在 0.05 秒投入，0.10 秒发出切除命令，逐相电流过零检查时钟保留 100 μs。10 μs 与 5 μs 在每 10 ms 返回点的最大频率差为 0.000011762 Hz、最大相角差为 0.000006306 rad、最大功率差为 3896.04 W、最大母线电压差为 0.07975 V；实际开断时差约 4.86×10⁻¹⁴ 秒。未发生求解错误或非有限输出。

　　这项比较仅检查同一后端的步长细化行为，尚未对全部内部子步采样，也没有替代独立求解器验证。0.2 秒短窗口结果不构成 100 秒长回合性能或稳定性证明。

　　复现入口为 `benchmark_original39.py`，运行使用仓库 `.venv-marl/bin/python`。原始耗时、矩阵与扩展摘要保存在 `original39_10us_results.json`，终端日志为 `original39_probe.log`，步长对照轨迹为 `trace_*.npz`。本次尚未获得 Cordova EMT 模型，不能将这些结果标为 NAPS 同任务实测。
