# 39 与 118 节点冻结策略的单次决策耗时

　　两份 checkpoint 分别对应既有全过程 100 μs 网格评估通过至 0.94 秒和 2.78 秒的策略。39 节点采用 stage8 的 best.pt，118 节点采用 stage20 的 checkpoint.pt。后续训练存在退化，末次权重不能替代这两份权重。

　　一次决策定义为一套电网的全部智能体共同输出一次动作。39 节点包括 10 台 VSG，输出形状为 [1, 10, 2]；118 节点包括 54 台 VSG，输出形状为 [1, 54, 2]。控制周期为 10 ms。

　　测量使用 Intel Xeon Platinum 8280 CPU @ 2.70 GHz、现有 .venv-marl 环境、PyTorch 2.14.1+cpu、float32。每份权重先在对应故障时长运行一条 30 秒轨迹，从故障前、故障中和恢复阶段取得 75 组真实输入。输入采集采用常规 1 ms、事件附近 100 μs 积分，该采集用于准备计时输入；边界依据仍来自既有全过程 100 μs 精细评估。两条采集轨迹均到达 30 秒并满足各自成功判据。

　　每项测量预热 300 次，随后执行三轮、每轮 2000 次，共 6000 次独立调用。计时包括 NumPy 输入转为 Tensor 视图、确定性策略计算及 NumPy 动作输出；模型加载、观测构建、M/D 映射和物理积分均未计入。未进行 GPU 推理或编译优化。

| 系统 | CPU 线程 | 路径 | 平均 ms | 中位 ms | P95 ms | P99 ms |
|---|---:|---|---:|---:|---:|---:|
| ieee39 | 1 | 现有 act 接口 | 0.267909 | 0.255366 | 0.389383 | 0.425814 |
| ieee39 | 1 | actor 与 tanh | 0.052271 | 0.051417 | 0.062327 | 0.075935 |
| ieee39 | 4 | 现有 act 接口 | 0.290209 | 0.275884 | 0.347035 | 0.381942 |
| ieee39 | 4 | actor 与 tanh | 0.062288 | 0.061137 | 0.070113 | 0.079007 |
| ieee118 | 1 | 现有 act 接口 | 0.332871 | 0.319267 | 0.404062 | 0.435185 |
| ieee118 | 1 | actor 与 tanh | 0.088148 | 0.084668 | 0.112626 | 0.135828 |
| ieee118 | 4 | 现有 act 接口 | 0.319358 | 0.307202 | 0.374331 | 0.440340 |
| ieee118 | 4 | actor 与 tanh | 0.085226 | 0.083486 | 0.095633 | 0.111782 |

　　现有 act 接口还计算对数概率和集中 critic。仅生成控制动作时可计算 actor 输出并应用 tanh。75 组真实输入逐组核对后，两条路径的动作最大绝对差为零。39 节点既有评估使用 CPU 单线程，118 节点既有评估使用 CPU 四线程，对应现有接口的平均耗时分别为 0.268 ms 和 0.319 ms，占 10 ms 控制周期的 2.68% 和 3.19%。该比例仅说明本机策略调用耗时，不包含完整控制链路。

| 系统 | 权重路径 | SHA256 |
|---|---|---|
| ieee39 | `/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/results/marl_fault/envpool_curriculum_0p0_0p6_1M_seed7/stage8_0.90_1.00/best.pt` | `019425b39e9397d6741aabf6b58332a283fd8da72dcaafbe8eb3ca59493f2c05` |
| ieee118 | `/root/autodl-tmp/proj_elc/261008-100-vsg/envpool_openmodelica_lab/results/training118/curriculum_reset_0p0_0p8_1M_seed7/stage20_2.70_2.80/checkpoint.pt` | `5d354c8bb2c80b68b5a56e220f4ce323d49543b25a657e0ef73b24ebf79efc28` |

　　39 节点边界证据位于权重同目录 fine_best/fine_policy.json，0.94 秒通过，0.95 秒失步。118 节点边界证据位于权重同目录 fine/fine_policy.json，0.00–2.78 秒网格通过，2.79 和 2.80 秒失步。两项任务判据分别为 30 秒生存与 30 秒末段回稳，边界数值沿用各自任务定义。

　　benchmark.py 保存复现入口，results.json 保存完整计时样本、分轮均值、权重哈希和环境信息，ieee39_inputs.npz 与 ieee118_inputs.npz 保存计时输入，benchmark.log 保存运行输出。操作系统调度可影响尾部耗时，结果未构成硬实时上界。

```bash
.venv-marl/bin/python reports/experiments/2026-10-19_policy_decision_latency/benchmark.py
```
