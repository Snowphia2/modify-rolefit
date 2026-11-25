# Ingolstadt7 独立 PPO（DTDE）

在仓库根目录手动启动；本次开发只执行环境、推理与隔离检查，没有启动 DTDE 训练。

```bash
uv run python script-2609/ingolstadt7_ippo_dtde/config.py \
  train_algo_cfg.train.num_env_steps=100800 \
  train_algo_cfg.device.cuda=false \
  'hydra.run.dir=outputs-2609/${now:%y%m%d}/ingolstadt7_ippo_dtde/hydra/${now:%H%M%S}'
```

与正在运行的 CTDE 使用相同的地图、路线、种子 11、4 个并行环境、10 秒控制间隔、360 步回合和 PPO 超参数。
100800 步对应 70 轮更新、累计 280 个仿真回合。运行中的 CTDE 不会被重启或修改。
如需下一轮扩大预算，可改为 `train_algo_cfg.train.num_env_steps=1008000`（700 轮）。
同时运行两套训练会竞争 CPU 资源，运行速度可能下降。

| 项目 | 已有 CTDE | 本次 DTDE |
| --- | --- | --- |
| actor 输入 | 本地 47 维 | 本地 47 维 |
| critic 输入 | 全网拼接 329 维 | 各自本地 47 维 |
| actor 参数 | 7 路口共享，含路口 ID | 7 个独立网络与优化器 |
| critic 参数 | 一个全局 critic | 7 个独立网络与优化器 |
| 训练奖励 | 全网平均排队数的负值，所有 agent 相同 | 各自入口排队数的负值 |
| 价值归一化 | 全局统计 | 每个路口独立统计 |
| 优势归一化 | 共享训练批次 | 每个路口独立计算 |
| 输出目录 | `outputs-2609/日期/ingolstadt7_mappo/` | `outputs-2609/日期/ingolstadt7_ippo_dtde/` |

这是在同一个进程中调度的独立学习，学习器不交换观测、奖励或梯度；未实现分布式机器部署。
各路口仍通过交通环境相互影响，路口 ID、地图规格等静态信息保留。
日志中的全网统计仅用于评估，不输入 actor/critic，不参与损失。
当前不包含扰动训练、通信延迟或世界模型。

算法复用 HARL 的 PPO actor/critic 实现，底层注册标识仍为 `mappo`；实际运行类为
`OnPolicyIndependentRunner`，应在实验报告中记为 IPPO / DTDE，不能仅根据注册标识判断架构。
每次评估改善时保存最佳权重，正常结束时另存 `models/latest/`。
critic 权重文件包含各路口网络及各自 ValueNorm 状态；现有保存流程不保存 Adam 状态，
加载权重后不能视为优化器状态完全连续的断点续训。不能混用 CTDE 的 critic checkpoint。

科研比较应使用同一批评估种子下的全网平均排队、等待时间、完成车辆数与吞吐量。
两套训练的个体奖励定义、参数共享和 critic 架构均不同，不能将性能差异直接解释为
去中心化架构本身的收益；如需隔离 critic 的作用，后续补充奖励和参数共享一致的消融。
当前评估 logger 对全部 agent 和时间求和，因此 CTDE 的 7 份全网平均负奖励与
DTDE 的各路口负奖励均聚合为 `-sum_t sum_i queue_i(t)`，这一评估回报可以统一换算为
排队指标；训练中的个体学习信号仍不同。轨迹核对结果见
`notes-2609/261023-ingolstadt7-baseline-results.md`。

检查命令（不执行梯度更新）：

```bash
uv run ruff check --fix packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt script-2609/ingolstadt7_ippo_dtde
uv run ty check packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt script-2609/ingolstadt7_ippo_dtde
uv run --with pytest python -m pytest -q script-2609/ingolstadt7_ippo_dtde/test_dtde.py script-2609/ingolstadt7_mappo/test_environment.py
```

检查覆盖本地观测/奖励、独立参数与优化器、远端输入/奖励变化不影响其他路口的价值与回报、
本地更新调度（用替身代替真实优化）、critic 权重和归一化状态保存加载、完整入口 bootstrap
与前向采样，以及原 CTDE 环境回归。未运行真实 DTDE 梯度更新或完整学习曲线。
