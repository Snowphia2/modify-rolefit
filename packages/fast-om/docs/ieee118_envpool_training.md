# IEEE118 EnvPool端到端与课程训练对照

　　记录时间：2026-10-10 13:40，Asia/Shanghai。两条独立实验使用已迁移的EnvPool C++ IEEE118单短路后端，从新策略与新Adam状态开始训练，用于比较宽范围端到端训练与逐区间课程。已有Python训练、39节点训练和EnvPool迁移产物继续保留。

## 任务与参数

　　本轮沿用IEEE118主线参数。gamma=0.9995，GAE lambda=0.995，初始探索log_std=-2，对应标准差约0.135。此前“sigma=0.995”的参数澄清后，用户选择沿用原参数，因此本轮未将gamma改为0.995。

　　环境为 `VSG118Fault-v0`，54台VSG分别作为54个Agent，共享actor并使用集中critic。故障位于69号母线，10秒投入，三相电流过零分别开断。每回合采用完整潮流初态，最长30秒，要求全过程无整周滑移并通过末两秒回稳条件。奖励、动作范围、观测、物理模型和判据与[IEEE118训练说明](ieee118_training.md)一致。新实验没有使用39节点的纯生存目标。

| 配置 | 两条实验共同设置 |
|---|---|
| seed | 7 |
| 策略初始化 | 新网络，actor最终层均值为零，log_std=-2 |
| 优化器 | 新Adam，学习率0.0003，eps=1e-5 |
| 环境数量 | 64 |
| 每进程EnvPool工作线程 | 24 |
| PyTorch线程 | 4 |
| rollout长度 | 192帧 |
| 完整rollout | 12,288个联合转移，663,552个Agent动作样本 |
| minibatch数量 | 每epoch一个完整batch |
| PPO epoch | 4，target KL=0.03，支持提前结束更新 |
| gamma / GAE lambda | 0.9995 / 0.995 |
| entropy / clip / value系数 | 0.001 / 0.2 / 0.5 |
| 控制周期 | 10 ms |
| 训练积分 | 1 ms，切换附近100 μs |
| 精细评估积分 | 全过程100 μs |
| 训练精度评估间隔 | 每80次PPO更新，另有结束评估 |

　　环境数量和rollout长度由原24×512调整为64×192，以使用EnvPool并行能力，同时保留相同的12,288联合转移batch大小。两条对照使用相同新设置；与旧Python训练相比，采样并行数量及单环境rollout长度也改变，因此结果不属于单一后端变量的消融。

## 两条实验

| 实验 | reset时长范围秒 | 预算 | 推进或结束规则 |
|---|---|---|---|
| 端到端 | 0–1.5均匀采样 | 完整5,000,000联合步 | 完成预算后进行精细评估并结束 |
| 课程首阶段 | 0–0.8均匀采样 | 完整1,000,000联合步 | 当前及历史0.01秒网格精细全部通过后推进 |
| 课程后续阶段 | 0.8–0.9、0.9–1.0等 | 每轮1,000,000联合步 | 每次增加0.1秒，同一区间连续三轮失败则结束 |

　　采样按100 μs命令时钟均匀取值，包含区间端点。课程后续reset仅在当前0.1秒区间内采样，历史时长用于独立评估。每阶段按0到当前上端的0.01秒网格评估；通过一个网格不证明连续范围全部通过。

　　课程不设置故障时长上限。1.5秒及历史网格通过精细复测后继续1.5–1.6、1.6–1.7秒等区间，每轮100万联合步，后续按同一规则推进。端到端实验仍以原定500万步结束。

　　两条实验完成指定步数后才结束采样，不使用旧课程连续两次通过后的提前结束规则。预算末尾较短rollout仍使用一个完整minibatch。课程不通过时在同一区间再训练100万步，继承该轮最终策略和Adam状态；连续三轮100万步仍失败则结束，此规则区别于旧课程60万、60万、120万、240万步预算。

　　课程每阶段结束后用同一最终冻结checkpoint执行全过程100 μs网格复测。晋级要求当前和所有历史点全部通过。`grid_frontier_s`记录从0开始网格首次失败之前的最大通过时长；独立较长通过点仍保留在scenarios中。当前实现按每轮最终checkpoint评估，不把不同检查点的逐点结果拼接成一个策略结果。

## EnvPool适配与验证

　　C++负责全部电气子步、控制器、开断事件、M/D映射、观测、奖励和任务终止。Python适配层提交动作、读取环境结果，并在真实终止后完成局部reset。PPO的next value取自reset前后继观测，终止后才采样新回合；数值失败和求解器失败结束运行，不进入训练样本。

　　使用已有[迁移吞吐与对拍记录](envpool_migration_performance.md)。长轨迹对拍覆盖IEEE118的1 ms及全过程100 μs，启动代码核对相应完成记录。本轮重新运行26项行为对拍测试，全部通过。短训练smoke已完成一次PPO更新，4个epoch对应4次优化器更新，保存checkpoint并完成30秒评估。正式运行还保存C++源码、扩展库、离线模型、Python适配和训练代码的SHA-256，checkpoints继承时核对来源指纹。

　　独立训练入口位于 `envpool_openmodelica_lab/training118/`，复制MAPPO实现而未修改旧IEEE118训练源码。新结果位于 `envpool_openmodelica_lab/results/training118/`。该实验复用迁移副本的EnvPool扩展和模型文件，不使用39节点故障环境，也没有修改模型或保护参数。

## 运行与结果入口

　　以下命令从仓库根目录执行，输出名称用于新运行。已有experiment.json的目录受覆盖保护，现有运行无需再次启动。

```bash
.venv-marl/bin/python -m envpool_openmodelica_lab.training118.experiment \
  --mode wide \
  --output envpool_openmodelica_lab/results/training118/wide_new

.venv-marl/bin/python -m envpool_openmodelica_lab.training118.experiment \
  --mode curriculum \
  --output envpool_openmodelica_lab/results/training118/curriculum_new
```

| 当前实验目录，相对 `envpool_openmodelica_lab/results/training118/` | 初始reset | 预算 |
|---|---|---:|
| `wide_reset_0p0_1p5_5M_seed7` | 0–1.5秒 | 5,000,000 |
| `curriculum_reset_0p0_0p8_1M_seed7` | 0–0.8秒 | 每轮1,000,000 |

　　各目录experiment.json记录当前stage、采样范围、预算、精细结果、继承权重和错误；launcher.json记录真实PID与命令。各stage保存manifest.json、progress.json、training.jsonl、episodes.jsonl、checkpoint.pt、训练精度evaluation及精细fine结果。source_snapshot保存本轮驱动和训练源码。训练新增预算和累计预算分别记录，一个联合步包含54机同时动作，不乘环境数或Agent数后重复计数。

　　基准文档的环境吞吐没有包含策略推理、PPO更新、reset和全阶段评估，不能代替本轮完整训练速度。运行速度以progress.json为准。阶段和checkpoint持续产生，在完整预算及精细复测结束前不能把训练日志中的回合比例写成冻结策略成功率。

## 结论范围

　　本轮启动时没有5M端到端完成结果，也没有新EnvPool课程边界结论。两种方案均为单种子、固定初态和固定故障位置比较。若结果改善，结论限于当前IEEE118全VSG扩展、任务判据与动作范围；原生OpenModelica验证目前支持默认基线，尚未替新训练策略完成原生回放。设备过流和热保护未建模。
