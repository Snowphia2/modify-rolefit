# IEEE118 VSG MAPPO 训练说明

　　记录时间：2026-10-10 13:33，Asia/Shanghai。本文记录独立 IEEE118 系统的模型、任务、训练参数、课程演进、单 minibatch 续训和复现流程。当前采用中心前后各0.01秒的滑动窗口，中心每次增加0.01秒。训练与39节点分别保存模型、权重和日志。

## 模型与智能体

　　网络数据来自本地保存的[MATPOWER IEEE118原始数据](../openmodelica_vsg/ieee118/data/case118.m)，包含118个母线、186条支路和54条发电机记录。54对应原数据中的发电母线数量；将这些位置全部配置为VSG属于本次动态模型选择。原数据中19条记录具有正有功出力，35条有功出力为零，包含同步调相机。本次全部54个位置各配置一台VSG和一个Agent。

　　模型首先求解AC潮流，按潮流电压与出力建立完整电容电压、支路电流、机组相角和内部电压初态。源电压幅值固定。负荷采用在该初始运行点匹配P/Q的恒阻抗，保留线路标幺参数、变压器变比与并联补偿，网络折算至22 kV。三相扩展采用Z0=Z1假设，原数据没有给出此处使用的VSG动态参数或零序参数。

| 项目 | IEEE118配置 |
|---|---|
| 智能体 | 54个，分别控制本机M、D |
| 默认参数 | 各机M=0.02、D=0.2 |
| 控制器功率基准 | 1 GW |
| 网络功率基准 | 100 MVA |
| 源支路 | 22 kV折算侧R=0.01 Ω、L=0.001 H |
| 有功给定 | AC潮流解，平衡母线承担网损 |
| 初态 | 完整潮流稳态，回合从物理时间0开始 |
| 短路位置 | 69号母线，初始出力约513.86 MW |
| 故障投入 | 10秒 |
| 故障类型 | 三相接地，Rf=0.001 Ω、Rg=0.01 Ω，开路并联1 MΩ |
| 电气状态 | 1350个RLC动态状态 |
| 控制周期 | 10 ms |
| 训练积分 | 通常1 ms，切换附近100 μs |
| 晋级评估积分 | 全过程100 μs |

　　讨论中的“切机时间”在当前模型中表示故障持续时间：10秒投入，10秒加持续时间发出故障切除命令。故障器各相在命令后按100 μs检测时钟检查电流过零，分别开断。模型没有执行发电机脱网。命令时刻和实际开断时刻分别记录。

　　快速后端保留全部RLC状态，使用旋转复坐标表示三相瞬时量，通过二阶L稳定SDIRK及稀疏LU积分。独立原生Modelica包为VSG118，使用实数电路方程与IDA/KLU积分。实现与参数依据见[网络说明](../openmodelica_vsg/ieee118/README.md)。

## 回合目标、动作与观测

　　每个回合运行至30秒。全过程以回合起始相角为固定参考，任意机对相对位移达到一整周时判为失步。末两秒回稳要求机间最大频差小于0.01 Hz、单机频率峰峰值小于0.01 Hz、机对相角变化小于0.5°，并在故障全部实际开断后保留完整两秒窗口。到期未回稳也记为失败。数值异常保存状态并结束执行，不进入PPO样本。

$$d_{ij}(t)=\theta_i(t)-\theta_j(t)-[\theta_i(0)-\theta_j(0)]$$

$$\max_{i,j}|d_{ij}(t)|\geq 2\pi\quad\Rightarrow\quad\text{整周失步失败}$$

　　未失败步骤获得生存奖励，每步为决策时长除以30秒；发生失步或期限内未回稳时扣除一次1分惩罚。奖励未单独优化瞬态峰值或恢复速度。末段回稳和全过程无失步分别保存；失步后重新接近同步仍不能通过当前任务。

$$r_k=\frac{\Delta t}{30}-\mathbf{1}_{\{\mathrm{failure}\}}$$

　　actor输出经tanh约束后按0.2系数平滑为命令，M/D围绕逐机基线变化，范围为基线的0.25–4倍。策略从回合起点开始作用，包括故障投入前的正常运行。

$$M_i=M_{i,0}4^{u_{M,i}},\qquad D_i=D_{i,0}4^{u_{D,i}}$$

　　54个Agent共享actor，critic读取集中物理状态。每机观测65维，由11维物理与任务信息及54维身份组成。物理信息为本机频率、相对共同频率差、相对相角正余弦、本机功率、机组母线电压、已执行M/D命令、触点故障状态、剩余时间及已用时间。critic输入594维。未来切除命令时刻不进入actor观测。

## 当前PPO配置

| 配置 | 数值或行为 |
|---|---|
| 环境数 | 24 |
| rollout长度 | 512帧 |
| 完整rollout | 12,288个联合转移 |
| 每epoch minibatch数 | 1，CLI为 `--num-minibatches 1` |
| PPO epoch | 4 |
| 优化器 | Adam，学习率0.0003，eps=1e-5 |
| gamma / GAE lambda | 0.9995 / 0.995 |
| clip系数 | 0.2 |
| value系数 | 0.5 |
| entropy系数 | 0.001 |
| 梯度范数上限 | 0.5 |
| target KL | 0.03，可提前结束更新 |
| 初始策略 | 从零训练时actor均值为零、log_std=-2 |
| seed | 7 |
| 训练评估间隔 | 每4次PPO更新 |

　　N minibatch=1表示每个epoch使用整个rollout进行一次优化器更新。常规rollout包含24×512=12,288个联合转移，对应663,552个Agent动作样本。4个epoch最多执行4次优化器更新，KL提前停止可能减少次数。预算末尾的较短rollout也作为一个完整batch。

　　历史配置的minibatch size=512，每epoch通常24个minibatch、4个epoch最多96次优化器更新。minibatch数量改变不等于epoch数量改变。日志中的 `update` 表示第几次rollout更新，`updates` 表示该次实际优化器更新数量；`minibatches_per_epoch`、`minibatch_size` 和 `rollout_joint_steps` 可核查实际配置。

## 课程演进与现行规则

　　初始默认参数的全过程100 μs评估在0.86秒通过、0.87秒整周失步，单点短路已满足3秒内出现任务失败的要求，因此没有增加第二个故障点。此边界描述全过程无失步任务，不能解释为失步后永久无法恢复。

| 阶段 | 训练采样 | 评估及推进 |
|---|---|---|
| 最初短区间 | 0–0.1秒 | 0.01秒网格，完成后用户扩大范围 |
| 宽区间调整 | 0–0.5秒 | 仅0.4、0.5秒，通过后推进0.5–0.6秒 |
| 再次扩大 | 0–0.86秒 | 0.4、0.5、0.86秒，通过后推进0.86–0.96秒 |
| 宽区间爬坡 | 每次增加0.1秒 | 新增及历史网格按0.01秒评估 |
| 当前窄窗口 | 中心前后各0.01秒 | 中心每次增加0.01秒，N minibatch=1 |

　　当前中心从1.02秒开始。中心1.02秒对应reset范围1.01–1.03秒，中心1.03秒对应1.02–1.04秒。每回合在100 μs命令时钟上均匀采样，包含端点；0.02秒窗口共有201个可采样时长。训练分布仅覆盖当前窗口，历史场景用于独立评估，没有混入当前reset分布。

　　每个窗口首预算60万联合步。至少完成98,304步，且当前及历史评估点连续两次在训练精度下全部通过，可以提前结束预算。冻结策略再通过全过程100 μs全部评估点后，中心增加0.01秒。本118课程要求窗口下端、中心、上端和历史点全部通过；39节点现有滑动入口以目标及此前网格为推进条件，两者配置有差别。

　　历史保留集由交接精细评估的成功点初始化，包含0.4、0.5秒及0.86–1.06秒网格，随后并入每个通过窗口。一次通过某个上端不代表全部连续时长通过，也不代表所有初态或故障位置通过。

| 轮次 | 新增预算联合步 |
|---|---:|
| 初次训练，round0 | 600,000 |
| 第一次追加，round1 | 600,000 |
| 第二次追加，round2 | 1,200,000 |
| 第三次追加，round3 | 2,400,000 |

　　三轮追加后仍未全部通过，课程结束。每轮继承上一轮策略及Adam状态，当前实现也会继承未通过轮的最终权重；历史较好检查点继续保留。执行或数值异常记为error，不计入学习失败轮数。通过后下一中心重新从round0开始。

## 训练与验证入口

　　下列命令以仓库根目录为工作目录，使用现有 `.venv-marl`。输出目录使用新名称，已含manifest的训练目录受覆盖保护。命令是复现示例，不会修改正在运行的课程。

### 模型构建与数值验证

```bash
.venv-marl/bin/python -m openmodelica_vsg.ieee118.native --build --duration .5
.venv-marl/bin/python -m openmodelica_vsg.ieee118.validate
.venv-marl/bin/python -m pytest openmodelica_vsg/ieee118/tests -q
```

　　数值门禁检查无故障、0.5秒恢复和0.9秒失步场景，比较1 ms主积分、全过程100 μs和原生轨迹。当前精度阈值为失步前频率误差小于0.01 Hz、相对角误差小于1°、实际开断时差不超过0.3 ms，且分类一致。结果写入 `openmodelica_vsg/ieee118/results/validation/gate.json`。训练入口核对门禁、积分设置、故障位置和当前源码哈希；原生二进制也核对编译源码哈希。

### 单个窄窗口续训

　　下例从现有窄窗口源检查点训练中心1.02秒，保留交接时已通过的历史网格。`--total-steps` 表示本次新增预算，不包含来源检查点的累计步数。只运行训练命令不会自动完成晋级精细复测。

```bash
.venv-marl/bin/python -m openmodelica_vsg.ieee118.train \
  --resume openmodelica_vsg/ieee118/results/sliding_single_minibatch_seed7/inherited_checkpoint.pt \
  --validation openmodelica_vsg/ieee118/results/validation/gate.json \
  --duration-range 1.01 1.03 --num-minibatches 1 \
  --num-envs 24 --rollout-steps 512 --total-steps 600000 \
  --eval-durations .4 .5 .86 .87 .88 .89 .90 .91 .92 .93 .94 .95 \
    .96 .97 .98 .99 1.00 1.01 1.02 1.03 1.04 1.05 1.06 \
  --output openmodelica_vsg/ieee118/results/manual_center_1p02_new

.venv-marl/bin/python -m openmodelica_vsg.ieee118.evaluate \
  --checkpoint openmodelica_vsg/ieee118/results/manual_center_1p02_new/checkpoint.pt \
  --h .0001 --label fine_policy \
  --durations .4 .5 .86 .87 .88 .89 .90 .91 .92 .93 .94 .95 \
    .96 .97 .98 .99 1.00 1.01 1.02 1.03 1.04 1.05 1.06 \
  --output openmodelica_vsg/ieee118/results/manual_center_1p02_new/fine
```

　　`--eval-durations` 替换默认自动网格，评估列表需包含当前窗口及所需保留点。`--survival-only` 会取消末段回稳要求，改变本任务配置，因此当前118回稳主线没有使用该选项。`--resume` 核对环境、故障配置与源码指纹，继承策略和优化器；回合、探索随机数和环境重新初始化，不是进程状态的按位恢复。

### 自动课程入口及恢复限制

　　宽区间入口为 [frontier.py](../openmodelica_vsg/ieee118/frontier.py)。现行窄窗口入口为 [scripts/sliding_frontier.py](../openmodelica_vsg/ieee118/scripts/sliding_frontier.py)，它完成旧轮精细复测后交接，并逐窗口调用train与evaluate。训练循环为环境采样、PPO更新、冻结评估、精细复测和课程推进。

　　当前窄窗口脚本是一次性交接入口，依赖已知旧调度器及评估进程PID，并拒绝已有 `frontier.json` 的输出目录。它尚未提供任意检查点启动或中断后自动恢复接口。文档不使用过期PID作为通用启动示例。若运行中断，已有状态、日志和检查点需核查；单轮恢复可以按上方train命令续训到新目录，自动调度恢复需另行处理。

　　从旧版本检查点交接到N minibatch=1时，只允许train.py的预期调度变更，明确写入 `migration.json`。不能通过修改来源检查点哈希绕过其他未验证源码变更。课程源码快照与现有门禁支持核对来源；本说明不改变任何训练代码或运行参数。

## 产物与进度核查

| 路径，相对仓库根目录 | 用途 |
|---|---|
| `openmodelica_vsg/ieee118/results/sliding_single_minibatch_seed7/frontier.json` | 当前中心、轮次、历史推进及error状态 |
| `openmodelica_vsg/ieee118/results/sliding_single_minibatch_seed7/report.md` | 自动生成的逐窗口记录 |
| `openmodelica_vsg/ieee118/results/sliding_single_minibatch_seed7/launcher.log` | 调度事件与异常 |
| `center_时长_round轮次/manifest.json` | 配置、完成状态、新增和累计步数 |
| `center_时长_round轮次/progress.json`、`training.jsonl` | 更新速度、batch大小及优化器更新数量 |
| `center_时长_round轮次/episodes.jsonl` | 实际采样时长、失步与回稳标签 |
| `center_时长_round轮次/checkpoint.pt` | 该轮策略、优化器及配置 |
| `center_时长_round轮次/evaluation/`、`fine/` | 训练精度评估、全过程100 μs评估及轨迹 |
| `source_snapshot/`、`migration.json` | 源码快照、交接来源与变化范围 |

　　一次联合步表示54机同时作用于同一次网络转移；Agent动作步等于联合步乘54。训练回合包含探索和更新中的权重，其成功比例不能替代冻结策略评估。manifest completed表示采样阶段结束，是否晋级还需检查fine报告和课程journal。

　　截至本次核对，课程已精细通过18个中心阶段，最近通过中心1.19秒的1.18–1.20秒窗口，累计4,616,064个联合步，正在中心1.20秒阶段。全过程100 μs验证的最高网格点为1.20秒，相比默认已通过点0.86秒增加0.34秒。该数值是记录时点快照，后续进度以frontier.json和精细报告为准。

## 已验证事实与范围

　　已有默认参数原生对照和积分精度门禁；训练策略的结果来自固定初态、固定故障位置和单训练种子的精细快速后端。单 minibatch与窄窗口切换是顺序续训，没有相同起点的独立消融，不能把全部收益归因于某一个配置。

　　固定M/D与MAPPO的0.85、0.90、0.95、1.00秒匹配曲线见[逐机频率对照报告](../openmodelica_vsg/ieee118/reports/2026-10-09_23-51_frequency_comparison/report.md)。MAPPO在四组均通过当前任务，默认固定M/D在后三组发生整周失步后也重新接近同步。0.85秒MAPPO瞬态频差高于默认配置。当前证据支持更长故障下避免整周滑移，不支持所有指标都更优或基线永久无法恢复。

　　当前尚未完成这些训练策略的原生OpenModelica在线闭环或命令回放验证，也没有与最优固定M/D的统一比较。模型没有过流和热保护；有限时域回稳不能作为设备短路耐受证明。39节点主线采用完整零状态启动与纯生存目标，118采用完整潮流初态与回稳目标，两者时长边界不能混用。
