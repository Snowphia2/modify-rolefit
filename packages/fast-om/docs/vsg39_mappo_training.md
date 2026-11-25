# 39 节点十机 VSG 的 MAPPO 训练记录与复现

　　本文记录修正逐机 M/D 参数后的短路控制训练，包括纯生存任务、课程推进、checkpoint 选择和后续 EnvPool 实验方案。既有训练采用 Python 物理后端；EnvPool 已完成环境迁移与对拍，本文新增两组训练方案已启动，结果等待训练与精细评估。历史严格回稳任务的细节保留在 [短路运行说明](../openmodelica_vsg/marl/FAULT_README.md)。

## 模型与任务

　　系统采用 IEEE39 母线拓扑与十台 VSG，从完整零状态启动。三相接地故障在物理时间 10 秒投入，采样的故障持续时间决定切除命令时刻。例如 0.95 秒工况对应 10.95 秒切除命令。各相在命令后按电流过零独立开断；这里的切除指故障开关，不涉及发电机退出。

　　快速后端保留 282 个电气状态和八种故障触点组合，切换时保留电感电流与电容电压。控制器采用非线性摆动方程。原始逐机 M/D 作为动作基线，其中 VSG1、VSG3 的 M=0.2，VSG2 的 D=0.02；其余机器的 M=0.02、D=0.2。共同控制器功率基准为 1 GW，频率基准为 60 Hz。

| 项目 | 当前训练配置 |
|---|---|
| 回合期限 | 30 秒 |
| RL 决策间隔 | 10 ms |
| 训练积分 | 常规 1 ms，故障切换附近 100 μs |
| 精细评估积分 | 全过程 100 μs |
| 失步条件 | 任意机对相角相对回合起点的位移差达到 $2\pi$ |
| 生存奖励 | 每步 $\Delta t/30$ |
| 失败惩罚 | 失步扣除 1，并结束回合 |
| 到期成功 | 30 秒内未失步，不附加回稳门槛 |
| 数值失败 | 保存诊断并中止，排除出 PPO 数据 |

　　失步在每个物理积分子步检测。30 秒期限为任务终止，终点不进行价值 bootstrap；rollout 边界使用真实后继价值。有限时域存活允许衰减振荡与共同频率偏移，不能等同于永久稳定或额定频率恢复。

## 动作、观测与网络

　　共享 actor 为每台 VSG 输出两维动作，分别调节 M 与 D。原高斯动作经 tanh 限制后，以系数 0.2 平滑为命令 $u$，执行参数为 $M=M_0 4^{u_M}$、$D=D_0 4^{u_D}$。因此各参数在原始基线的 0.25–4 倍范围内变化。默认策略为零动作，保持原始逐机 M/D。

　　每机 actor 观测为 21 维，包括频率、机间频差、相对相角正余弦、功率、支路端电压、两维执行命令、故障触点状态、剩余时间、已用时间和十维身份编码。集中 critic 输入为 110 维。控制器不接收未来切除时刻。actor 与 critic 各采用两层 128 单元 tanh 网络；actor 输出两维均值，critic 输出共同价值。

| PPO 参数 | 当前值 |
|---|---|
| 并行环境数 | 24 |
| rollout 长度 | 每环境 512 个决策步 |
| 完整 batch | 12288 条联合环境转移 |
| n_minibatch | 1，完整 rollout 一次更新 |
| actor 样本量 | 每完整 batch 为 122880 条智能体样本 |
| PPO epoch | 4 |
| Adam 学习率、eps | 0.0003、0.00001 |
| gamma、GAE λ | 0.9995、0.995 |
| clip、熵系数 | 0.2、0.001 |
| KL 提前停止阈值 | 0.03 |
| 初始 log_std、种子 | −2、7 |

　　一个联合环境步表示十机同时决策并推进一份电网 10 ms。预算不乘十；agent_steps 为联合步数的十倍。原训练 minibatch_size=512，对应完整 rollout 的 24 个 minibatch。后续通过 `--n-minibatch 1` 改为完整 batch，其他 PPO 参数保持原设置。最终不足完整 rollout 的一批包含实际剩余样本。

## 已执行的课程与权重选择

　　最初纯生存课程依次训练 0.3、0.4、0.5、0.6 秒，随后改为均匀随机时长区间，并以 0.01 秒间隔独立评估。随机采样对齐 100 μs 命令时钟，包含区间两端。单 minibatch 续训后，窄区间 0.77–0.80 秒的 60 万步实验通过至 0.79 秒。

　　滑动课程从该权重开始。目标为 $t$ 时，训练区间为 $[t-0.01,t+0.01]$；目标每次增加 0.01 秒。例如目标 0.80 秒在 0.79–0.81 秒训练。每阶段预算依次为 60 万、120 万、240 万联合步。同一目标三轮均未通过则结束。目标点及无故障、0.3、0.4、0.5 秒和 0.60 秒至目标的全部历史网格，通过全过程 100 μs 复核后推进；窗口上端作为诊断，不作为推进条件。

　　每轮继承上一轮 policy 和 Adam 状态，重新初始化环境、回合与随机数生成器。reset 在此表示重新开始采样与阶段预算，不重新随机初始化网络，也不清除 Adam。此类续训无法按位恢复旧进程的环境状态。

　　已完成的滑动课程新增 1440 万联合步，最佳晋级阶段通过 0.60–0.96 秒全网格。目标 0.97 秒三轮未通过，后续出现已学能力退化，最后一轮仅通过至 0.81 秒。报告统一选用目标 0.96 秒阶段 checkpoint，独立复测 0.60–0.98 秒；0.97、0.98 秒失步。最佳权重按最高已通过晋级目标选择，所有曲线使用同一权重。

| 产物 | 路径 |
|---|---|
| 最佳 checkpoint | `openmodelica_vsg/results/marl_fault/survival_sliding_0p80_seed7/target_0.96_addition1/checkpoint.pt` |
| 课程状态 | `openmodelica_vsg/results/marl_fault/survival_sliding_0p80_seed7/sliding.json` |
| 报告权重复测 | `openmodelica_vsg/results/marl_fault/survival_sliding_0p80_seed7/report_best_policy/` |
| 最佳权重报告 | [滑动课程结果](../openmodelica_vsg/reports/survival_sliding_curriculum_results.md) |
| 五组完整频率图 | [固定 M/D 与 MAPPO 对照](../openmodelica_vsg/reports/five_fault_durations_mappo_comparison.md) |
| 最后一轮旧报告 | `openmodelica_vsg/reports/survival_sliding_last_round_archive/` |

## 复现入口

　　以下命令从仓库根目录运行，使用现有 `.venv-marl`。矩阵与精度门槛由当前模型源码生成，训练检查门槛、积分设置和源码哈希。原实验目录保留覆盖保护，新实验使用新的输出目录。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.build_fault
.venv-marl/bin/python -m openmodelica_vsg.marl.validate_fault \
  --h .001 --output openmodelica_vsg/results/marl_fault/survival_validation
```

　　从最佳 checkpoint 开展一个指定区间的续训，可采用下列入口。示例仅说明 CLI 用法，没有作为新实验执行；目标是 0.97 秒，窗口为 0.96–0.98 秒，并检查全部已通过网格。

```bash
.venv-marl/bin/python - <<'PY'
import subprocess
from openmodelica_vsg.marl.train_fault import duration_grid
subprocess.run([
    '.venv-marl/bin/python', '-m', 'openmodelica_vsg.marl.train_fault',
    '--total-steps', '600000', '--num-envs', '24', '--rollout-steps', '512',
    '--n-minibatch', '1', '--duration-range', '.96', '.98',
    '--eval-grid', '.96', '.98', '.01', '--retention-durations',
    '.3', '.4', '.5', *map(str, duration_grid(.6, .96, .01)),
    '--survival-only', '--horizon', '30', '--evaluation-every', '8',
    '--skip-comparators',
    '--resume', 'openmodelica_vsg/results/marl_fault/survival_sliding_0p80_seed7/target_0.96_addition1/checkpoint.pt',
    '--validation', 'openmodelica_vsg/results/marl_fault/survival_validation/h0.001.json',
    '--output', 'openmodelica_vsg/results/marl_fault/example_0p97_new',
], check=True)
PY

.venv-marl/bin/python -m openmodelica_vsg.marl.evaluate_fault \
  --checkpoint openmodelica_vsg/results/marl_fault/example_0p97_new/checkpoint.pt \
  --h .0001 --output openmodelica_vsg/results/marl_fault/example_0p97_new/fine
```

　　自动滑动课程入口为 `python -m openmodelica_vsg.marl.run_sliding_curriculum --checkpoint PATH --output NEW_DIR`。当前脚本新建课程时固定首目标为 0.80 秒，不能将其当作任意目标起点的通用入口。已有完成的 `sliding.json` 会使入口返回；未完成阶段需要先核对 manifest，不能据旧状态重复启动进程。

　　每轮 `manifest.json` 保存任务、PPO 参数、源码哈希、来源权重哈希与新增步数。`training.jsonl` 保存更新指标，`episodes.jsonl` 保存回合结果，`evaluation/` 与 `fine/` 保存 JSON 和 NPZ 轨迹，`source_snapshot/` 保存源码。报告生成函数使用已通过最高目标的阶段权重，结果 JSON 记录实际选择路径与 SHA256。

## EnvPool 两组实验

　　后端准备参考 [EnvPool 迁移与吞吐测试](envpool_migration_performance.md)。独立迁移目录为 `envpool_openmodelica_lab/`，39 节点故障入口为 `VSG39Fault-v0`。环境积分、动作映射、观测、奖励和终止已完成对拍；完整 MAPPO 采样与 PPO 更新已通过短验证，长期训练结果与训练吞吐等待本轮测量。环境扫描的峰值不包含策略推理、PPO 更新与 reset，不能作为训练耗时保证。

| 实验 | reset 时长区间 | 新增训练预算 | minibatch 设置 |
|---|---|---|---|
| A：宽区间端到端 | 0–1.2 秒均匀采样 | 500 万联合环境步 | n_minibatch=1 |
| B：区间课程 | 首阶段 0–0.6 秒；随后 0.6–0.7、0.7–0.8 秒等 | 每阶段 100 万联合环境步 | n_minibatch=1 |

　　用户已明确此处 0.995 为 GAE λ，动作标准差沿用原设置。两组均从随机初始化开始，actor 最后一层均值初始化为零，log_std=-2 且参与学习，Adam 状态全新。后续课程阶段继承各自权重与 Adam。两组使用 64 个环境、192 步 rollout、16 个 EnvPool 工作线程，完整 batch 保持 12288 条联合转移，每 epoch 一个 minibatch，训练积分与纯生存目标保持原配置。

　　宽区间执行完整 500 万步；课程首阶段 0–0.6 秒执行完整 100 万步，之后每个 0.1 秒区间执行 100 万步，当前及历史 0.01 秒网格全过程 100 μs 通过后推进。同一区间连续三轮 100 万步未通过则结束。两组每 80 次 PPO 更新做训练步长评估，各阶段结束分别对末次权重与训练步长网格得分最佳权重进行全过程 100 μs 复核。选择连续通过网格上限更高者，不能将各点不同权重拼接。数值与执行错误保存为 error，不计入学习失败。

| 实验 | 状态目录 |
|---|---|
| 宽区间 500 万步 | `openmodelica_vsg/results/marl_fault/envpool_wide_0p0_1p2_5M_seed7/` |
| 课程每阶段 100 万步 | `openmodelica_vsg/results/marl_fault/envpool_curriculum_0p0_0p6_1M_seed7/` |

　　两组已启动。目录中的 `experiment.json` 保存状态、初始化和每阶段评估，`driver.log` 保存调度输出。各阶段 manifest 保存 PPO 参数、EnvPool 模型与扩展哈希；更新日志统计包含环境采样和 PPO 的训练速度。长期结果尚未得出。启动入口为 `python -m openmodelica_vsg.marl.run_envpool_experiment --mode wide|curriculum --output NEW_DIR`，已有实验目录禁止重复启动。

## 证据范围

　　数值门槛以已核对的基线及轨迹为依据，不能保证所有边界受控轨迹在粗积分与精细积分下标签一致，故晋级依赖全过程 100 μs 复测。原生 Modelica 命令回放属于已记录 M/D 的开环复核，不能替代原生在线闭环；当前报告未完成 MATLAB/SPS 逐点对照。单种子、固定初态、固定故障位置的结论限于当前模型与预算设置。
