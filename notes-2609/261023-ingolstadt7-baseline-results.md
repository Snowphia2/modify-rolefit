# Ingolstadt7 MAPPO / IPPO 首轮训练结果

本次只读取已有结果、轨迹和权重，生成汇总图与表；没有启动训练或新增仿真评估。

## 算法与实现

- CTDE：MAPPO，参数共享 actor 输入本地 47 维观测，critic 输入 7 路口拼接的 329 维观测。
  各 agent 奖励均为全网平均排队数的负值。
- DTDE：IPPO（Independent PPO），7 套独立 actor、critic、Adam 优化器、优势归一化与 ValueNorm 统计。
  actor 和 critic 都只输入该路口本地 47 维观测，奖励为自身入口排队数的负值。
- DTDE 是在实验层复用 HARL 的 PPO 损失构建的独立学习基线，没有引入另一份官方 IPPO 实现，
  底层注册名仍然是 `mappo`；不能仅根据配置中的注册名判断算法训练结构。
- 同一进程统一调度采样，学习器不交换观测、奖励、参数或梯度。不是多机器部署实现。
- 原 CTDE 本来就是分布执行，actor 执行时也只看本地；DTDE 变化发生在训练过程，
  不是简单切断执行时的信号通信。

代码入口与实现：

- `script-2609/ingolstadt7_mappo/config.py`
- `script-2609/ingolstadt7_ippo_dtde/config.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt/exp_config.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt/dtde_config.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt/dtde_runner.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_ingolstadt/overrides/interface.py`
- `packages/HARL/harl/algorithms/actors/mappo.py`（两者复用的 PPO 损失）
- `packages/HARL/harl/runners/on_policy_ma_runner.py`（CTDE 更新流程）

权重核验：CTDE 的 7 份 actor 权重逐项相同，critic 中有 1 个价值输出头；
DTDE 的 actor 1–6 均与 actor 0 不同，critic 文件含 7 套价值网络和各自归一化状态。
DTDE 独立学习器实现经隔离测试确认远端输入/奖励不会进入其他节点的价值预测/回报计算。

## 数据来源与完整性

CTDE：`outputs-2609/261022/ingolstadt7_mappo/261022/1713/28-171-sumo/train/result/`

DTDE：`outputs-2609/261022/ingolstadt7_ippo_dtde/261022/1805/42-195-sumo/train/result/`

两者均为训练种子 11、100800 个累计环境步、4 个并行环境、360 步/回合、10 秒/决策，
完成 70 轮更新、280 个训练回合与 14 次训练期间评估。每次评估仅 1 个回合。
全部保存的标量日志有限，无 NaN/Inf；最佳与最终模型文件均存在。

每套保存 294 条完整轨迹（280 训练 + 14 评估），均为 360 步、57600–61200 秒。
两套每个训练检查点的评估种子匹配：550001、550003、…、550027。
14 条评估轨迹计算的排队总和均与对应日志回报匹配。

## 指标口径

令 Q_i(t) 为控制路口 i 的入口排队数。
CTDE 的 r_i(t) = -mean_j Q_j(t)，DTDE 的 r_i(t) = -Q_i(t)。
评估 logger 对时间和全部 agent 求和，所以两种评估回报均为：

`R_eval = -sum_t sum_i Q_i(t)`

因此本次评估回报可统一换算，`-R_eval / 360` 为全网受控路口的平均排队数，
再除以 7 为每路口平均排队。它不是累计通过车辆数，也不是每车行程时间。

等待指标来自 SUMO `system_total_waiting_time`：每次采样时，对当时在网车辆的
`getWaitingTime()` 求和，再在回合内取平均。原 SUMO logger 排除了终止那一步，
因此两者均使用 359 个采样点。该指标不是每辆车的平均总等待时间或行程时间，
也不能把日志中采样点之和称为精确的累计车辆延误。

## 当前结果

最终检查点均在 100800 步，评估种子均为 550027：

| 指标（越低越好） | MAPPO / CTDE | IPPO / DTDE | 相对降低 |
| --- | ---: | ---: | ---: |
| 全网受控路口平均排队（辆） | 5.5944 | 4.0528 | 27.56% |
| 每路口平均排队（辆） | 0.7992 | 0.5790 | 27.56% |
| 在网车辆当前等待时间之和的采样均值（秒） | 10831.10 | 10553.67 | 2.56% |
| 最后 5 个检查点的每路口排队均值（辆） | 0.7499 | 0.5721 | 23.72% |

最后 5 个检查点对应不同策略和不同评估种子，不能视为最终同一策略的 5 次重复评估。

按排队指标选出的最佳检查点：CTDE 为 93600 步，平均全网排队 4.9778 辆；
DTDE 为 79200 步，平均全网排队 3.7556 辆。两者选中不同评估种子，
不能把这两个最佳值当作同种子测试结果。

最终回合 7 个路口平均排队均更低，绝对改善最大的为 gneJ207（Agent 4）：
1.6028 → 0.6944 辆，其次为 cluster_1757124350_1757124352（Agent 1）：0.5444 → 0.1972 辆。
具体路口 ID 和数值保存在 `final_nodes.csv`。

曲线显示当前预算下 IPPO 的排队指标下降更快、最终更低；两者后期均明显放缓。
等待指标后期差异较小。局部排队度量与全网在网车辆等待度量覆盖范围不同，
因此不能把排队降低 27.56% 扩写为整体交通效率提高 27.56%。

## 科研结论与限制

可报告：已完成 Ingolstadt7 上 MAPPO（CTDE）和 IPPO（DTDE）两套可运行基线，
当前单训练种子的短预算实验中 IPPO 排队指标较低，最终同评估种子下平均排队减少 27.56%。

不能据此断言 DTDE 普遍优于 CTDE。两套同时改变了 actor 参数共享、critic 输入/参数、
个体奖励和归一化方式，差异来源尚未分离。IPPO 中本地信用分配更直接、网络独立，
可能更适合异构路口，但目前只能作为解释假设。
尚无固定最终模型的多评估种子结果，也没有多个训练种子的置信区间。
缺少同条件固定时序/最大压力对照、吞吐量与入口外积压记录；尚未测试扰动、通信延迟或预测补偿。
当前两个 actor 均不使用远端动态输入，因此还不是“延迟远端信息 vs 预测补偿”的实验。

后续可以直接以保存模型开展相同种子的多回合评估，再加入扰动与信息延迟/预测通道。
若要归因 CTDE/DTDE 差异，需要补充奖励和 actor 参数共享方式一致的消融。
新增训练仍由用户启动。

## 产物与复现

对比图：`outputs-2609/261023/ingolstadt7_baseline_comparison/baseline_comparison.png`

该目录还含 `summary.json`、`evaluation_metrics.csv`、`training_metrics.csv`、`final_nodes.csv`。

```bash
uv run python script-2609/analyze_ingolstadt_baselines.py \
  --ctde-result outputs-2609/261022/ingolstadt7_mappo/261022/1713/28-171-sumo/train/result \
  --ctde-trajectories outputs-2609/261022/ingolstadt7_mappo/trajectories/run_171327 \
  --dtde-result outputs-2609/261022/ingolstadt7_ippo_dtde/261022/1805/42-195-sumo/train/result \
  --dtde-trajectories outputs-2609/261022/ingolstadt7_ippo_dtde/trajectories/run_180541 \
  --output outputs-2609/261023/ingolstadt7_baseline_comparison
```

脚本通过 Ruff 与 `uv run ty check --extra-search-path script-2609 script-2609/analyze_ingolstadt_baselines.py`。
运行时断言核对每条评估的队列和奖励、种子和步数，未执行训练。
