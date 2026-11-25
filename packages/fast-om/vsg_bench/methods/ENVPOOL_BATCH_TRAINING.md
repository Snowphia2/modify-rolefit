# 多电网并行采样与MAPPO训练

　　NativeGridBatch在真实AsyncEnvPool中维护多份完整电网。每个槽位选择登记场景，各场景可以有不同电气事件、故障位置和积分步长，但同一池保持相同地图、电气坐标形状、任务和决策周期。输入是各槽位全部VSG的物理M/D，电气子步和事件由原生工作线程执行。

## 场景、局部重置与快照

　　原生model_files配置登记各场景数组。每个数组包含积分周期、决策周期、故障施加及清除指令；模型的拓扑时段矩阵、基准源参数与运行源信息沿用已验证导出。原生结果返回model_id，适配层核对槽位模型身份。不同场景的事件记录长度可不同，原生接口按池最大长度填充，槽位视图只读取其登记事件长度。

　　局部reset只作用于指定槽位，未重置实例的储能坐标、相角、接点和事件进度保持原值。切换场景时原生先准备所有新模型，再替换选中实例。恢复批量快照也先完成全部模型与物理状态校验、因子重建及有限观测检查，再提交状态。无效恢复不会留下部分实例已经替换的结果。

　　NativeSlotView提供单实例的因果设备上下文、物理量及控制映射，供任务历史计算使用。视图没有独立电气步进、重置或快照接口；这些操作通过整个池执行。批量快照保存每个槽位当前模型、独立物理时钟和状态，允许实例处在不同回合阶段。

## 任务历史与训练

　　NativeMAPPOBatch每个槽位各自维护动作滤波、确认窗、异常变量与势函数、共同因果历史，以及完整当前回合的指标轨迹。一步批量交互返回终止前的next observation和next state。训练先保存该转移和价值估计，再局部重置完成回合的槽位，避免把新回合初态作为旧回合终态。未重置终止槽位时，后续step被拒绝。

　　ScenarioSampler.choose提供原有均匀采样及课程阶段选择，选择过程与原生后端实例创建分离。课程时钟按累计joint-grid transitions推进，场景变化仅在回合重置时生效。每个槽位有独立历史，公共模型共享actor和集中式team critic。

| 量 | 定义 | 四电网示例 |
| --- | --- | --- |
| vector step | 一次批量动作提交 | 32次 |
| joint-grid transition | 一份电网推进一次决策间隔 | 128步 |
| agent step | 一台当时可运行VSG的一步 | 按运行掩码累计 |
| nominal agent slot | 电网步数乘控制槽位数 | 两台VSG时为256 |
| rollout step | 一个批量时间位置 | 四个位置、每位置四份电网，产生16份team转移 |

　　train_mappo_batch使用原有MAPPO及活动机组掩码更新，在[时间、电网、机组]排列上计算GAE与PPO。预算--steps按joint-grid transitions计数，并要求能被num_envs整除。中间候选段保留pending rollout，完整状态同时保存原生池、任务历史、动作滤波、场景采样器、随机数、优化器和训练缓冲。恢复后逐步续接，不重新采样已完成的转移。

```bash
.venv-marl/bin/python -m vsg_bench.train_mappo_batch TRAIN_SUITE.json \
  --method mappo_stab --steps 4096 --num-envs 8 --num-threads 2 \
  --rollout-steps 128 --batch 128 --information-mode common_causal \
  --output NEW_OUTPUT_DIR
.venv-marl/bin/python -m vsg_bench.train_mappo_batch TRAIN_SUITE.json \
  --method mappo_stab --steps 4096 --resume CHECKPOINT.pt \
  --output NEW_CONTINUATION_DIR
```

　　当前并行训练入口覆盖MAPPO四个观测/奖励profile。独立PPO及SAC仍使用已验证的单电网原生训练入口，批量采样与更新继续接入。实验总入口的批量调度及正式长周期多seed运行也待补齐。此阶段不提供完整训练吞吐或正式方法效果结论。

## 验证记录

　　三张地图118、33、33-TIE分别在一个池中运行3个不同场景，故障场景使用25μs，负荷/稳定场景使用100μs，3槽位及2个工作线程使用不同随机M/D。局部将一个槽位改为另一场景，其余两个原生状态向量保持不变；随后各槽位与独立单实例执行逐项相等。另验证不同模型、不同回合时钟下的批量物理恢复及失败恢复无部分状态修改。4项测试通过。

　　MAPPO批环境测试覆盖独立任务历史、局部重置、终止前转移、不同回合时钟恢复及无效命令快照拒绝，后续观测、状态、奖励、终止和活动掩码逐项相等。训练测试使用3电网、2线程、60个joint-grid transitions；连续训练与21+39步恢复的policy、optimizer和完整runner逐项相等。

　　持久化产物envpool_batched_mappo_execution_v1采用4电网、2线程、128个joint-grid transitions，即32个vector ticks。连续训练与52+76步分段的policy、optimizer和runner_state逐项相等。检查点及comparison.json保存执行证据；该短流程使用现有执行训练套件，正式效果比较仍待后续实验。

## 独立PPO与SAC并行入口

　　NativeIndependentBatch提供各电网独立的Kang局部观测及Yang理想邻居观测、动作滤波、回合历史和退出机组掩码。该入口没有引入STAB确认窗或潜在状态特征。Kang保留共享团队tracking reward及物理失败惩罚，Yang按角频率约定计算邻居离散与平均参数偏移成本。

　　train_independent_batch支持两个基线的真实并行原生采样。PPO以[时间、电网、机组]排列计算各局部value的GAE，退出机组在退出转移上terminal，后续actor/value样本排除。SAC先使用当前actor收集整批动作，再按slot-major、agent-major顺序插入各自经验池；本地经验数达到batch后，每条有效机组转移更新一次。退出转移保留，退出后不再新增该机组样本。暖启动按联合电网转移数计算，跨越暖启动预算的批次分别处理前缀随机动作与后缀策略动作。

　　并行采样改变了策略更新与数据收集的时间排列，SAC因此记录其收集/更新顺序及更新数据比例。它保留每条有效转移一次更新，不把一次vector call当作一条物理转移。各算法按共同电网步数统计资源，名义机组槽位与实际运行机组步数分别报告。

```bash
.venv-marl/bin/python -m vsg_bench.train_independent_batch TRAIN_SUITE.json \
  --method kang_ppo_adapted --steps 4096 --num-envs 8 --num-threads 2 \
  --rollout-steps 128 --batch 128 --output NEW_OUTPUT_DIR
.venv-marl/bin/python -m vsg_bench.train_independent_batch TRAIN_SUITE.json \
  --method yang_sac_adapted --steps 4096 --num-envs 8 --num-threads 2 \
  --batch 128 --replay-capacity 65536 --output NEW_OUTPUT_DIR
```

　　包含源退出的三电网、60联合步续接测试通过，连续执行与21+39步的learner、runner、经验池、优化器、随机数和回合记录逐项相等。独立参考测试将并行观测、奖励及两侧活动机组掩码与三份单实例执行逐项比较，两个方法均通过。首次退出测试的随机采样没有覆盖足够长的退出回合，已用两个均含退出的不同场景补齐；失败日志保留。奖励比较按原训练float32输出精度执行。

## 实验主流程并行登记

　　ExperimentPlan新增num_envs登记。各方法使用相同电气后端、线程数和并行电网数，候选联合步数要求整除num_envs。num_envs大于1时分别调度MAPPO或独立基线的批量入口，验证选模和冻结测试继续使用登记原生后端。串行入口保持原预算定义。

　　短流程文件33_parallel_envpool_execution_v1.json覆盖三方法、两seed、12/24电网步候选；实际产物33_parallel_envpool_execution_v2全部请求seed评分完成，恢复时ledger字节不变。MODELING短流程33_parallel_modeling_common_execution_v1覆盖四profile、两seed，同样完成训练、验证选择与冻结测试；实际检查点的参数形状、数量、初始化及共同信息契约审计通过，各profile在本配置均为1757参数。它们仍为execution_probe，未建立正式方法优劣。

　　持久化独立基线精确续训证据为envpool_parallel_independent_continuation_v1：3电网、2线程、96联合步，与39+57续接的learner_state和runner_state逐项相等。完整训练/测试场景的原生数值资格正在独立执行，正式长周期多seed实验在资格和冻结协议齐备后推进。
