# 十台 VSG 短路 MAPPO

　　当前纯生存训练、滑动课程与最佳 checkpoint 的统一说明见 [39 节点 MAPPO 训练文档](../../docs/vsg39_mappo_training.md)。本文保留早期严格回稳实验及各阶段入口记录。

　　`build_fault.py` 从当前 Modelica 源导出八种触点组合。每种组合保留 282 个电气状态、三相故障电阻、共同接地电阻与并联电阻吸收支路。拓扑切换保留所有电感电流与电容电压。状态、输入与输出名字逐项核对后才能生成矩阵清单。

　　`fault_plant.py` 复用已有谐波 FOH 电气积分及 Heun 控制器积分。正常子步为 1 ms，故障投入附近和逐相开断期间为 100 μs。开断命令只锁存当前符号，后续采样检测符号变化并分别开断。训练入口核对矩阵、Modelica 源、后端与环境的 SHA-256，以及指定积分设置对应的验证结果。下方训练命令采用已得到成功训练样本的短课程与低探索设置；默认 CLI 设置保留首轮对照参数。

　　首轮从完整零状态启动，故障在物理时间 10 秒投入，20 秒截止。没有恢复不完整的暖启动状态。零动作保留逐机 M、D；十机共同功率归一化基准为 1 GW。动作映射为基线乘以 $4^u$，$u$ 按 0.2 系数平滑，10 ms 决策一次。初始 actor 输出均值为零，默认原高斯标准差为 $e^{-2}$。`--initial-log-std -4` 将标准差降为 $e^{-4}$，用于检验探索扰动对严格末段验收的影响。

　　局部观测为 21 维：本机频率、相对共同频率的偏差、相对相角正余弦、本机功率、本机支路端电压、已执行动作两维、当前是否有闭合故障触点、剩余时间、已用时间和十维身份编码。critic 接收十机局部物理量汇总的 110 维状态。actor 不接收未来切除命令时刻。频率没有强制回到 60 Hz。

　　全过程相角滑移相对于 episode 起点计算。任意机对达到 $2\pi$ 提前终止。每个电气子步检查，首次时间保存在后端；环境至多在当前决策间隔末返回终止。故障时低电压不构成失败条件。本轮没有加入未经标定的频率越界终止。

　　回稳判据为最后完整 2 秒窗口的最大机间频差小于 0.01 Hz、单机频率峰峰值小于 0.01 Hz、机对相角范围小于 0.5 度。这些是首轮工程阈值，正常无故障轨迹通过，尚未完成成功恢复轨迹的统一阈值标定。存活奖励为每步 $\Delta t/20$；失步或终点未回稳扣除 1。20 秒截止属于任务终止，GAE 不进行价值 bootstrap；rollout 边界仍使用真实后继价值。数值失败写出状态并中止训练，禁止进入 PPO。

　　默认训练初期采样无故障、0.3、0.59 和 0.7 秒故障。`--short-curriculum` 则先采样无故障、0.1、0.15、0.2 和 0.3 秒故障；0.3 秒独立评估通过后提高至 0.59/0.7 秒，0.59 秒通过后增加目标场景比例。短故障课程依据实际基线回稳测量提供成功与边界样本。每八次更新进行确定性独立评估；无故障、0.3 和 0.59 秒全部通过后，课程提高 0.7 秒的占比。0.8 秒仅用于外推评估。评估不采样探索动作。五个固定场景的通过比例不代表随机故障分布成功率。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.build_fault
.venv-marl/bin/python -m openmodelica_vsg.marl.validate_fault --h .001
.venv-marl/bin/python -m pytest -q openmodelica_vsg/tests/test_fault_env.py openmodelica_vsg/tests/test_mappo.py
.venv-marl/bin/python -m openmodelica_vsg.marl.train_fault --total-steps 300000 --num-envs 24 --short-curriculum --initial-log-std -4 --output openmodelica_vsg/results/marl_fault/mappo_short_low_std_new
```

　　`replay_fault_native.py` 将评估轨迹中的实际 M/D 作为零阶保持时序输入，交给原生 Modelica 电路重新积分。源文件通过独立副本修改控制器参数接口，主模型保持原样。回放核对完整时间范围、数值有效性、单机频率、相对角、实际开断和末段指标。该验证是已记录命令的开环回放；尚未验证原生后端在线闭环及 MATLAB/SPS 数值一致性。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.replay_fault_native --trajectory openmodelica_vsg/results/marl_fault/mappo_seed7/evaluation/trained_duration0.7.npz --duration .7 --output openmodelica_vsg/results/marl_fault/native_trained
```

　　输出包含初始权重、最终权重、阶段最佳权重、逐次 PPO 更新日志、逐回合记录、五场景完整轨迹及评估 JSON。运行目录有覆盖保护。`--resume` 从已保存策略和优化器启动新目录；环境及 RNG 重新初始化，属于继续训练，无法按位恢复前一进程。目标步数是本次新增的联合环境步；agent 动作步为其十倍。

　　观测电压来自各机 `branch_<sid>.n` 输出，按机器顺序计算三相瞬时线电压 RMS；内部变压器节点也按该接口读取。调试实验曾将母线 30–39 电压依次分配给十机，导致观测错配。`mappo_seed7`、`mappo_seed7_continue`、`mappo_short_curriculum_seed7` 和 `mappo_short_low_std_seed7` 为修正前调试权重，后续不复用。修正后首轮目录为 `mappo_corrected_voltage_seed7`。

　　最终策略另用完整 100 μs 子步复核。0.59 秒场景出现失败类型差异：1 ms 下超时未回稳，100 μs 下失步。因此 1 ms 验证门槛仅支持已核对的基线和轨迹，不保证边界受控轨迹的失步标签一致；新策略的报告应包含精细复核。

## 纯生存课程

　　新目标取消末段回稳阈值。`--survival-only` 下，每个未失稳决策步获得生存奖励；整周相角滑移扣除失败惩罚并终止。回合期限到达且没有失步记为 `survived`，不扣除超时罚分。数值失败仍写出诊断并中止，不当作物理失稳。

　　`--ordered-curriculum` 使用 0.3、0.4、0.5、0.6 秒固定故障阶段。新回合在当前阶段采样，正在执行的旧阶段回合继续完成；回合日志记录实际采样阶段。每阶段累计至少 98304 个本阶段联合环境步，当前及已学阶段连续两次确定性评估存活后才能推进。训练始终检查无故障场景。评估回合不进入训练数据。

　　本轮回合期限为 30 秒，奖励完整回合累计为 1，物理失步扣除 1。初始 log_std=-2，因为新目标允许未失稳的振荡轨迹继续获得生存奖励，不再要求带探索动作的末段达到回稳阈值。回合期限和目标写入 checkpoint，精细评估按同一配置读取。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.validate_fault --h .001 --output openmodelica_vsg/results/marl_fault/survival_validation
.venv-marl/bin/python -m openmodelica_vsg.marl.train_fault --total-steps 1200000 --num-envs 24 --ordered-curriculum --survival-only --horizon 30 --initial-log-std -2 --evaluation-every 4 --validation openmodelica_vsg/results/marl_fault/survival_validation/h0.001.json --output openmodelica_vsg/results/marl_fault/survival_curriculum_new
.venv-marl/bin/python -m openmodelica_vsg.marl.evaluate_fault --checkpoint openmodelica_vsg/results/marl_fault/survival_curriculum_seed7/checkpoint.pt --h .0001 --output openmodelica_vsg/results/marl_fault/survival_curriculum_seed7/fine
```

　　原始参数在完整 100 μs 对照下，0.3、0.4、0.5 秒故障均未失步；0.6 秒首次滑移为 11.5462 秒。0.5 秒原始参数延长至 40 秒仍未失步，其振荡逐步衰减。此前的回稳指标仅保留在历史诊断文件，不再决定新课程的奖励或推进。

　　120 万步纯生存课程已完成，最终策略在全过程 100 μs 评估的五个固定场景均存活至 30 秒；冻结策略的 24 个 0.6 秒随机动作回合均存活。491520 步检查点的 0.6 秒命令原生回放也存活，但最大频率误差 0.110 Hz、相对角误差 9.72 度，尚未完成受控轨迹逐点精度验收。详见 [纯生存课程报告](../reports/survival_curriculum_results.md)。

## 扩展至 0.7 与 0.8 秒

　　课程时长通过 `--curriculum-durations` 指定，要求正数且严格递增。`--retention-durations` 指定已学阶段的独立复测时长。新的课程从列表第一个时长开始；继承策略和优化器状态，任务配置逐项匹配后才允许续训。旧回合状态与 RNG 重新初始化，新增采样步数单独记录。manifest 保存来源权重 SHA-256 与旧权重累计步数。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.train_fault --total-steps 600000 --num-envs 24 --ordered-curriculum --curriculum-durations .7 .8 --retention-durations .3 .4 .5 .6 --survival-only --horizon 30 --evaluation-every 4 --resume openmodelica_vsg/results/marl_fault/survival_curriculum_seed7/checkpoint.pt --validation openmodelica_vsg/results/marl_fault/survival_validation/h0.001.json --output openmodelica_vsg/results/marl_fault/survival_extend_new
```

　　每阶段至少 98304 个本阶段联合步，当前时长及全部较短评估时长连续两次存活才推进。未通过阶段不跳过。阶段列表长度不再固定，评价目录保存无故障、已学时长和新增时长。最终 checkpoint 包含本次评价列表和任务配置，完整 100 μs 复核自动读取。

## 0.6 至 0.7 秒随机时长训练

　　按最新训练要求，固定 0.7 秒扩展已停止，原目录标记为用户调整课程后的中止运行。新运行从完成 0.6 秒课程的最终权重开始，使用 `--duration-range .6 .7` 在区间内均匀采样。故障时长按源断路器 100 μs 命令时钟量化，包含两端，共 1001 个可采样时长。每次回合重置独立采样；实际时长保存在逐回合日志。

　　`--eval-grid .6 .7 .01` 固定评估 0.60、0.61、0.62 至 0.70 秒，另检查无故障、0.3、0.4、0.5 秒已学场景。训练连续区间和确定性网格分别记录，不能由某个网格点通过推断整个区间都通过。新一轮先完成区间训练，不自动跳至 0.7–0.8 秒。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.train_fault --total-steps 600000 --num-envs 24 --duration-range .6 .7 --eval-grid .6 .7 .01 --retention-durations .3 .4 .5 --survival-only --horizon 30 --evaluation-every 8 --resume openmodelica_vsg/results/marl_fault/survival_curriculum_seed7/checkpoint.pt --validation openmodelica_vsg/results/marl_fault/survival_validation/h0.001.json --output openmodelica_vsg/results/marl_fault/survival_random_new
```

## 持续预算扩展

　　`run_survival_frontier.py` 从指定权重继续当前 0.6–0.7 秒区间。每个区间依次追加 60 万、120 万、240 万联合步；当前及已学网格全过程 100 μs 全部存活时增加 0.1 秒并重新开始预算轮数。三轮追加均未完整通过同一区间，结束并生成最终报告。执行错误单独标记为 error，不能计为一轮学习失败。

　　训练连续两次粗积分网格全部通过时可提前结束该轮采样，但推进仍依赖独立精细复核。全过程 100 μs 评估保持同一回合期限和纯生存目标。每轮新增预算、实际采样量、精细未通过点、权重哈希与推进记录保存到 `frontier.json`。任务期限和物理约束保持原设置。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.run_survival_frontier --checkpoint openmodelica_vsg/results/marl_fault/survival_random_0p6_0p7_seed7/checkpoint.pt --output openmodelica_vsg/results/marl_fault/survival_frontier_seed7
```

　　最终报告为 `reports/survival_frontier_results.md`，配套 JSON 保留逐轮证据。从 0.60 秒至最后区间上端，每 0.01 秒单独生成一张默认固定参数与最终策略对照图，图含 VSG2 频率、最大机间频差、机对相角位移。默认策略为原始逐机 M/D 的零动作策略。失步后的曲线不补齐为虚构数据。连续三轮未学会仅限制于当前算法、模型、种子和预算设置，不证明控制在物理上不可能。
# 完整 rollout minibatch 补充实验

　　后续滑动区间实验从 `survival_reset_0p77_0p80_seed7/training/checkpoint.pt` 继续，该权重全过程 100 μs 精细评估通过至 0.79 秒。入口 `run_sliding_curriculum.py` 以 0.80 秒为首个目标，训练窗口为目标前后各 0.01 秒，每次推进目标 0.01 秒。保持 n_minibatch=1；各目标预算为 60 万、120 万、240 万步，目标及此前网格精细复核通过后推进，窗口上端不作为推进条件。状态和逐轮日志保存在 `results/marl_fault/survival_sliding_0p80_seed7`。最终报告为 `reports/survival_sliding_curriculum_results.md`。每轮继承权重及 Adam 状态，回合与随机采样重新初始化。

　　当前 0.70–0.80 秒区间第三轮继续使用原设置。若该轮完整 100 μs 网格失败，后台任务等待原流程报告完成，保留报告与最终轨迹，然后继承最终权重及 Adam 状态，采用 `--n-minibatch 1` 续训。完整 batch 保持 24×512=12288 条联合环境转移，actor 每次处理 122880 条智能体样本。其余 PPO 参数保持原设置。该实验属于顺序续训比较，没有独立同初始权重消融。

　　切换后各区间预算重新依次追加 60 万、120 万、240 万联合步，三轮仍未通过则生成最终逐点对照报告。检查间隔为五分钟。等待任务状态为 `results/marl_fault/survival_frontier_seed7/fullbatch_pending.json`；旧报告和最终策略轨迹保存在同目录的 `before_nminibatch1`。训练入口也支持 `--n-minibatch 2`，当前排队实验采用 1。
