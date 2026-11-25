# 多seed训练与冻结测试

　　experiment入口将共同训练源、验证清单、测试清单、训练seed、候选累计联合步数和各算法配置写入experiment.json。训练源可以是普通train suite或共同课程。按电气身份检查三个split互斥，限定同地图、任务和决策周期。正式计划要求至少5个不同训练seed，所有场景在末次事件命令后至少保留30秒观察；实际触点清除后的观察时长仍需独立核查。

　　每个方法和seed采用累计训练。后续候选从上一检查点完整续训，中间段保留未满rollout，最终段更新剩余数据。SAC保存经验池及各优化器，按每机经验池容量决定更新；随机动作阶段为最初batch个联合步，首次可能更新发生在第batch步。PPO/SAC/MAPPO的算法默认值在执行前展开登记，实际训练报告及检查点保存最终配置。预算同时记录累计联合步、模拟秒、有效agent步、名义agent槽、累计训练墙钟和更新报告条目数；更新报告条目数不能当作优化器梯度步数。峰值内存尚未测量。

　　各候选只在validation清单运行。排序依次使用恢复率、存活率、异常时间和频率ISE，完全同分时选择较早检查点。存在invalid或缺失场景的候选不参与选择；真实物理失败保留为有效失败。所有候选都无效时，selection.json保存空选择及候选诊断，该seed不执行学习策略测试。测试成绩不会改变已选检查点或触发续训。

　　选定检查点的SHA写入selection.json，并在测试前核对。所有测试case使用同一份冻结检查点。统计汇总重新读取原始轨迹，核查共同任务、动态实现及检查点身份，再计算每个seed在固定测试清单上的指标。主表包含每方法的seed均值、样本标准差和seed bootstrap区间；方法差值按共同seed配对，固定控制参考保持确定性。固定测试清单内的场景变化不计入训练seed重复数。

　　存在无效或未执行seed时，汇总展示请求seed、完整seed、诊断和有效部分描述统计，primary_inference_eligible为false。正式比较的描述统计也只适用于登记的快速后端，numerical_qualification_complete保持false；原生精度gate另行验收。执行预检不形成正式效果结论。

　　学习策略原生核验见[原生反馈评价](NATIVE_FEEDBACK.md)。IEEE9的Kang4096候选表明，固定控制合格的100μs积分步长在50ms短路学习闭环下仍可能超过频差门槛；该候选采用12.5μs EnvPool与按原生接点时钟分段的FMU后通过。此结果不覆盖其他候选、种子和测试工况。后续原生资格应引用选定检查点、对应事件、实际精度和独立gate，保留原快速后端结果及失败证据。

　　流程使用排他文件锁，防止同一实验目录同时执行。ledger.json记录每个已完成阶段的全部文件哈希。恢复运行核对计划、实现和产物，复用已完成阶段；改动或缺失文件会被拒绝。取得排他锁后，未入ledger的中断阶段归档至interrupted目录，再按登记配置重试，原始诊断不被覆盖。

```bash
.venv-marl/bin/python -m vsg_bench.experiment vsg_bench/configs/experiments/33_multiseed_execution_v1.json --output outputs/vsg_bench/new_multiseed_probe
.venv-marl/bin/python -m vsg_bench.experiment vsg_bench/configs/experiments/33_multiseed_execution_v1.json --output outputs/vsg_bench/new_multiseed_probe --resume
```

　　真实执行预检的当前产物为outputs/vsg_bench/33_multiseed_execution_v4。Kang PPO、Yang SAC和MAPPO-STAB各执行seed7/11，在第4/8步形成候选，分别选择验证最优检查点，完成冻结测试及固定默认参数参考。每个split仅含一个40ms执行场景，末次命令后只有30ms，因此该预检不能替代正式40/45秒电气任务。v1/v2/v3产物保留当时实现范围，当前恢复行为以v4的源码哈希为准。v4完成后再次--resume核对阶段复用。

| 计划 | 轨道 | 方法 | seed数 | 累计候选步数 | 执行状态 |
|---|---|---|---|---|---|
| 33_multiseed_execution_v1 | METHOD | Kang PPO、Yang SAC、MAPPO-STAB | 2 | 4、8 | 执行预检完成 |
| 33_sync_method_registered_v1 | METHOD | Kang PPO、Yang SAC、MAPPO-STAB及固定控制 | 5 | 4096、16384、65536 | 已展开，未训练 |
| 33_sync_modeling_common_registered_v2 | MODELING | MAPPO四种观测/reward配置及固定控制 | 5 | 4096、16384、65536 | 已展开，未训练 |

　　两份正式计划使用33同步清单的8训练、5验证、12测试场景，统一45秒；固定控制候选M/D倍率各取1/4，只使用validation选择。正式计划的最后预算为每方法每seed65536联合步，即655.36秒模拟交互。METHOD保留算法网络和奖励差异。MODELING采用共同因果历史和相同摘要槽位，核验实际参数形状、容量、初始化及信息合同，详见[MODELING容量与信息合同](MODELING_FAIRNESS.md)。正式训练之前还需完成全场景数值资格。

　　正式计划可通过--resolve-only展开至一个新JSON文件，不启动训练。当前展开产物为33_sync_method_registered_resolved_v2.json和33_sync_modeling_common_registered_resolved_v1.json。这些文件证明配置能够解析及split互斥，不能作为正式训练完成证据。
