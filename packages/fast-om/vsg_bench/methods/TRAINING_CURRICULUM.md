# 电气场景训练课程

　　课程是训练场景采样配置，独立于算法、观测和奖励。TrainingCurriculum只接受train suite，每阶段列出累计联合步数门槛和可选scenario_ids。阶段由0步开始，门槛严格递增，末阶段覆盖完整训练清单。外部身份、验证/测试清单及不完整末阶段会被拒绝。

```json
{
  "suite_id": "example_training",
  "split": "train",
  "scenarios": [],
  "curriculum": [
    {"start_joint_step": 0, "scenario_ids": ["easy"]},
    {"start_joint_step": 50000, "scenario_ids": ["easy", "hard"]}
  ]
}
```

　　上述格式只说明字段，空scenarios不可执行。实际配置见configs/118_curriculum_v1.json，包含21个训练场景，阶段集合数为4/12/21，门槛0/50000/150000联合步。首阶段为名义不超过10MW的单节点负荷case，中间阶段增加给定变化、多节点负荷及50ms故障，末阶段加入线路/源退出和更多故障时长。难度顺序由事件类型和幅度启发式指定，尚未验证性能收益。

　　阶段切换发生在下次回合重置时，正在运行的电气事件不被修改。每个回合在该阶段集合内均匀采样。report保存实际采样scenario、累计联合步和阶段索引。阶段门槛达成时若回合尚未结束，当前回合继续执行。actor观测不加入未来事件安排或剩余课程时长。

　　Kang PPO、Yang SAC及MAPPO四profile共用ScenarioSampler接口，可接受同一课程文件。无课程对照使用同一train清单、不含curriculum字段，按整个集合均匀采样。不同方法的回合数可能因失败终止不同而不同，应同时报告联合步预算、agent步数、实际回合及采样历史，不能把课程收益全部归给reward。

　　SAC检查点保存采样器随机状态、当前阶段进度与完整采样历史，课程进入训练源哈希。续训不重置课程门槛；更换阶段或成员身份被当作训练源/实现变更拒绝。测试覆盖跨门槛的中途保存续训，更新/回合/采样历史与连续训练一致。

　　实际12步33网MAPPO探针在4步回合重置时进入第二阶段，8步后选取负荷case，见mappo_33_curriculum_execution_probe_v1。SAC同格式的CLI续训探针也已运行。小探针只证明执行和状态保存，不证明正式课程有效性。
