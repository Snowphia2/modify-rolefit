# Kang式PPO续训

　　train入口的kang_ppo_adapted支持版本2完整runner检查点续训，覆盖已资格验证的118/33/TIE快速电气快照。保存内容包含每机actor/value、优化器、CPU随机状态、电气/事件状态、课程采样器、动作滤波、回合历史和未更新的on-policy rollout。

　　计划分段运行时，中间段使用--preserve-rollout。该参数只抑制本段末尾的未满rollout更新，正常到达rollout长度时仍更新。已保存的raw action、logprob、旧value、真实后继next_value、奖励、终止/截断和有效机组掩码继续参与下一段更新。最终段默认更新剩余rollout。

```bash
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method kang_ppo_adapted --steps 3 --seed 11 --batch 2 --rollout 4 --hidden 8 --preserve-rollout --output outputs/vsg_bench/ppo_first_example
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method kang_ppo_adapted --steps 6 --resume outputs/vsg_bench/ppo_first_example/checkpoint.pt --output outputs/vsg_bench/ppo_continued_example
```

　　若中间段没有保留未满rollout，默认末尾更新会改变策略更新时刻。该配置可以继续运行，但不能与未在该时刻更新的连续训练宣称精确等价。resolved_config中的segment_end_behavior和report中的pending_rollout_steps明确记录行为。rollout长度与算法配置在续训时继承，显式修改被拒绝。

　　测试在真实33网第2/4/5步保存，继续到9步，与连续训练的全部学习器/runner字段、更新loss及回合结果逐项一致；更新时刻均为4/8/9步。机组退出测试确认退休掩码没有因保存恢复重新进入loss。独立CLI进程的9步连续运行与保留3条rollout后的3+6步运行，比较98个tensor及其他全部字段一致，见kang_33_separate_process_resume_comparison_v1.json。

　　小执行资格结果不代表正式训练性能。MAPPO的集中critic与STAB窗口续训另见[MAPPO续训说明](MAPPO_CONTINUATION.md)；39源启动模型和原生FMI电气快照未覆盖。
