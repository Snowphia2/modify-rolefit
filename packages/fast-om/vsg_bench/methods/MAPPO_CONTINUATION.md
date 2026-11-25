# MAPPO与STAB续训

　　train_mappo入口支持版本1完整runner检查点。快照覆盖118、33和33联络线快速后端的电气状态、事件触点、采样器、动作滤波、共享actor、集中team critic、Adam及CPU随机状态。39源启动后端仍保存学习器，未提供完整电气续训；原生FMI快照也尚未接入。

　　STAB的状态包含频率、相角和频差因果窗口，以及超出正常域的偏差窗口。快照保存有效叶节点、时间队列和环形计数，恢复相同的滑动极值树；空叶节点的无穷标记由恢复器重建。当前d、delta_d、正常域判断、各归一化分量和最后观测时刻一并保存。恢复当前观测时不重复推进窗口，并校验当前actor/critic输入与检查点一致。

　　计划分段时，中间段使用--preserve-rollout，保留未满的on-policy数据。已满rollout仍按正常时刻更新。最终段默认更新剩余数据。保存字段包括raw action、旧logprob/value、后继value、团队奖励、终止/截断、有效控制agent和运行源掩码。续训的--steps表示新增联合步，配置继承检查点，显式覆盖被拒绝。

```bash
.venv-marl/bin/python -m vsg_bench.train_mappo vsg_bench/configs/probes/33_resume_qualification_v1.json --method mappo_stab --steps 3 --seed 11 --batch 2 --rollout 4 --hidden-dim 8 --deviation-window .02 --preserve-rollout --output outputs/vsg_bench/mappo_first_example
.venv-marl/bin/python -m vsg_bench.train_mappo vsg_bench/configs/probes/33_resume_qualification_v1.json --method mappo_stab --steps 6 --resume outputs/vsg_bench/mappo_first_example/checkpoint.pt --output outputs/vsg_bench/mappo_continued_example
```

　　四个建模profile的真实33网测试覆盖连续9步与3＋6步续训，更新时刻均为4/8/9，全部policy、optimizer、runner字段及回合记录相等。另有机组退出和课程门槛跨越对照。改变算法配置或损坏窗口时间会被拒绝。

　　独立CLI进程的STAB对照比较78个tensor及其余全部字段，相等记录为outputs/vsg_bench/mappo_33_separate_process_resume_comparison_v1.json。检查点也完成冻结策略评估接口预检。该验证限定于短执行过程，不能据此判断训练收益、数值资格或与论文方法的控制性能关系。

　　完整续训校验实现源码及训练源哈希。源码变动后的旧快照不再被当作精确续训输入，仍可用于兼容的冻结策略评估。保存前若默认更新了短rollout，会形成新的更新时刻；此后可以继续训练，但不能与未在该时刻更新的连续轨迹宣称相等。

　　common_causal模式另外保存全源原始频率/相角、每个历史时刻的运行掩码和时间队列。建模窗口快照当前为版本2，runner格式保持版本1；缺少这些字段或源码不一致的旧runner不会作为精确续训输入。legacy冻结评估仍兼容旧ModelingConfig，默认information_mode为legacy。
