# SAC精确续训

　　train入口的--resume当前支持yang_sac_adapted，覆盖GRID118-A54、GRID33-K2及GRID33-K2-TIE快速后端。--steps在新训练中表示本次总步数，在续训中表示新增联合步数。输出目录保持独立，原检查点不覆盖。seed、batch、hidden和replay容量默认从检查点继承；显式修改已保存配置会被拒绝。

```bash
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method yang_sac_adapted --steps 3 --seed 17 --batch 2 --hidden 8 8 --replay-capacity 16 --output outputs/vsg_bench/sac_first_example
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method yang_sac_adapted --steps 5 --resume outputs/vsg_bench/sac_first_example/checkpoint.pt --output outputs/vsg_bench/sac_continued_example
```

　　新runner快照版本为2。旧检查点缺少经验池、电气状态或源码校验信息时，完整续训入口拒绝载入；冻结评估仍可使用原权重。replay容量独立于新增训练预算，续训保持原容量和环形覆盖规则。若需要连续训练与分段训练作精确对照，初始运行应显式设定相同replay容量。

　　保存内容包括每名agent的actor/twin critic/target、温度与三优化器、replay数组和环形指针、经验池采样器、CPU随机状态、电气坐标、未展开相角、逐相触点与电流符号、滑移记录、当前scenario、场景采样器、动作滤波状态、当前观测和回合历史。LU缓存重建，电气储能状态保持。当前累计联合步数用于延续随机预热和更新时刻，回合终止后的下一场景序列也保持。

　　载入核对训练清单身份、算法配置、动作映射、电气实现源码和训练实现源码。版本或源码变化时不宣称精确恢复；新的兼容迁移需要独立验证。原始检查点路径和SHA256写入新的resolved_config。

　　真实33网测试覆盖第1、3、4步保存，随机预热、中途故障/负荷和回合重置；另覆盖多scenario与退出agent的replay。单元测试比较全部学习器/runner字段或对应采样与更新结果。独立CLI进程的8步连续运行与3+5步分段运行比较了212个tensor字段及其他全部学习器/runner字段，逐项一致，见yang_33_separate_process_resume_comparison_v3.json。该证据为小执行资格验证，不是正式训练性能结论。

　　Kang式PPO续训已单独接入，详见PPO_CONTINUATION.md。MAPPO完整续训、39源启动模型和原生FMI电气快照尚未接入。不同平台、依赖版本、并行线程或硬件的逐位等价性尚未验证。
