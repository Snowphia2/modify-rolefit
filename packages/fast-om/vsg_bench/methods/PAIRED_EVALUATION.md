# 配对评估报告

　　compare_runs读取各方法的run_suite目录，按电气scenario身份配对，再从原始轨迹使用当前metrics重新评分。各方法要求相同split、事件、TaskSpec阈值、期限和决策周期；积分精度可以不同，但完整记录。更换场景标签不影响配对。每个方法在所有case保持相同controller、checkpoint和backend身份。原始文件保留，报告另存。

```bash
.venv-marl/bin/python -m vsg_bench.compare_runs --run fixed=outputs/vsg_bench/fixed_test --run learned=outputs/vsg_bench/learned_test --reference fixed --output outputs/vsg_bench/paired_test_report
```

　　report.json包含逐case原始产物路径、轨迹/结果/provenance哈希、重新评分指标、方法汇总及配对差值；cases.csv和cases.json包含成功、失步、超时、安全失败和无效行。case配对要求相同源数据与动态实现源码哈希，核对快照完整性。comparison_qualified只表示配对完整且这些契约匹配，未代替原生数值gate、可用信息与训练预算审计；qualification_scope明确其范围。

　　受限恢复时间对成功case采用持续回稳时间，对未回稳case采用请求期限减指标开始时刻。失步导致轨迹提前结束时，采用完整请求期限，不用较短仿真长度使失败方法获得优势。异常时间和频率ISE保留实际观测区间，单独标明停止时刻，不能凭较短失败轨迹的较小积分值排序。

　　无效仿真不归为正常物理失步。方法汇总同时报告有效结果分母、覆盖率和无效数量；逐case表保留诊断。任一配对无效时，比较标为未合格，已经计算的有效配对差值作为诊断信息保留，不作为完整方法结论。

　　当前工具为每方法一份冻结运行目录。置信区间采用scenario重采样，表示当前固定清单中场景差异，未表示训练seed不确定性。一个有效配对不生成区间。正式多seed训练比较仍需要seed层聚合和配套评估manifest。

　　paired_feedback_comparison_execution_probe_v1用两个真实33网1秒脉冲测试固定/自定义反馈报告链路。该探针不支持正式方法性能排序。
