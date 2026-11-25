# 冻结控制故障时长扫描

　　当前扫描默认EnvPool，electrical-backend与envpool-threads可显式配置。各时长保存独立轨迹、触点及后端信息，numerical_qualification_complete默认为false。历史Python扫描保持原结果。

　　compare_frontiers比较同一模板、同一冻结控制器和同一网格的粗细步长扫描。fine步长要求更小；检查点摘要和控制配置不同在输出前拒绝。各case重新比较频率、相角、触点和标签，核对主扫描行与result文件。通过标签改变时记录precision_sensitive，粗细边界同时保留。比较失败或时间覆盖不足保留原因。粗细一致不构成独立原生资格，exact_CCT_claim保持false。

```bash
.venv-marl/bin/python -m vsg_bench.compare_frontiers \
  EXISTING_COARSE_SCAN EXISTING_FINE_SCAN --output NEW_COMPARISON_DIRECTORY
```

　　0.2秒IEEE9真实预检使用验证选定Kang65536检查点，0/20/40ms分别以100μs与12.5μs重新闭环。三项精度gate通过，最大频差0.000629423Hz，标签一致。该预检不支持长时存活或CCT结论。协议测试7项通过，包含合成标签敏感与检查点拒绝场景，物理证据另由真实执行证明。

　　grid9_fault7_survival_frontier45_v1登记2秒投入故障，扫描0/50/100/200/400/800/1200ms，统一45秒、12.5μs积分。固定原参数与验证选定Kang65536各自冻结运行，最长命令后仍观察41.8秒，实际清除后观察时间另行记录。当前尚未完成，单方法一种子不代替五种子统计，独立原生资格继续核验。

　　上述两组快速扫描随后均完成，7个网格点全部存活通过，到1.2秒未找到失败点。当前只报告测试范围内下界，尚未显示边界优势，未给出有限精确CCT。两组均无invalid；原生资格标记仍为false，不能据较细积分自动扩展为原生边界资格。

　　frontier扫描使用同一地图、初态、TaskSpec与冻结控制器，仅改变三相故障的切除命令时长。零时长case移除故障事件，其余电气事件保留。非故障事件保持模板给定时间；复合故障后切线若需要跟随改变后的清除时刻，需要另行建立模板，不以当前入口自动移动事件。

```bash
.venv-marl/bin/python -m vsg_bench.frontier vsg_bench/configs/probes/33_survival_frontier35s_v1.json --durations 0 .025 .05 .075 .1 --output outputs/vsg_bench/frontier_fixed_example
.venv-marl/bin/python -m vsg_bench.frontier vsg_bench/configs/probes/33_survival_frontier35s_v1.json --durations 0 .025 .05 .075 .1 --m-factor 4 --d-factor 4 --output outputs/vsg_bench/frontier_high_example
```

　　控制器可由固定倍率、--adaptive-bench、--selected-control或--checkpoint指定，互斥条件明确。每个故障时长保存原始轨迹、参数、源码快照、事件日志和指标，扫描不进行学习或针对该时长调参。存活任务的通过条件包括无失步、运行到请求期限、安全条件通过以及实际故障触点已全部开断；恢复任务采用正常域持续回稳条件。

　　报告保留命令时长与逐相实际开断时长。新版本另给出命令后请求观察时间与实际清除后已记录观察时间；旧报告可由end_s、on_s及开断时间重算。实际时长可能超过命令时长，100μs接点检测时钟与积分步长分别记录。

　　故障时长网格包括零时长，递增且唯一。连续通过边界表示从零case开始直到首个失败前的最后通过网格点；最大已测试通过时长允许包含后续孤立通过点。网格不能证明精确CCT。最后网格点通过时只报告测试范围内下界。非单调通过结果完整保留，不能以二分法假设掩盖。

　　无效仿真不作为物理失败。遇到invalid仍继续其他时长，整组boundary_kind标为unqualified_invalid_cases，不发布连续边界。发生安全失败时也不能因相角未滑移而计为通过。故障实际开断状态和时刻通过独立数值gate核验。

　　当前运行33_fault28_fixed1_survival_frontier_v1和fixed4版本，各测试0/25/50/75/100ms，故障2秒投入、运行到35秒。25μs积分、100μs实际触点检测，所有命令解除后至少30秒观察。完成前不报告边界。28母线75ms单case此前在10秒投入时的原生精度门槛通过，不能自动覆盖全部时长和倍率。
