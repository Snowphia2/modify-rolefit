# 学习动作的独立原生重放

　　固定M/D通过原生资格，不能证明学习策略连续改变参数后的数值精度。native_action_replay.py读取冻结评价的signals.npz中applied_parameters、parameter_time、控制源索引和原始轨迹。独立Modelica只消费实际已执行M/D，不加载策略权重，也不使用原生观测重新计算动作。因此该检查覆盖一条记录的开环动作轨迹，尚未验证原生策略反馈闭环或整个动作空间。

　　原生模型使用完整RLC、SG机械调速及外源角色方程。动作通过Modelica标准CombiTimeTable按ConstantSegments保持，原时间点和绝对M/D逐项写入controls.txt。仅声明的VSG转子方程改为查表，SG和固定外源不接受该参数；退出后的VSG恢复baseline，其他事件和储能状态沿用原方程。初态相角、控制源映射、每个转移的参数覆盖、决策时刻、有限值及参数正性在编译前校验。

　　产物保留原评价的场景/轨迹/result摘要、原控制器及checkpoint摘要、动作表、完整Modelica、编译/执行日志、CSV、原始原生NPZ和统一评分。频率、相角、实际触点与survived/recovered标签使用validate.compare。功率、电压、源电流和机械功率最大差单列，不把频率/相角通过扩大为完整电气量资格。原策略评价目录保持只读。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_action_replay \
  EXISTING_FROZEN_POLICY_EVALUATION --output NEW_NATIVE_REPLAY_OUTPUT
```

　　首个实际产物grid9_kang4096_load5_native_action_replay_v1使用正式IEEE9 METHOD的Kang PPO seed1、4096步候选、5母线负荷验证工况，重放完整45秒。最大频差6.984e-6Hz、相角1.464e-6度，恢复标签一致，gate通过。功率差91.279kW、电压差19.595V、RMS/峰值电流差2.899/3.914A、机械功率差1.936W均保留。该产物属于validation候选轨迹，不参与checkpoint选择规则，也不能作为测试效果结论。

　　3项模型结构测试覆盖39混合、9混合与固定外源弱网：查表只覆盖VSG、SG保留机械功率、外源保持固定频率、退出后回到baseline。连同来源合同检查7项通过，用时0.63秒。真实编译/积分证据与这些结构测试分开记录，后续需要更多算法、短路及退出工况，以及策略原生反馈闭环。

　　同候选7母线50ms短路轨迹在登记100μs EnvPool步长下，独立原生重放最大频差0.001290344Hz，超门槛；相角0.005269212度、触点差1.93e-11秒、恢复标签一致。grid9_kang4096_fault7_native_action_replay_v1明确保留failed，不因固定控制器已通过而改写该结果。

　　tools.replay_fast_actions保持原记录的实际参数及决策时间，只细化EnvPool电气积分，不给策略新观测或重新选取动作。12.5μs产物grid9_kang4096_fault7_envpool12p5us_replay_v1最大频差0.000086514Hz、相角0.000605436度、触点差2.27e-11秒、标签一致，gate通过。原100μs轨迹及失败报告保持。该对照属于相同开环动作的数值精度检查，不能声称细积分下重新闭环的策略表现。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.tools.replay_fast_actions \
  EXISTING_FROZEN_POLICY_EVALUATION EXISTING_NATIVE_ACTION_REPLAY \
  --h .0000125 --output NEW_FINE_ACTION_REPLAY_OUTPUT
```
