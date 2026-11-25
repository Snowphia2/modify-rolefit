# EnvPool 电气快照与训练续接

　　电气快照入口为 EnvPoolElectricalBackend.electrical_snapshot 与 restore_snapshot。统一的 checkpoint_state.electrical_state 和 restore_electrical_state 按 engine 标记转发。快照使用 float64 Tensor 保存原生物理数组，可以通过 torch.load 的 weights_only 模式读取。

| 层次 | 保存内容 | 恢复规则 |
| --- | --- | --- |
| 电气状态 | 全部复数坐标的实部与虚部 | 保持储能状态，恢复时不执行电压重投影或额外积分 |
| 振荡器 | 相角、转速、初始参考相角 | 固定频率源的转速保持0，参考相角与登记模型一致 |
| 故障接点 | 逐相掩码、清除电流符号、实际开断时间、施加标记 | 校验掩码/符号范围，开断记录不得早于清除命令或晚于保存时刻 |
| 电气事件 | 当前时段、实际应用时刻 | 从模型重建该时段的矩阵、功率设定和运行源掩码；未来事件保持未发生 |
| 失步 | 最大位移范围及首次失步时间 | sticky记录保留，退出振荡器排除在运行范围之外 |
| 求解器 | 每个矩阵键、缓存步长键及首次分解的实际步长 | 重建因子，保持原始浮点步长，不使用舍入键代替实际步长 |
| 控制记录 | 最近一次实际M/D参数 | 与动作滤波状态分别保存；runner继续保存动作滤波器 |

　　按缓存键重新取舍入步长可能改变原矩阵。快照因此同时保存该键首次使用的实际步长。矩阵、投影与分解均由登记模型重建，求解器对象没有进入Tensor检查点。

　　恢复校验场景、模型数组、扩展二进制、原生源码、电气模型源码和Python适配源码的摘要。跨地图、跨后端或源码变化拒绝精确恢复。所有槽位的格式与事件信息在原生状态赋值前校验。适配层要求各槽位的时钟和事件时段同步，符合当前整批同步运行接口。有效快照可恢复已发生invalid transition的实例；invalid状态自身不能产生有效快照。

　　物理快照仅在同步EnvPool已接收全部结果时操作，不保存待执行动作队列或Gym内部elapsed_step计数。benchmark的累计步数、回合记录、随机数、采样器、观测历史、优化器与训练缓冲由完整runner单独保存。现有物理后端由benchmark判定任务结束，原生池没有隐式回合重置。

## 训练入口

```bash
.venv-marl/bin/python -m vsg_bench.train SCENARIO_OR_TRAIN_SUITE.json \
  --method kang_ppo_adapted --steps 4096 --electrical-backend envpool \
  --envpool-threads 1 --output NEW_OUTPUT_DIR
.venv-marl/bin/python -m vsg_bench.train_mappo SCENARIO_OR_TRAIN_SUITE.json \
  --method mappo_stab --steps 4096 --electrical-backend envpool \
  --information-mode common_causal --output NEW_OUTPUT_DIR
```

　　续训使用 --resume CHECKPOINT.pt。未再次给出的后端和线程配置从检查点继承，显式不同配置拒绝恢复。PPO/MAPPO在中间候选段保留pending rollout，末段仍按登记规则更新。SAC保存完整经验池、各优化器、熵系数、目标网络和随机数。采样器缓存原生实例，正常或异常离开训练函数时统一关闭原生线程池。

　　当前训练入口仍按单个联合电网调度，EnvPool承担原生电气子步。真正的多电网并行训练需要逐实例任务历史、独立结束/重置、批量观测与动作调度，继续实施。这里没有将原有EnvPool并行吞吐数据扩展为当前完整训练吞吐。

## 实验流程接入

　　ExperimentPlan的method options可以登记electrical_backend及envpool_threads。同一实验的所有方法保持相同电气后端和线程设置。训练、验证选模、冻结测试、默认固定控制与验证调优固定控制均使用该登记后端。MODELING轨道仍要求共同因果信息及相同配置，METHOD轨道保留算法差异。

　　可执行短流程登记文件为 configs/experiments/33_envpool_multiseed_execution_v1.json。它仍是execution_probe，含3种方法、2个seed、4/8个联合步候选。正式比较仍要求至少5个seed和完整数值资格。

## 已验证证据

　　物理恢复测试覆盖118、33、33-TIE，两个原生实例使用不同随机M/D，在初态、故障期间和电源退出后保存，通过weights_only读取，再从新实例恢复。后续各物理信号、事件日志与最终原生状态向量逐项相等。无效模型身份、阶段、非有限数值不会修改实例。额外构造invalid transition后，合法旧快照恢复并继续推进与独立参照相等。

　　三种基线的测试比较16步连续执行与6+10步续接，模型、优化器、物理状态、随机数、观测历史、采样器、经验池及pending rollout逐项相等。持久化产物envpool_native_training_continuation_v1另比较32步与13+19步，三种方法均通过；场景包含故障和源退出。该结果支持执行与续接机制，不提供正式方法效果声明。

　　33_envpool_multiseed_execution_v2完成三方法、两个seed的训练、验证选模及冻结测试。再次恢复流程后ledger和report字节保持相同，未重新训练或测试。v1较早源码版本的产物保留。全目录190项测试通过，用时89.26秒，另1项invalid恢复专项测试通过。日志为envpool_build/full_native_pipeline_tests.log和snapshot_contract_final_tests.log。
