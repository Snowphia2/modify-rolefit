# 冻结策略的独立原生反馈

　　fmu_mixed.py为IEEE9、混合39及参数化弱网生成独立OpenModelica FMI2模型。VSG的M/D变为当前控制输入，转子加速度显式除以M，使动态输入不进入描述系统导数矩阵。SG继续自身机械调速，固定外源保持独立60Hz时钟，退出VSG由原生方程恢复baseline。模型不消费EnvPool电气状态、积分器或记录动作表。

　　FMUMixedBackend每个决策时刻读取原生频率、相角、功率、电压、源电流、机械功率、运行源与触点状态，向同一冻结策略提供因果观测。策略重新产生本次M/D，FMU在下一间隔内独立推进。该流程与已记录动作的开环重放区分，两个后端可以产生不同后续动作。通信步长是数值协同接口，未模拟电网通信故障；默认不超过100μs，并在电气命令边界分段。

　　主训练后端仍为EnvPool。FMI当前用于独立评价，单实例、不支持训练精确快照续接，不将其作为已完成的批量训练替代。模型角色、初态、FMU及生成源码摘要进入manifest，独立资源目录在每次重置时重新创建。源退出参与运行mask和失步监控；事件日志区分实际逐相开断时间与已达到的原生方程命令边界，后者未声称独立事件时间测量。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.fmu_mixed \
  REGISTERED_SCENARIO.json --output NEW_FMU_DIRECTORY
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.evaluate \
  REGISTERED_SCENARIO.json --native-fmu NEW_FMU_DIRECTORY \
  --checkpoint EXISTING_CHECKPOINT.pt --native-communication .0001 --output NEW_FEEDBACK_EVALUATION
```

　　当前OpenModelica接受fmiFilter的none/internal/protected/blackBox选项，原有all字符串被拒绝。新导出使用none，并拒绝包含编译/选项Error的结果。FMU归档中的Network_flags.json另行核验s为cvode，记录solver_flag_verified_in_archive。首个未修正选项的FMU产物保留，未用于评价；其归档实际也包含CVODE标志，但过滤与其他选项没有完整接受，因此采用后续有效导出。

　　IEEE9的0.4秒接口预检采用5母线20MW、0.05–0.2秒恒Z负荷脉冲。固定控制原生反馈与EnvPool最大频差9.266e-6Hz、相角0.000105385度，标签一致；Kang PPO4096候选的真正原生反馈最大频差1.042e-5Hz、相角0.000087160度，标签一致。两个gate通过，模型为4控制槽、7监测源。该期限只支持接口及短时数值一致性，不支持正式恢复效果、原生容量、长期稳定或所有策略/事件资格。

　　45秒正式validation负荷工况的同候选反馈评价产物为grid9_kang4096_load5_fmu_closed_loop45_v1。FMU实际日志显示CVODE使用BDF与稠密数值Jacobian；其运行成本单独记录，不能与EnvPool稀疏批量训练吞吐混用。

　　该45秒原生反馈已完成，原生独立存活且恢复，与原EnvPool评价标签一致。最大频差1.073e-5Hz、相角2.292e-5度，gate通过，原生执行墙钟33.715秒。两个后端各自观测并重新决策，实际M/D最大差8.988e-10，机械功率差20.843W。该结果支持一条正式validation负荷场景的反馈一致性，不覆盖短路、其他算法、整套测试或工程容量。

　　7母线50ms短路的45秒反馈评价grid9_kang4096_fault7_fmu_closed_loop45_v1已完成。原生与EnvPool的存活及恢复标签一致，但100μs协同步长下最大频差0.004940762Hz，超过0.001Hz门槛；相角差0.025085度、触点时间差100μs。该结果未取得原生反馈数值资格，失败gate保留。EnvPool积分12.5μs与FMU协同步长25μs的独立闭环复测分别保存新产物，不覆盖原结果，也不消费记录动作。

　　加载FMU前检查归档Modelica文件摘要，并用manifest中的场景重新生成当前方程，逐字核对源码。归档改变和当前生成器方程漂移均拒绝执行。专项测试5项通过，包含两种拒绝路径；完整261项回归对应加入该检查前的版本，后续检查采用专项验证。

## 短路接点时钟与学习策略精度

　　25μs全时段协同与12.5μs EnvPool闭环对照仍未通过频差门槛，最大频差0.001838861Hz、触点时间差75μs。当前FMU日志显示CVODE内部root finding为NO；协同步越过原生nextCheckTime时，离散检测可能延后至该协同步边界。该失败产物保留，没有据此调整预登记门槛。

　　FMUMixedBackend现读取原生fault.nextCheckTime，并在待检测时钟处分段通信，加1ns浮点越界余量。该处理访问原生事件时钟，不修改接点零交越方程、100μs检测周期或故障命令，不替换为EnvPool触点时间。已打开相的原生时钟为无穷，后续保持通常通信步长。新增时钟边界测试连同既有合同共6项通过。

　　grid9_kang4096_fault7_fmu_nativeclock_closed_loop45_v1真实执行45秒，墙钟40.226秒。与grid9_kang4096_fault7_envpool12p5us_closed_loop45_v1比较，最大频差0.000122832Hz、相角0.000602630度、实际触点时间差5.900e-8秒，全部登记gate通过；两个后端各自观测和决策，实际M/D最大差6.515e-8。功率差60.628kW、电压差6.438V、SG机械功率差219.286W另行记录，当前通过门槛仅覆盖频率、相角、触点和结果标签，不代表全部电气量或未采样峰值资格。

　　同一原生结果与原正式validation的100μs EnvPool评价相比，最大频差0.001329133Hz，仍超过0.001Hz门槛。固定控制整套资格不会自动推广为学习策略精度资格。原正式训练与validation记录保留，后续科学效果报告需要对选定学习策略登记更细步长复核，再发布符合精度要求的比较；当前结果只验证一个Kang候选与一个短路工况。

　　当前源码及接点时钟版本的完整回归263项通过，用时239.58秒，日志full_fmu_native_clock_tests_v1.log。此前261项记录属于历史版本，保持原产物。
