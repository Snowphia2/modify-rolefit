# 原39节点统一场景资格

　　native39.py在原39完整Modelica网络上增加统一诊断输出和评分接口。电气网络保留原线路、变压器、源RL支路及负荷，初始化采用已求解的共同频率周期点。固定倍率作用于十个原VSG的M/D参数；初始电气状态仍采用共同登记点，倍率变化后的暂态由原生方程推进。

　　输出包括十源频率、相角和功率、39母线线电压代理、源逐相瞬时电流形成的RMS/峰值代理、实际故障触点及首次失步时刻。失步由原生相角位移分散达到2π的事件记录，未由快速后端补充。读回原生CSV时采用右极限事件组采样；full_horizon_signals保留完整诊断轨迹，signals在首个失步或安全违规对应决策点截断，统一metric不计入之后轨迹。

　　qualify已支持GRID39-A10的原生参考、EnvPool精度阶梯、逐相触点gate、失败保留与qualified_suite发布。冻结副本包含原矩阵及摘要、原拓扑、Modelica组件和私有EnvPool扩展；原目录作为只读来源。checkpoint_state为原39建立专用物理源码合同，包含减载、矩阵导出及原生参考依赖，不使用33网合同。额定容量、SOC、限流及未经观测的电流峰值不属于本次资格。

　　original39_reduction_qualification_probe_v1以0.4秒双母线减载检验完整工作流，原生与100μs EnvPool频差4.543e-9Hz、相角差9.610e-8度，标签一致，complete=true。严格load_qualified_suites消费已经通过。该证据支持接口及短时对照，不代表25个45秒工况均已通过。

| split | 数量 | 负荷任务 | 短路任务 | 源功率任务 |
|---|---:|---|---|---|
| train | 8 | bus8 ±26.1MW，阶跃或5秒脉冲 | bus31，50/100ms | bus31 ±10MW阶跃 |
| validation | 5 | bus4 ±20MW脉冲；bus8 +30MW与bus4 -15MW组合脉冲 | bus31，75ms | bus31 -15MW脉冲 |
| test | 12 | bus3/23 ±40MW，各含阶跃或脉冲 | bus31，125/150ms | bus32 ±20MW脉冲 |

　　事件均在2秒开始，负荷及源功率脉冲在7秒恢复，观察至45秒，确认窗2秒。任务为同步，初态频率约60.098057Hz。源功率事件改变控制器有功给定，未模拟机械机组退出。减载按初态实际电压校准并校验被动负荷额度。exact split physics去重通过；测试包含负荷位置变化，同时包含同一继承短路位置上的时长变化，不声称跨故障位置泛化。

　　清单位于configs/catalog39_sync_v1。完整25工况资格original39_complete_numerical_qualification_v1已启动，4个独立case worker采用100/25/12.5μs阶梯，每个工况均生成独立Modelica参考，当前尚未发布整套资格。线路/源退出、其他短路母线、恒PQ/ZIP负荷继续实施。

　　当前完整回归269项通过，用时256.84秒。原39原生生成、评分及清单专项9项通过；其中评分截断测试采用合成fixture，物理资格另由上述真实冻结执行证明。45秒双母线减载的既有独立入口也已完成，频差6.965e-9Hz、相角差2.320e-6度，通过对应门槛，该单项结果不替代整套资格。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.qualify \
  vsg_bench/configs/catalog39_sync_v1/train.json \
  vsg_bench/configs/catalog39_sync_v1/validation.json \
  vsg_bench/configs/catalog39_sync_v1/test.json \
  --output NEW_QUALIFICATION_DIRECTORY --workers 4 \
  --ladder .0001 .000025 .0000125
```
