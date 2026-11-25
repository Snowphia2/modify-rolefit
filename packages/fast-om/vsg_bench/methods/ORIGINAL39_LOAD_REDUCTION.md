# 原39节点被动负荷减小

　　GRID39-A10的load_z事件采用有符号名义MW。正值增加恒阻抗负荷；负值减少原有接地Y电阻负荷。幅度以periodic_original39解出的该母线线电压RMS校准，运行时功率仍随电压平方变化，未称为恒PQ负荷。

　　load39_reduction.py从原Network.mo读取十九个ParallelRLCLoad3的P、Vll、QL、QC和逐相连接，核对其对应的原拓扑母线顺序。当前原负荷的QL/QC均为零。减载只能作用于已有纯电阻负荷的母线，重叠负事件逐个时间阶段求和；总减少电导不得超过该母线原有电导。正增载不增加可移除的原负荷额度。没有原负荷、越过剩余负荷或连接不明确的配置均拒绝执行。

　　离线矩阵导出按减少比例更新原负荷P参数，保留原设备和连接。独立原生参考将同一原电阻负荷替换为时变剩余电导，幅度按原电导比例分配，off_s时恢复原负荷；没有附加负电导注入。矩阵状态、输入和输出名称继续与原282维电气坐标核对。运行使用既有EnvPool kind1原生矩阵阶段切换、并行电网与物理快照，未增加Python积分路径。

| 母线 | 周期线电压RMS | 周期初态原负荷功率 | 名义减载 | 剩余比例 |
|---|---:|---:|---:|---:|
| 8 | 309342.806 V | 461.086946 MW | 26.1 MW | 0.943394624 |
| 4 | 306391.720 V | 172.462218 MW | 10 MW | 0.942016285 |

　　原设备铭牌P与上表周期初态实际消耗不同，因为原电阻参数按设备给定Vll确定，而名义事件按解出的实际母线电压校准。初态仍是原39共同频率的droop平衡点，频率约60.098057Hz；减载不会把这一初态改写为额定60Hz运行点。

　　original39_reduce_two_loads_probe_v1在0.1秒同时施加上述两项减载，0.25秒恢复，观察至0.4秒，EnvPool积分25μs。独立Modelica IDA/KLU对照最大频差4.088e-10Hz、相对角差2.415e-8度，登记频率/相角gate通过；功率差26.878W单列。产物original39_two_load_reduction_native_gate_v1保留原生CSV、生成模型及两后端轨迹。该短时结果不证明45秒恢复、任意策略或全套场景资格。

　　专项original39_reduction_tests_v2共11项通过，用时46.35秒，覆盖正增载回归、真实并行减载、随机M/D、事件恢复、快照精确恢复及重叠越界拒绝。原生生成与矩阵导出来自独立路径。45秒工况original39_reduction45_validation_v1采用2秒减载、7秒恢复、2秒确认窗，原生核验和EnvPool指标评价在独立新目录运行，当前状态见IMPLEMENTATION_STATUS。

　　当前完整回归266项通过，用时242.12秒。EnvPool45秒评价已经完成并判定存活及恢复，最大频率分散0.0066984Hz；独立原生核验仍运行，该工况的长时数值资格尚未发布。

　　该45秒独立原生核验随后完成并通过：频差6.965e-9Hz、相角差2.320e-6度，功率差50.088W单列。产物original39_two_load_reduction45_native_gate_v1保留原生CSV和双方完整记录。该结果限于本工况固定原参数，其他场景和学习控制仍需独立验证；原39统一资格与25工况清单见ORIGINAL39_QUALIFICATION.md。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_events39 \
  vsg_bench/configs/probes/original39_reduction45_validation_v1.json \
  --output NEW_NATIVE_GATE_DIRECTORY
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.evaluate \
  vsg_bench/configs/probes/original39_reduction45_validation_v1.json \
  --electrical-backend envpool --output NEW_EVALUATION_DIRECTORY
```
