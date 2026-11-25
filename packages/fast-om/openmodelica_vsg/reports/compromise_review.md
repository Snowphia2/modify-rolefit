# P0 至 P4 实现折中审查

　　审查依据为项目 `PLAN.md`、现有提取数据、Modelica 网络、运行入口、MATLAB 导出脚本、比较器及截至 2026-10-08 的运行产物。审查使用 `compromise-reviewer` 规则。下列严重度针对若将当前结果称为相应阶段已验收时的影响；已明确标为待完成的事项仍需向使用结果的人披露。

## 已取得的证据

　　P0 的 `topology.json` 记录 21 个子系统 XML、540 个块、120 个逐相电气网络、77 个目标设备；`electrical.issues` 为空。`components.json` 和 `controls.json` 保留原始表达式、SID 与来源哈希。冻结的 `Components.mo` SHA-256 为 `456bea7aec4dab50ac0d7252dab4f69ba57ebec90dd31cfe0ce6240da603115c`。P1 元件的十三个 OMC 仿真及其 CSV、日志和数值摘要位于 `build/components/`、`reports/component_validation.json`，全部通过。

　　当前 `final_v2` 快照已完成 B0 20 秒、F0 20 秒、L5/L10/L20 各 11 秒运行。每个 `build/network_*_final_v2/run.json` 均记录冻结组件与其他输入文件的哈希、求解器日志、结果行数和轨迹哈希；`results/*_final_v2/` 保存对应标准化 CSV 与元数据，完整性检查已通过。B0/F0 标准化轨迹在事件重名时间戳保留最后一行，并在元数据中标记右连续选择。`build/reports/network_B0_0.02_full_final_v2_kcl_energy.json` 在同一冻结源码的 0.02 秒完整输出中，记录 120 个网络最大 KCL 残差约 $1.0\times10^{-11}$ A、相对源能量平衡残差约 $4.0\times10^{-5}$。该局部诊断不能替代 20 秒全时域残差或跨工具对照。

　　F0 原始 CSV 的末行记录三相实际开断时刻分别为 A 相 10.70510006085761 秒、B 相 10.70160001989266 秒、C 相 10.70720008544254 秒，三相触点最终均为打开状态。10.7 秒是开断命令时刻，不能写作三个触点共同开断的物理时刻。

　　P4 已提供 `matlab/export_reference.m`、`matlab/export_effective_parameters.m` 和 `scripts/compare_reference.py`。比较器六项合成数据测试覆盖阈值记录、元数据拒绝及阶跃开关参数核对。`data/reference/` 尚无 MATLAB/SPS 生成的轨迹或有效参数产物。`final_v2` 的 L/F0 标准化轨迹现包含与参考端同名的阶跃、故障支路电流列；接口齐备仍不能代替真实跨工具对照。

## 影响验收的缺口

| 严重度 | 事项及证据 | 影响范围 | 向用户披露 | 是否建议拒绝当前阶段验收 |
|---|---|---|---|---|
| high | `run_case.py` 仅允许 B0、F0、L5、L10、L20；`cases.json` 将 B1 标为 `steady_state_pending`。`Network.mo` 没有周期稳态运行点求解或三相电流、电容电压、控制状态的协调初始化。L 系列仍以 `source_startup_candidate` 启动。 | P3 的双初始化模式及 P4 的正式负荷阶跃同步对照未完成。 | 是 | 拒绝 P3 稳态与 P4 阶跃验收 |
| high | `final_v2` 五场景已运行到计划终点，但全时域逐相 KCL/KVL、功率与能量残差及无扰动慢变量漂移尚未完成分析。现有 KCL/能量报告仅覆盖 B0 起始 0.02 秒。 | P3 的数值完成已证实，物理一致性和稳定性验收仍缺证据。 | 是 | 暂不接受 P3 物理一致性验收 |
| high | `data/reference/` 无 `signals.csv`、`native.mat` 和 MATLAB/SPS 运行元数据。`export_reference.m` 和 `export_effective_parameters.m` 尚未在兼容 MATLAB 环境执行。 | P0 的有效库默认值与源初态仍有空缺；P4 跨工具验收完全未发生。 | 是 | 拒绝 P4 参考轨迹与一致性验收 |
| high | 候选 `results/*/metadata.json` 将初始化标记为 `source_startup_candidate`，MATLAB 导出预设为 `source_startup`；`compare_reference.py` 对不相同的初始化标签严格拒绝。源 SPS 隐含电路初态及控制器未接线 Sum 输入数值行为尚未验证。 | 即使取得参考文件，也须先核实启动状态才能开展同口径比较。比较器严格拒绝是合适的证据门槛。 | 是 | 拒绝现阶段跨工具比较结果 |
| medium | `export_reference.m` 在模型副本中插入三相 V-I 测量块，并在线性重采样后导出故障/阶跃电流。脚本尚未在 MATLAB 执行，也尚未核实插入测量块前后原电路波形与事件时间一致。 | 参考轨迹的测量侵入性及事件附近误差未量化。 | 是 | 暂不接受参考导出产物为基准 |
| medium | 首轮候选阈值仍为 `thresholds_candidate.json`，比较器即使读到冻结文件也只输出人工复核状态；参考采样精度检查、瞬时故障电流阈值及扰动后 30 秒慢衰减场景尚无产物。 | P4 场景覆盖与后续 P5 自动判定未完成。 | 是 | 拒绝“误差阈值已通过”表述 |
| medium | `final_v2` 的 `elapsed_wall_s` 仅覆盖一次 `omc` 子进程调用，包含编译与仿真，不含后续 Python CSV 校验和标准化导出；尚未按 P6 对编译、初始化、积分、结果写入分项计时，也未在固定配置下重复至少三次。 | 当前耗时不能作为完整流程或 P6 性能报告，也不能外推百节点成本。 | 是 | 拒绝 P6 性能验收 |

　　上述缺口有一部分已在 `reports/network.md` 与 `reports/reference_protocol.md` 主动标注，因此未认定为隐瞒。风险在于将五场景的仿真终点和有限值检查扩展表述为 P3 物理一致性、P4 跨工具一致性或 P6 性能验收。当前可陈述的结论是：整网已按提取拓扑生成，并在冻结源码上完成五个场景的指定时长数值运行；源模型等价性、故障回归精度及稳态阶跃仍待验证。

## 具体接口与后续核查

　　L/F0 支路电流列缺失已修复，`final_v2` 产物中保留同名列。阶跃开关配置也已对齐：`cases.json` 固定初态开路、Ron=0.001 Ω、Rs=1 MΩ、Cs=`inf`；`generate_network.py` 在新增负荷电阻前串联相应开态或闭态等效电阻，`export_reference.m` 对 SPS Three-Phase Breaker 显式设置相同掩码值，`compare_reference.py` 逐项核对两端元数据。其运行时等价性仍需 MATLAB/SPS 实际轨迹检验。故障元件经[MathWorks 三相故障文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/threephasefault.html)及[单相断路器文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/breaker.html)核查，已修复每相 snubber 和共同中性点，并改为 100 微秒检查触点电流下一次过零后逐相开断。十三个元件电路包含非平衡直流、三相错相交流和命令时零电流边界；各相开断后停止该相采样。`final_v2` 的 `run.json` 现保存 `Components.mo` 哈希，消除了旧轨迹与新源码混淆。SPS 的离散 Tustin 内核与实际过零判定仍需跨工具核验。

　　后续验收还需覆盖五场景全时域逐相 KCL/KVL 与功率平衡残差、故障实际逐相开断时刻、故障中和恢复后的阶段指标、无扰动慢变量漂移及多步长数值敏感性。源参考环境到位后，应先完成有效参数导出和源端正向功率、相序、初态探针，再决定是否把候选初始化标签升级为可比较的已核实模式。
