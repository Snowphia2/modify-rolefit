# RoleFit 交通与电网实验索引

交通实验已在非对称真实路网 Ingolstadt7 和 Ingolstadt21 上跑通训练与冻结评价。电网实验已在 Fast-OM 的 IEEE118 环境跑通连续惯量和阻尼控制。这里记录现有设置、结果与复现入口。RoleFit 的角色识别、模式推理和策略切换留待后续接入。

## SUMO 非对称真实路网

- **场景。** Ingolstadt7 用于小规模基线，Ingolstadt21 包含 21 个受控路口，可用于检查异构拓扑、入口积压和多位置扰动。现有训练与评价使用一小时需求窗口，每 10 秒决策一次。 [拓扑和数据来源](261028-environment-topologies-and-provenance.md) · [控制器 ID](261029-ingolstadt21-controller-ids.md) · [训练和视频](261028-ingolstadt21-training-and-video.md)
- **基线。** Ingolstadt7 在 100800 环境步后的同一评价种子下，每路口平均排队为 MAPPO 0.7992 辆、IPPO 0.5790 辆。Ingolstadt21 的冻结 IPPO 在三个仿真种子上较原配时减少全网平均停车 39.88%，完成量增加 0.40%，终点待入网从 48 增至约 226 辆。三个仿真种子用于评价已有策略，统计只覆盖这次训练产物。 [7 路口基线](261023-ingolstadt7-baseline-results.md) · [21 路口冻结评价](261029-ingolstadt21-frozen-evaluation-results.md) · [J16 积压诊断](261029-ingolstadt21-congestion-diagnosis-and-reward-v2.md)
- **扰动与延迟。** 已实现加车、限速、车道关闭及同时或错时组合。72 回合比较了原 IPPO、旧值加规则、FIM-ODE 加规则、ODEFormer 加规则。两种预测补偿的收益随工况变化，30 个模型扰动回合中有 29 个的 J16 动作序列与同种子无扰动回合一致。全 21 路口的 LLM 实验完成过一轮决策调用，尚缺多回合冻结对照。 [扰动配置](261104-ingolstadt21-independent-disturbances.md) · [72 回合结果](261104-ingolstadt21-disturbance-study.md) · [LLM 调用记录](261104-llm-all-intersections-first-trial.md)

## Fast-OM 连续电网控制

- **场景。** `packages/fast-om` 提供 IEEE39（10 台 VSG）和 IEEE118（54 台 VSG）配置。当前主要验证场景为 IEEE118，控制量为连续惯量 M 和阻尼 D。已有实验使用 Python 电气后端与 Fast-OM 自带训练接口。 [环境和首次运行](261028-fast-om-first-run.md) · [配置、观测与动作接口](261101-fast-om-interfaces-and-io.md)
- **训练。** MAPPO-STAB 完成 64 联合步的短验证。IPPO-local 使用每台设备 8 维本地观测和独立 actor、critic，已有 128 联合步训练与 32 步续训验证，也有轻负荷脉冲工况的 100800 联合步训练检查点。TD-MPC2 的初步检查点来自 100 步采样、每台设备一次更新。 [IPPO 训练记录](261101-fast-om-ippo-training.md) · [TD-MPC2 短验证](261104-tdmpc2-ieee118-first-trial.md)
- **故障评价。** 已对 IEEE118 的 118 个故障位置比较固定 M/D、冻结 IPPO 和冻结 TD-MPC2，并在薄弱位置用 0.05 秒间隔细化临界切除时间（CCT）。部分位置故障容忍时间提高，部分降低。这个实验可用来定位控制器的空间差异，整体收益仍需更充分训练和评价。 [TD-MPC2 与固定参数](261116-ieee118-tdmpc2-cct-scan.md) · [IPPO 三方对比](261116-ippo-cct-comparison.md)

## 复现入口

训练、冻结评价和分析脚本见 [脚本索引](../script-2609/README.md)，其中给出了从本仓库加载源码并复用共享依赖的命令。现有检查点、图表和轨迹见 [输出索引](../outputs-2609/README.md)。MultiWalker 的逐智能体切换脚本及早期对照另有保留，方便核对论文原有实验。
