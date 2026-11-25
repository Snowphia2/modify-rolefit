# RoleFit 的 MAPDN Case33 实验流程

原论文的电网实验运行在 MAPDN 的 33 母线配电网。6 个智能体分别在本地观测下控制各自的光伏逆变器无功出力，潮流求解得到母线电压，目标是维持在 0.95–1.05 p.u.。现有 Fast-OM 实验使用 VSG 的惯量和阻尼作为动作，属于后续平台探索。 [MAPDN 电网动力学](../../packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py) · [Fast-OM 实验索引](../../notes-2609/README.md)

## 训练与环境工况

先准备三套 MAPPO 检查点。三份归档配置的 `share_param` 都为 `true`，运行时每个模式加载一套 actor 权重，由 6 个智能体各自输入观测执行。

| 策略 | 训练来源 | 默认组合评估的工况窗口 |
| --- | --- | --- |
| `balanced` | 原始 MAPPO 调压策略 | `[0,40)`，自然负荷和光伏变化 |
| `redistribution` | [从基线在负荷上升场景续训](../../sources/new_arch/runs/260716/mapdn_case33_load_rise_resume/train_1m.py) | `[40,140)`，负荷增量 0.4–0.6 |
| `stabilization` | [从负荷上升策略在复合场景续训](../../sources/new_arch/runs/260718/mapdn_case33_agent0_agent4_action_gain_resume/train_1m.py) | `[140,240)`，负荷增量 0.6–0.8，agent 0 与 4 的动作放大 |

三套策略加载路径、工况参数和评估窗口定义在 rollout 中。历史代码把复合工况写成了 `outage`，实际动作乘数是 `1 - outage_reduction`。默认 `-2.8` 对应 3.8 倍，moderate 配置中的 `-2.0` 对应 3 倍。这两个智能体仍执行动作。 [组合工况与检查点](mapdn_llm_stage_switched_rollout.py) · [动作缩放实现](../../packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py) · [moderate 配置](../../sources/new_arch/runs/260725/mapdn_case33_compare_moderate/config.py)

## 冻结评估中的闭环

1. **每步控制。** 回合从 `balanced` 开始。当前模式的 MAPPO actor 根据各自观测生成确定性的无功控制动作。环境根据 Playbook 注入扰动、推进潮流并返回新观测。各模式在回合开始时初始化自己的推理状态。
2. **角色识别。** 到达指定推理步时，第一条 LLM 请求批量读取 6 个逆变器所在母线的编号、电压、相对 1.0 p.u. 的偏差及合规情况，输出常规、支撑、问题三个标签。默认 rollout 的推理步是 60、110、160、210，moderate 批量配置使用 60、100、140、180、220。 [批量角色提示词](../../packages/HARL/harl/envs/mapdn_llm/mapdn_llm_manager.py)
3. **模式选择。** 第二条 LLM 请求读取角色分布、受控节点电压和 P/Q、全网电压与越限统计，以及最近最多 20 个控制步的全网趋势，建议一个全队模式。邻居摘要和控制提示当前是空字段，真实扰动窗口只用于施加扰动和阶段表对照。 [模式选择提示词](../../packages/HARL/harl/envs/mapdn_llm/stage/manager.py)
4. **策略切换。** `StageController` 比较建议模式与当前模式，并检查距离上次切换是否达到最短驻留步数。接受后全队使用同一模式的 actor，动作仍按各自观测计算。驻留参数可配置，当前入口默认值是 0。 [闭环执行](mapdn_llm_stage_switched_rollout.py)

论文把三类角色描述为主要贡献、补偿贡献和贡献受限。旧版 MAPDN 第一层主要依据电压快照，角色标签进入第二层提示词，冻结 actor 直接接收环境观测。当前证据能说明角色标签如何参与模式决策。若要验证角色的功能语义，还需从实际动作、无功响应和相邻节点电压的变化中检查谁在提供支撑。 [论文稿](../../paper-plan/AAAI_2027_Role.pdf)

## 对照与复现

| 入口 | 用途 |
| --- | --- |
| [角色 rollout](mapdn_llm_role_rollout.py) | 跟踪角色识别 |
| [完整 rollout](mapdn_llm_stage_switched_rollout.py) | 跟踪角色、建议模式、确认模式和切换步 |
| [批量比较](mapdn_llm_stage_switched_compare_runner.py) | 对比静态 MAPPO/HAPPO/HASAC、按真实工况边界切换、纯规则、LLM 和两项消融 |
| [规则比较](mapdn_heuristic_stage_switched_compare.py) | 实时按全网越限母线数切换，0、1、多个分别对应三种模式 |
| [共识 rollout](mapdn_llm_consensus_stage_switched_rollout.py) | 各节点从本地电压独立提出模式，汇总投票选出一个全队模式 |
| [电压诊断](mapdn_visual_diagnostics.py) | 导出母线、设备和电压诊断记录 |

批量比较会记录回报、存活步数、切换次数、LLM 调用和电压统计。全网每步均合规的覆盖率，以及回合达到 60%、65%、70% 覆盖率的比例，是该比较脚本明确计算的指标。引用论文表格时应核对相应运行的成功判据和汇总方式。 [比较指标与时序明细](mapdn_llm_stage_switched_compare.py)

按 [脚本索引](../README.md) 设置本仓库源码路径后，可用纯规则入口复现一次不依赖 LLM 的比较。正式 LLM 比较使用上表的批量入口或 moderate 配置。

```bash
uv run --no-sync python -m scripts.mapdn.mapdn_heuristic_stage_switched_compare \
  --episodes 1 --output-dir outputs-2609/mapdn_case33_heuristic_check
```
