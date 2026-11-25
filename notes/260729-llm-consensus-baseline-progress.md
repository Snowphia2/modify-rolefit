# LLM 共识策略切换基线工作记录

日期：2026-07-29

## 目标

为 MultiWalker、SUMO、MAPDN 增加独立 agent 提案、多数投票和全局策略切换基线。每个 agent 只提出 baseline、single 或 double。稳定用 baseline，轻微不稳用 single，严重或多点风险用 double。

## MultiWalker

新增 walker 独立共识组件和 rollout。每个 walker 并发提案，确定性多数投票，记录 proposal、票数、原始响应和控制器结果。共识结果已经接入 mw_compare_moderate 配置，并按主表相同口径输出 S@500、S@600、S@700、S@800 以及 A<5@500、A<5@600、A<5@700、A<5@800。

标准 LLM stage controller 已改为有效建议立即切换；min_stage_hold_steps 为 0 时不阻止切换。

## SUMO

新增 SUMO 独立路口提案组件和共识 rollout。每个信号节点基于本地相位、车道密度和排队状态提案，随后多数投票。SUMO compare 配置新增 enable_consensus_scheduler 和 consensus_llm_model。

当前问题：已运行的 SUMO 共识 trace 在 70、120、170 等固定触发步失败。根因已定位为 stage 解析正则被写成退格字符，而不是正则词边界，导致合法 stage 也会解析失败。需要确认该正则修复已正确落盘后重新运行。rollout 已有单轮失败时保持当前策略的保护逻辑。

## MAPDN

新增 MAPDN 独立 sgen 区域提案组件和共识 rollout。每个区域基于母线 vm_pu、电压偏差和越限状态提案，随后多数投票。MAPDN compare 配置新增同名共识开关。

已处理直接按文件路径启动时 scripts 模块无法导入的问题：共识 rollout 会加入仓库根路径，配置子进程使用 REPO_ROOT 作为工作目录。

## 验证

新增文件已执行 uv run ruff check --fix、uv run ty check 和关键无网络冒烟测试。完整线上 rollout 仍依赖 OPENAI_API_KEY、对应环境和 checkpoint。
