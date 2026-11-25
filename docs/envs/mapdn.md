# MAPDN 环境

MAPDN 主要用于电力调度/电压控制类场景，包含丰富的 episode 级指标。

## 关键路径

- Interface：`packages/MMARL/mmarl/framework/envs/mapdn/harl/`
- MMARL Hook 环境：`packages/MMARL/mmarl/framework/envs/mapdn/mmarl/mmarl_mapdn_env.py`
- 配置：`packages/MMARL/mmarl/framework/envs/mapdn/mmarl/config.py`

## 已实现 Events

位置：`packages/MMARL/mmarl/framework/envs/mapdn/mmarl/events/`

- LoadChangeEvent
- LoadAddEvent
- LoadMultiplyEvent
- AgentOutageEvent

## 已实现 Metrics（片段）

位置：`packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/`

- 电压偏差：voltage_deviation_metric / episode_voltage_deviation_metric
- 线路与损耗：line_loading_metric / episode_line_loss_metric / episode_q_loss_metric
- Episode 级：episode_reward_metric / episode_termination_metric / early_stop_metric

## 相关内部文档

- `packages/MMARL/mmarl/framework/envs/mapdn/docs/metrics_implementation.md`
  - 记录 MAPDN episode-level metrics 的实现细节。

## 推荐使用方式

- 评估优先采用 episode 级指标。
- 结合 playbook 编排扰动场景。
