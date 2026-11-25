# MultiWalker 环境

MultiWalker 是当前最完整的参考环境，Event/Playbook/Metric 全量实现，且包含时序指标与相位分析能力。

## 关键路径

- Interface：`packages/MMARL/mmarl/framework/envs/multiwalker/harl/`
- MMARL Hook 环境：`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py`
- 配置：`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/config.py`

## 已实现 Events

位置：`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/events/`

- FrictionChangeEvent
- SpeedChangeEvent
- PackageMassChangeEvent
- WalkerParalyzeEvent

## 已实现 Playbooks

位置：`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/playbooks/`

- friction_test_playbook
- speed_test_playbook
- package_mass_test_playbook
- walker_paralyze_playbook
- combined_stress_test_playbook
- uphill_playbook

## 已实现 Metrics（片段）

位置：`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/`

- 角度/变化类：package_angle_metric / delta_angle_metric / delta_delta_angle_metric
- 进度类：package_progress_metric
- Episode 类：episode_termination_metric / early_stop_metric
- TimeSeries：package_angle_ts_metric / package_angular_velocity_ts_metric / phase_ts_metric

## 相关内部文档

- `packages/MMARL/mmarl/framework/envs/multiwalker/docs/斜坡地形评估实现_260121.md`
  - 包含斜坡地形 playbook、时序指标扩展、rank 分组统计等实现细节。

## 推荐使用方式

- 通过 `customized_envs/` 定义实验配置。
- 通过 `playbook_specs` 编排测试场景。
- 通过 `metric_cfgs` 选择时序或 episode 指标。
