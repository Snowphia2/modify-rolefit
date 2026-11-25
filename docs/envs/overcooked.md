# Overcooked 环境

Overcooked 用于厨房协作任务，包含动态布局与配方扰动。

## 关键路径

- Interface：`packages/MMARL/mmarl/framework/envs/overcooked/harl/`
- MMARL Hook 环境：`packages/MMARL/mmarl/framework/envs/overcooked/mmarl/mmarl_overcooked_env.py`
- 配置：`packages/MMARL/mmarl/framework/envs/overcooked/mmarl/config.py`

## 已实现 Events

位置：`packages/MMARL/mmarl/framework/envs/overcooked/mmarl/events/`

- LayoutChangeEvent
- RecipeChangeEvent
- IngredientSpeedEvent

## 已实现 Playbooks

位置：`packages/MMARL/mmarl/framework/envs/overcooked/mmarl/playbooks/`

- standard_playbook
- dynamic_layout_playbook
- pressure_test_playbook

## 已实现 Metrics

位置：`packages/MMARL/mmarl/framework/envs/overcooked/mmarl/metrics/`

- soup_delivery_metric
- coordination_metric
- pot_utilization_metric
- event_count_metric

## 推荐使用方式

- 通过 playbook 组合布局与配方变化，构造高压协作场景。
- 评估关注协调度与出餐效率。
