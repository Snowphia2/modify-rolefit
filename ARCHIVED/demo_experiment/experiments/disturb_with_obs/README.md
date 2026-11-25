# 扰动观测实验 (disturb_with_obs)

## 实验概述

测试智能体在观测到环境扰动（摩擦力、包裹质量）情况下的表现。

### 核心特性

1. **自定义环境类**：通过 Override 机制注入自定义 `MultiWalkerEnv`，在 observation 中增加：
   - 地面摩擦力：`terrain[0].fixtures[0].friction`
   - 包裹质量：`package.mass`
   - Observation 维度：原始 24 维 + 2 维（摩擦力 + 质量）= 26 维

2. **训练策略**：渐进式随机扰动
   - **阶段 1（step 0-500）**：无扰动阶段，让模型学习基本行走技能
   - **阶段 2（step 500-1000）**：随机扰动阶段，每个 step 都有概率触发扰动
     - 摩擦力变化概率：5%（默认）
     - 包裹质量变化概率：5%（默认）
     - 摩擦力范围：1.5 ~ 3.5（原始值 2.5）
     - 包裹质量范围：0.5 ~ 1.5（原始值约 1.0）

3. **评估策略**：参数网格测试
   - 摩擦力：[1.5, 2.0, 2.5, 3.0, 3.5]（5 个值）
   - 包裹质量：[0.5, 0.75, 1.0, 1.25, 1.5]（5 个值）
   - 总组合数：5 × 5 = 25 个参数组合
   - 在 step 50 时触发一次性扰动（给模型稳定后再测试）

## 配置说明

### 环境配置

| 参数 | 训练配置 | 评估配置 | 说明 |
|------|---------|---------|------|
| `scenario` | `"custom"` | `"custom"` | 使用自定义环境（通过 Override） |
| `max_cycles` | 1000 | 1000 | 显式设置（默认 500） |
| `n_walkers` | 3 | 3 | 默认值 |
| `playbook_specs` | `RandomDisturbance` | - | 训练时随机扰动 |
| `eval_playbook_specs` | - | `DisturbanceGrid` | 评估时参数网格 |
| `metric_cfgs` | 默认 | EpisodeSuccess + DisturbancePerformance | 评估时记录详细数据 |

### 算法配置

- **算法**：MAPPO
- **学习率**：0.0005（默认值）
- **折扣因子**：0.99（默认值）
- **PPO 更新轮数**：10（默认值）

### 训练配置

- **并行环境数**：20
- **总步数**：10,000,000
- **最大周期数**：1000

### 评估配置

- **并行环境数**：25（覆盖 25 个参数组合）
- **评估 episodes**：25（每个参数组合测试 1 次）

## 使用方法

### 训练

```bash
# 基础用法
uv run -m sources.demo_experiment.experiments.disturb_with_obs.train

# 指定实验名
uv run -m sources.demo_experiment.experiments.disturb_with_obs.train --exp-name my_train
```

### 评估

```bash
# 基础用法（使用配置文件中的 checkpoint）
uv run -m sources.demo_experiment.experiments.disturb_with_obs.eval

# 命令行覆盖 checkpoint
uv run -m sources.demo_experiment.experiments.disturb_with_obs.eval --checkpoint /path/to/models
uv run -m sources.demo_experiment.experiments.disturb_with_obs.eval --from-experiment disturb_with_obs --seed 1

# 指定实验名
uv run -m sources.demo_experiment.experiments.disturb_with_obs.eval --exp-name my_eval
```

## 文件结构

```
disturb_with_obs/
├── __init__.py                    # 包初始化
├── config_class/
│   ├── __init__.py
│   └── exp_config.py              # 环境/算法/实验配置 + Override
├── train.py                       # 训练入口点
├── eval.py                        # 评估入口点
├── overrides/
│   ├── __init__.py                # Override 配置导出
│   ├── mw_obs_disturbance.py      # 自定义环境类（增加 observation）
│   ├── custom_interface.py        # 自定义 Interface（注入环境类）
│   ├── random_disturbance_playbook.py      # 训练用：随机扰动
│   ├── disturbance_grid_playbook.py        # 评估用：参数网格测试
│   ├── parameter_grid.py          # 参数网格工具
│   ├── episode_success_metric.py  # Episode 成功 Metric
│   ├── disturbance_performance_metric.py   # 扰动性能 Metric
│   └── disturbance_reward_summary.py      # 扰动-奖励报告
└── README.md                      # 本文档
```

## 技术细节

### Override 机制

实验通过 Override 机制注入自定义环境类：

1. **自定义环境类**（`mw_obs_disturbance.py`）：
   - 继承自 `multiwalker_custom.MultiWalkerEnv` 和 `BipedalWalker`
   - 在 `get_observation()` 中增加摩擦力和质量信息

2. **自定义 Interface**（`custom_interface.py`）：
   - 使用 `@override_candidate(MultiWalkerEnvInterface)` 装饰器
   - 在 `_create_environments()` 中通过 `env_override` 注入自定义环境类

3. **Override 配置**（`overrides/__init__.py`）：
   - `DisturbWithObsOverrideConfig` 注册 Interface override
   - 在 `train.py` 和 `eval.py` 中启用

### 随机扰动策略

训练时使用渐进式随机扰动：

- **实现方式**：在 `RandomDisturbancePlaybook.after_step()` 中实时随机决策
- **触发条件**：`current_step >= warm_up_steps` 且 `random() < prob`
- **好品味**：消除预先计划，每个 step 实时随机决策，可配置的概率阈值

### 参数网格测试

评估时使用参数网格：

- **实现方式**：`DisturbanceGridPlaybook` 根据 `env_rank` 动态设置扰动参数
- **参数映射**：`ParameterGrid.get_params_by_rank()` 实现 rank → (friction, mass) 映射
- **触发时机**：在 `before_step()` 中检查 `current_step == trigger_step`

## 配置对比表

### 训练配置 vs 评估配置

| 配置项 | 训练 | 评估 |
|--------|------|------|
| **环境** | `DisturbWithObsTrainEnvConfig` | `DisturbWithObsEvalEnvConfig` |
| **Playbook** | `RandomDisturbancePlaybook` | `DisturbanceGridPlaybook` |
| **Metrics** | 默认 metrics | EpisodeSuccess + DisturbancePerformance |
| **Summaries** | 无 | DisturbanceRewardSummary |
| **并行环境数** | 20 | 25 |
| **Episodes** | N/A | 25 |

### 默认值对比

| 参数 | 默认值 | 本实验设置 | 说明 |
|------|--------|-----------|------|
| `max_cycles` | 500 | 1000 | 显式设置 |
| `n_walkers` | 3 | 3 | 使用默认值 |
| `scenario` | `"default"` | `"custom"` | 使用自定义环境 |
| `gamma` | 0.99 | 0.99 | 使用默认值 |
| `ppo_epoch` | 10 | 10 | 使用默认值 |

## 预期结果

### 训练阶段

- 前 500 步：模型学习基本行走技能，无扰动
- 后 500 步：模型适应随机扰动，学习鲁棒性策略

### 评估阶段

- 记录每个参数组合（摩擦力 × 质量）下的：
  - Episode success rate
  - Average reward
  - 是否有 walker fall
- 生成扰动参数与 reward 的关联报告

## 注意事项

1. **Override 机制**：必须在 `train.py` 和 `eval.py` 中显式启用 `DisturbWithObsOverrideConfig`
2. **Observation 维度**：自定义环境类的 observation 维度为 26 维（原始 24 + 2）
3. **参数网格**：评估时使用 25 个并行环境，确保覆盖所有参数组合
4. **Checkpoint 路径**：评估时默认从训练实验名 `disturb_with_obs` 自动查找 checkpoint

## 参考

- MMARL 框架核心概述: `.cursor/rules/mmarl-core.mdc`
- MMARL 组件详解: `.cursor/rules/mmarl-components.mdc`
- MMARL 设计模式: `.cursor/rules/mmarl-patterns.mdc`
- MMARL 使用指南: `.cursor/rules/mmarl-usage.mdc`
