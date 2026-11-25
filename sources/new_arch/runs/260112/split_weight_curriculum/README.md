# MultiWalker 分阶段 Weight 课程学习运行配置

分阶段 Weight 课程学习实验，将 Weight 扰动分为 Small 和 Large 两个阶段。

## 课程学习策略

- **阶段 1 (0-20M)**：无扰动，基础训练
- **阶段 2 (20M-25M)**：Small Weight 扰动 (0.2~1.0)
- **阶段 3 (25M-30M)**：Large Weight 扰动 (1.0~2.0)
- **阶段 4 (30M-40M)**：Outage 扰动（固定 80%）

## 快速开始

### 训练

```bash
uv run -m sources.new_arch.runs.260112.split_weight_curriculum.config
```

### 评估

```bash
uv run -m sources.new_arch.runs.260112.split_weight_curriculum.config mode=eval \
    checkpoint.from_experiment=split_weight_curriculum
```

### 渲染

```bash
uv run -m sources.new_arch.runs.260112.split_weight_curriculum.config mode=render \
    checkpoint.from_experiment=split_weight_curriculum
```

## 配置参数

### 环境配置

- `env_cfg.reward_mode`: 奖励模式（默认: `phase_reward`）
- `env_cfg.baseline_compatible_obs`: 是否使用原始观测维度（默认: `False`）

### 课程学习参数

每个阶段的权重范围在 `SplitWeightEnvConfig` 中定义：

- **Small Weight 阶段** (20M-25M):
  - `weight_min=0.2`
  - `weight_max=1.0`
  
- **Large Weight 阶段** (25M-30M):
  - `weight_min=1.0`
  - `weight_max=2.0`

- **Outage 阶段** (30M-40M):
  - `outage_reduction=0.8` (80% 降频)

### 扰动控制参数

- `min_trigger_step=200`: 扰动最早触发步数
- `disturbance_duration=300`: 每次扰动持续时间（步数）
- `trigger_prob=0.004`: 每步触发概率（1000 步内约 1-2 次）

## 命令行覆盖示例

### 修改奖励模式

```bash
uv run -m sources.new_arch.runs.260112.split_weight_curriculum.config \
    env_cfg.reward_mode=pettingzoo_original
```

### 修改训练步数

```bash
uv run -m sources.new_arch.runs.260112.split_weight_curriculum.config \
    train_algo_cfg.train.num_env_steps=50000000
```

### 修改 Wandb 配置

```bash
uv run -m sources.new_arch.runs.260112.split_weight_curriculum.config \
    wandb.project=my_project \
    wandb.group=split_weight_exp \
    wandb.tags=["multiwalker", "curriculum", "split_weight"]
```

## 设计说明

本配置使用 `SplitWeightRunConfig`，它基于 `ContinuousRunConfig` 但使用 `SplitWeightEnvConfig`。

`SplitWeightEnvConfig` 的关键特性：
- 继承自 `ContinuousEnvConfig`
- 覆盖 `playbook_specs` 以定义分阶段的 Weight 课程学习
- 每个 `ContinuousStageParams` 可以指定自己的 `weight_min` 和 `weight_max`
- 如果阶段未指定权重范围，则使用全局默认值

## 相关文件

- 环境配置: `packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/exp_config.py`
- Playbook 实现: `packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/overrides/continuous_curriculum_playbook.py`
- 运行配置: `sources/new_arch/runs/260112/split_weight_curriculum/config.py`
