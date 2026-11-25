# Overcooked Transient 实验配置

支持订单激增事件和课程学习的 Overcooked 环境。

## 概述

本配置实现了完整的课程学习机制，通过逐步引入订单激增事件来训练智能体适应动态环境。

## 课程学习阶段

总训练步数：**2M 步**

| 阶段 | 步数范围 | 事件强度 | 说明 |
|------|----------|----------|------|
| **Stage 1** | 0 - 500k | 无扰动 | 基础训练，学习基本协作技能 |
| **Stage 2** | 500k - 1M | 轻度 | 1-2 个 bonus order，奖励倍数 2.0x |
| **Stage 3** | 1M - 1.5M | 中度 | 2-3 个 bonus order，奖励倍数 2.0x |
| **Stage 4** | 1.5M - 2M | 重度 | 3 个 bonus order，奖励倍数 3.0x |

### 扰动控制参数

- **min_trigger_step**: 50（episode 中最早触发步数，episode 共 400 步）
- **disturbance_duration**: 100（扰动持续 100 步，确保在 episode 结束前恢复）
- **trigger_prob**: 0.004（每步触发概率，1000 步内约 1-2 次）

## 超参数配置

继承 baseline 的优化超参数：

- **num_env_steps**: 2M（从 40M 降低）
- **lr**: 0.0005（从 0.001 降低）
- **critic_lr**: 0.0002（从 0.0005 降低）
- **actor_num_mini_batch**: 4（从 1 增加）
- **max_grad_norm**: 0.5（从 10.0 收紧）
- **ppo_epoch**: 5（从 10 减少）
- **use_linear_lr_decay**: True（启用学习率衰减）

## 使用方法

### 训练

```bash
cd sources/new_arch/runs/260114/overcooked_transient
uv run python config.py mode=train
```

### 评估

```bash
uv run python config.py mode=eval checkpoint.from_experiment=<experiment_name>
```

### 渲染

```bash
uv run python config.py mode=render checkpoint.from_experiment=<experiment_name>
```

## 命令行覆盖示例

```bash
# 修改地图布局
uv run python config.py env_cfg.layout_name=asymmetric_advantages

# 修改训练步数
uv run python config.py train_algo_cfg.train.num_env_steps=3000000

# 修改 Wandb 项目名
uv run python config.py wandb.project=my_project

# 修改课程学习阶段（需要修改 exp_config.py 中的 playbook_specs）
```

## 预期性能

- **Stage 1 (0-500k)**: 应达到 300+ reward（与 baseline 相当）
- **Stage 2-4**: 能处理订单激增，最终性能应超过 baseline（更强泛化能力）

## 技术细节

### 订单激增实现

- 动态修改 MDP 的 `start_bonus_orders` 和 `order_bonus`
- 通过 `OrderSurgeEvent` 实现订单配置的修改和恢复
- 订单修改在 reset 时生效（MDP 状态在 reset 时重新创建）

### 课程学习机制

- 基于全局步数（`estimated_global_step`）进行阶段切换
- 基于 episode 步数控制扰动触发时机
- 随机触发概率避免固定模式，增加训练多样性

## 参考

- Baseline 配置：`sources/new_arch/runs/260114/overcooked_baseline_fixed/`
- MAPDN Transient 实现：`packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/`
