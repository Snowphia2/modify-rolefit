# sweep_250723_mappo 实验配置

## 概述

基于 sweep 配置生成的实验配置，显式设置与默认值不同的关键参数。配置特点：

- **环境类型**: `raw` (scenario="raw"，使用 custom 环境，启用 use_angle_reward)
- **终止奖励**: `terminate_reward=-10` (而非默认的 -100)
- **最大周期**: `max_cycles=1000` (而非默认的 500)
- **地形长度**: `terrain_length=600` (而非默认的 200)
- **折扣因子**: `gamma=0.999` (而非默认的 0.99)
- **PPO Epoch**: `ppo_epoch=5` (而非默认的 10)
- **Actor Mini Batch**: `actor_num_mini_batch=2` (而非默认的 1)
- **学习率**: `lr=0.0001` (而非默认的 0.0005)
- **Metrics**: 使用默认的 4 个 Metrics
  - `package_angle`: 包裹角度统计
  - `delta_angle`: 角度变化量统计
  - `package_x`: 包裹前进距离统计
  - `episode_termination`: Episode 终止步数统计
- **无 Playbooks**: 不注入任何事件，纯标准训练

## 配置参数对比

### 环境配置（显式设置的参数）

| 参数 | 本实验值 | 默认值 | 说明 |
|------|---------|--------|------|
| `scenario` | `"raw"` | `"default"` | 使用 raw 场景 |
| `terminate_reward` | `-10.0` | `-100.0` | 终止时的奖励惩罚更轻 |
| `max_cycles` | `1000` | `500` | 最大步数翻倍 |
| `terrain_length` | `600` | `200` | 地形长度增加 |
| `use_angle_reward` | `True` | `False` | 启用角度奖励 |
| `reward_factor` | `0.5` | `None` | 奖励因子 |

### 环境配置（使用默认值的参数）

以下参数使用默认值，无需显式设置：

- `n_walkers`: 3
- `position_noise`: 1e-3
- `angle_noise`: 1e-3
- `forward_reward`: 1.0
- `fall_reward`: -10.0
- `shared_reward`: True
- `terminate_on_fall`: True
- `remove_on_fall`: False
- `talk`: False
- `disturbs`: 所有扰动都禁用（默认值）

### 算法配置（显式设置的参数）

| 参数 | 本实验值 | 默认值 | 说明 |
|------|---------|--------|------|
| `gamma` | `0.999` | `0.99` | 折扣因子，更关注长期奖励 |
| `ppo_epoch` | `5` | `10` | PPO 更新轮数减少 |
| `actor_num_mini_batch` | `2` | `1` | Actor 的 mini-batch 数量增加 |
| `lr` | `0.0001` | `0.0005` | 学习率降低 |

### 算法配置（使用默认值的参数）

以下参数使用默认值，无需显式设置：

- `share_param`: True (MAPPO 默认)
- `fixed_order`: True (MAPPO 默认)
- `critic_epoch`: 5
- `clip_param`: 0.2
- `critic_num_mini_batch`: 1
- `entropy_coef`: 0.01
- `value_loss_coef`: 1
- `use_max_grad_norm`: True
- `max_grad_norm`: 10.0
- `use_gae`: True
- `gae_lambda`: 0.95
- `use_huber_loss`: True
- `use_policy_active_masks`: True
- `huber_delta`: 10.0
- `action_aggregation`: "prod"

## 使用方法

### 命令行运行

```bash
# 训练模式
cd sources/demo_experiment/experiments/sweep_250723_mappo
uv run python Entrypoint.py --mode train

# 评估模式
uv run python Entrypoint.py --mode eval

# 渲染模式
uv run python Entrypoint.py --mode render
```

### Python 代码调用

```python
from sources.demo_experiment.experiments.sweep_250723_mappo import Entrypoint

entrypoint = Entrypoint()

# 训练
entrypoint.train()

# 评估
entrypoint.eval()

# 渲染
entrypoint.render()
```

## 配置设计原则

### 只显式设置与默认值不同的参数

本配置遵循"最小化显式配置"原则：

1. **只设置关键差异**：仅显式设置与默认值不同的参数
2. **保持代码简洁**：避免重复设置默认值，提高可读性
3. **易于维护**：当默认值改变时，只需更新显式设置的参数

### 配置对比示例

```python
# ❌ 坏品味：重复设置所有参数
class BadConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        self.n_walkers = 3  # 默认值，无需设置
        self.position_noise = 1e-3  # 默认值，无需设置
        self.terminate_reward = -10.0  # 需要设置（与默认值不同）
        # ... 更多默认值

# ✅ 好品味：只设置关键差异
class GoodConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        self.terminate_reward = -10.0  # 只设置与默认值不同的参数
        self.max_cycles = 1000
        # ... 其他关键差异
```

## 注意事项

- `scenario="raw"` 会使用 custom 环境，并根据 `use_angle_reward` 选择对应的环境类
- `terminate_reward=-10` 相比默认的 `-100` 会让终止惩罚更轻
- `max_cycles=1000` 会让每个 episode 的最大步数翻倍
- `gamma=0.999` 相比默认的 `0.99` 会让模型更关注长期奖励
- `ppo_epoch=5` 相比默认的 `10` 会减少每次更新的轮数
- `actor_num_mini_batch=2` 相比默认的 `1` 会增加 mini-batch 数量
- `lr=0.0001` 相比默认的 `0.0005` 会降低学习率，训练更稳定但可能更慢

## 相关文档

- MMARL 框架核心概述: `.cursor/rules/mmarl-core.mdc`
- MMARL 组件详解: `.cursor/rules/mmarl-components.mdc`
- MMARL 设计模式: `.cursor/rules/mmarl-patterns.mdc`
- MMARL 使用指南: `.cursor/rules/mmarl-usage.mdc`
