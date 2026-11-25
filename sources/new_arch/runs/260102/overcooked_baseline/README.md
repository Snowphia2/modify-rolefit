# Overcooked Baseline 运行配置

Overcooked 环境的基准训练配置。

## 快速开始

### 训练

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config
```

### 评估

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config mode=eval \
    checkpoint.from_experiment=overcooked_baseline
```

### 渲染

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config mode=render \
    checkpoint.from_experiment=overcooked_baseline
```

## 配置参数

### 环境配置

- `layout_name`: 地图布局名称（默认: `cramped_room`）
  - 可选值: `cramped_room`, `asymmetric_advantages`, `coordination_ring`, `forced_coordination`, `counter_circuit`, `inverse_marshmallow_experiment`
- `horizon`: Episode 最大步数（默认: `400`）
- `max_cycles`: 最大周期数（默认: `400`，与 horizon 保持一致）

### 算法配置

- `algo.gamma`: 折扣因子（默认: `0.99`）
- `algo.share_param`: 是否共享参数（默认: `True`）
- `algo.fixed_order`: 是否固定顺序（默认: `True`）

### Wandb 配置

- `wandb.project`: 项目名称（默认: `mmarl-overcooked`）
- `wandb.group`: 实验组（默认: `baseline`）
- `wandb.tags`: 标签（默认: `["overcooked", "baseline"]`）

## 命令行覆盖示例

### 修改地图布局

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config \
    env_cfg.layout_name=asymmetric_advantages
```

### 修改 Episode 长度

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config \
    env_cfg.horizon=500 \
    env_cfg.max_cycles=500
```

### 修改算法参数

```bash
# 训练模式（使用 train_algo_cfg）
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config \
    train_algo_cfg.algo.gamma=0.95 \
    train_algo_cfg.algo.learning_rate=0.0001

# 评估模式（使用 eval_algo_cfg）
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config mode=eval \
    eval_algo_cfg.algo.gamma=0.95
```

### 修改 Wandb 配置

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config \
    wandb.project=my_project \
    wandb.group=experiment_1 \
    wandb.tags=["overcooked", "test"]
```

### 组合覆盖

```bash
uv run -m sources.new_arch.runs.260102.overcooked_baseline.config \
    mode=train \
    env_cfg.layout_name=asymmetric_advantages \
    env_cfg.horizon=500 \
    env_cfg.max_cycles=500 \
    train_algo_cfg.algo.gamma=0.99 \
    wandb.project=my_project
```

## 可用地图布局

Overcooked 环境支持以下地图布局：

1. **cramped_room** - 紧凑房间（默认）
2. **asymmetric_advantages** - 非对称优势
3. **coordination_ring** - 协作环
4. **forced_coordination** - 强制协作
5. **counter_circuit** - 柜台电路
6. **inverse_marshmallow_experiment** - 反向棉花糖实验

## 注意事项

1. Overcooked 环境固定为 2 个智能体
2. 动作空间为离散（6 个动作：上下左右、interact、stay）
3. 奖励是协作式的，所有智能体共享奖励
4. Episode 终止条件：达到 `horizon` 步数或完成所有订单

## 相关文件

- 定制环境: `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_baseline/`
- 环境配置: `packages/MMARL/mmarl/framework/envs/overcooked/mmarl/config.py`
- 运行配置: `sources/new_arch/runs/260102/overcooked_baseline/config.py`

