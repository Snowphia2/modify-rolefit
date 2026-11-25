# MultiWalker 暂态环境运行配置

## 快速开始

### 训练模式（默认）

```bash
cd /root/proj/2507-multiwalker-harl
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config
```

### 评估模式

```bash
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config mode=eval \
    checkpoint.from_experiment=multiwalker_transient
```

### 渲染模式

```bash
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config mode=render \
    checkpoint.from_experiment=multiwalker_transient
```

## 命令行参数覆盖

### 环境配置

```bash
# 修改 walker 数量
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    env_cfg.n_walkers=4

# 修改最大周期数
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    env_cfg.max_cycles=1000

# 修改地形长度
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    env_cfg.terrain_length=800
```

### 算法配置

```bash
# 修改 gamma
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    train_algo_cfg.algo.gamma=0.999

# 修改学习率
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    train_algo_cfg.algo.learning_rate=0.0001
```

### Wandb 配置

```bash
# 修改项目名
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    wandb.project=my_project

# 修改组名
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    wandb.group=experiment_1

# 禁用 Wandb
uv run -m sources.new_arch.runs.260102.multiwalker_transient.config \
    wandb.enabled=false
```

## 环境特性

本配置使用 `MultiWalkerTransientEnv`，提供以下特性：

1. **扩展观测空间**（38 维 for 3 walkers）：
   - `package_weight_normalized`：归一化重量
   - `outage_status`：N 维 one-hot（N = n_walkers）
   - `package_angle_velocity_norm`：归一化角速度
   - `package_angle_acceleration_norm`：归一化角加速度
   - `system_phase_encoded`：系统阶段编码（0/1/2）

2. **暂态判定器**：
   - 基于震荡衰减和三阶导数稳定性
   - 适应地形坡度，不依赖角度绝对值

3. **事件系统**（可通过 Playbook 配置）：
   - `PackageWeightChangeEvent`：包裹重量变化
   - `WalkerOutageEvent`：Walker outage（降额运行）

4. **Metric 系统**：
   - 默认 Metrics（package_angle, delta_angle, package_x, episode_termination）
   - `TransientPhaseMetric`：暂态阶段判定

## 默认配置

- **环境**：
  - `n_walkers`: 3
  - `max_cycles`: 500
  - `terrain_length`: 600
  - `scenario`: "default"

- **算法**：
  - `gamma`: 0.99
  - `share_param`: True
  - `fixed_order`: True

- **Wandb**：
  - `project`: "mmarl-transient"
  - `group`: "multiwalker"
  - `tags`: ["transient", "multiwalker"]

## 结果目录

运行结果会保存在：
```
sources/new_arch/results/260102/{timestamp}/{mode}/
```

包含：
- `customized_env_snapshot/`：定制环境快照
- `config_snapshot.py`：配置快照
- `result/`：实验结果

## 注意事项

1. 确保已安装所有依赖：`uv sync`
2. 首次运行会创建快照，确保实验可复现
3. 观测空间维度会根据 `n_walkers` 自动调整：`35 + n_walkers`

