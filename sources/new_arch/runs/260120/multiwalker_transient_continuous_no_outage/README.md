# MultiWalker 无 Outage 连续暂态环境运行配置

## 核心特性

- **无 Outage 扰动**：仅 Weight 扰动
- **分阶段 Weight 课程学习**：
  - Small Weight (20M-25M): 0.1~1.0
  - Large Weight (25M-30M): 1.0~3.0
- **30 组评估参数网格**：0.1~3.0（等步长分布）
- **无 Outage Observation**：35 维（不含 outage one-hot）
- **默认 terrain_roughness=0.2**

## 课程学习策略

- **阶段 1 (0-20M)**：无扰动
- **阶段 2 (20M-25M)**：Small Weight 扰动 (0.1~1.0)
- **阶段 3 (25M-30M)**：Large Weight 扰动 (1.0~3.0)

## 使用方法

### 1. 训练模式（默认）

```bash
# 使用运行脚本
./run.sh

# 或直接运行
uv run python config.py mode=train
```

### 2. 评估模式

```bash
# 使用运行脚本
./run.sh -m eval

# 或直接运行
uv run python config.py mode=eval checkpoint.path=/path/to/checkpoint
```

### 3. 渲染模式

```bash
# 使用运行脚本
./run.sh -m render

# 或直接运行
uv run python config.py mode=render checkpoint.path=/path/to/checkpoint
```

### 4. 覆盖配置参数

```bash
# 修改奖励模式
uv run python config.py env_cfg.reward_mode=pettingzoo_original

# 启用 baseline 兼容观测
uv run python config.py env_cfg.baseline_compatible_obs=true

# 修改地形起伏
uv run python config.py env_cfg.terrain_roughness=0.5
```

## 配置说明

### 训练配置

- **总步数**：30M 步
- **Playbook**：分阶段 Weight 课程学习
- **观测维度**：35 维（不含 outage one-hot）
- **地形起伏**：0.2（默认）

### 评估配置

- **参数网格**：30 组 Weight (0.1~3.0)
- **评估线程数**：30
- **评估回合数**：30
- **Episode 长度**：2000 步（双窗口扰动）
- **扰动窗口**：
  - 窗口 1：200-700 步
  - 窗口 2：1200-1700 步

### Metrics 分组

- **small**：ranks 0-9（Weight 0.1~1.0）
- **large**：ranks 10-29（Weight 1.0~3.0）

## 消融实验配置

支持三种奖励模式消融实验：

1. **pettingzoo_original + baseline_compatible_obs=True**
   ```bash
   uv run python config.py env_cfg.reward_mode=pettingzoo_original env_cfg.baseline_compatible_obs=true
   ```

2. **pettingzoo_original + baseline_compatible_obs=False**
   ```bash
   uv run python config.py env_cfg.reward_mode=pettingzoo_original env_cfg.baseline_compatible_obs=false
   ```

3. **phase_reward + baseline_compatible_obs=False**（默认）
   ```bash
   uv run python config.py env_cfg.reward_mode=phase_reward env_cfg.baseline_compatible_obs=false
   ```

## 文件结构

```
multiwalker_transient_continuous_no_outage/
├── config.py          # Hydra 运行配置
├── run.sh             # 运行脚本
└── README.md          # 本文档
```

## 注意事项

1. **无 Outage 特性**：此环境完全不包含 Outage 扰动，仅支持 Weight 扰动
2. **观测维度**：默认 35 维（不含 outage one-hot），可通过 `baseline_compatible_obs=true` 切换为 31 维
3. **评估分组**：Metrics 按 Weight 值分为 small (0.1~1.0) 和 large (1.0~3.0) 两组
