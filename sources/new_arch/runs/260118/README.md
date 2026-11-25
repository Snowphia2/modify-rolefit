# SUMO Multi-Scale 实验批量训练

本目录包含 SUMO Multi-Scale 实验的所有配置和批量训练脚本。

## 实验列表

### 主实验（扩展观测 + 暂态奖励）
- **sumo_2x2**: 2x2 Grid (4 个交通信号灯节点)
- **sumo_3x3**: 3x3 Grid (9 个交通信号灯节点)
- **sumo_4x4**: 4x4 Grid (16 个交通信号灯节点)

### Baseline（原始观测 + 原始奖励）
- **sumo_2x2_baseline**: 2x2 Grid baseline
- **sumo_3x3_baseline**: 3x3 Grid baseline
- **sumo_4x4_baseline**: 4x4 Grid baseline

## 快速开始

### 1. 验证配置

```bash
# 验证主实验配置
uv run python test_multi_scale.py

# 验证 baseline 配置
uv run python test_baseline.py
```

### 2. 启动所有实验

```bash
# 启动 6 个实验（在 tmux 会话中并行运行）
./run.sh start
```

### 3. 监控实验

```bash
# 查看所有实验状态
./run.sh status

# 查看特定实验日志
tail -f logs/sumo_2x2.log
tail -f logs/sumo_2x2_baseline.log

# 连接到 tmux 会话
tmux attach -t sumo_multi_scale_sumo_2x2

# 查看所有 tmux 会话
tmux ls
```

### 4. 停止实验

```bash
# 停止所有实验
./run.sh stop
```

## 单独运行实验

如果只想运行特定实验：

```bash
# 主实验
uv run python sumo_2x2/config.py
uv run python sumo_3x3/config.py
uv run python sumo_4x4/config.py

# Baseline
uv run python sumo_2x2_baseline/config.py
uv run python sumo_3x3_baseline/config.py
uv run python sumo_4x4_baseline/config.py
```

## 目录结构

```
260118/
├── run.sh                    # tmux 批量训练脚本
├── test_multi_scale.py       # 主实验配置验证
├── test_baseline.py          # Baseline 配置验证
├── README.md                 # 本文件
│
├── sumo_2x2/                 # 主实验：2x2 Grid
│   └── config.py
├── sumo_3x3/                 # 主实验：3x3 Grid
│   └── config.py
├── sumo_4x4/                 # 主实验：4x4 Grid
│   └── config.py
│
├── sumo_2x2_baseline/        # Baseline：2x2 Grid
│   └── config.py
├── sumo_3x3_baseline/        # Baseline：3x3 Grid
│   └── config.py
├── sumo_4x4_baseline/        # Baseline：4x4 Grid
│   └── config.py
│
└── logs/                     # 训练日志（自动创建）
    ├── sumo_2x2.log
    ├── sumo_3x3.log
    ├── sumo_4x4.log
    ├── sumo_2x2_baseline.log
    ├── sumo_3x3_baseline.log
    └── sumo_4x4_baseline.log
```

## Tmux 使用技巧

### 基本命令

```bash
# 列出所有会话
tmux ls

# 连接到会话
tmux attach -t sumo_multi_scale_sumo_2x2

# 在会话中：
#   Ctrl+B, D - 分离会话（实验继续运行）
#   Ctrl+C    - 停止当前实验

# 直接关闭会话
tmux kill-session -t sumo_multi_scale_sumo_2x2
```

### 查看多个日志

```bash
# 方式 1: 使用 tail（推荐）
tail -f logs/sumo_2x2.log logs/sumo_2x2_baseline.log

# 方式 2: 使用 tmux 分屏
tmux new -s monitor
# 在 tmux 中：
#   Ctrl+B, %  - 垂直分屏
#   Ctrl+B, "  - 水平分屏
#   Ctrl+B, 方向键 - 切换窗格
```

## 实验对比

| 特性 | 主实验 | Baseline |
|-----|--------|----------|
| 场景规模 | 2x2 / 3x3 / 4x4 | 2x2 / 3x3 / 4x4 |
| 课程学习 | ✓ (Surge + LaneClose) | ✓ (相同) |
| 扩展观测 | ✓ (等待时间、导数、阶段) | ✗ (原始观测) |
| 暂态奖励 | ✓ (自适应奖励整形) | ✗ (原始 pressure) |
| 算法 | MAPPO | MAPPO |
| 训练步数 | 2M | 2M |
| Wandb Group | baseline | baseline |

## 配置参数说明

### 主实验配置

```python
env_cfg: SumoMultiScaleEnvConfig = field(
    default_factory=lambda: SumoMultiScaleEnvConfig(
        scale=SumoSceneScale.SMALL_2x2,  # 或 MEDIUM_3x3, LARGE_4x4
        extended_obs_enabled=True,        # 扩展观测
        transient_reward_enabled=True,    # 暂态奖励
    )
)
```

### Baseline 配置

```python
env_cfg: SumoMultiScaleEnvConfig = field(
    default_factory=lambda: SumoMultiScaleEnvConfig(
        scale=SumoSceneScale.SMALL_2x2,  # 或 MEDIUM_3x3, LARGE_4x4
        extended_obs_enabled=False,       # 关闭扩展观测
        transient_reward_enabled=False,   # 关闭暂态奖励
    )
)
```

## Wandb 监控

所有实验都会上传到 Wandb：

- **Project**: `mmarl-sumo-multi-scale`
- **Group**: `baseline` (主实验和 baseline 都在这个组)
- **Tags**: 
  - 主实验: `["multi-scale", "2x2"/"3x3"/"4x4", "sumo"]`
  - Baseline: `["baseline", "2x2"/"3x3"/"4x4", "sumo"]`

在 Wandb 中可以通过 tags 过滤对比主实验和 baseline。

## 常见问题

### Q: 如何只运行主实验？

A: 编辑 `run.sh`，注释掉 baseline 相关的行，或者单独运行：

```bash
uv run python sumo_2x2/config.py &
uv run python sumo_3x3/config.py &
uv run python sumo_4x4/config.py &
```

### Q: 如何修改训练步数？

A: 在配置文件中修改：

```python
train_algo_cfg: SumoMultiScaleTrainAlgoConfig = field(
    default_factory=lambda: SumoMultiScaleTrainAlgoConfig(
        train=TrainConfig(num_env_steps=2_000_000)  # 修改这里
    )
)
```

### Q: 如何在不同场景之间切换？

A: 通过命令行参数：

```bash
uv run python sumo_4x4/config.py env_cfg.scale=SMALL_2x2
```

### Q: tmux 会话断开后如何恢复？

A: 使用 `tmux attach`:

```bash
tmux attach -t sumo_multi_scale_sumo_2x2
```

如果不记得会话名称，使用 `./run.sh status` 查看。

## 相关文档

- [SUMO Multi-Scale CustomizedEnv README](../../../packages/MMARL_custom/mmarl_custom/customized_envs/sumo_multi_scale/README.md)
- [实现总结](../../../.ai/260118/0118-sumo-multi-scale-implementation.md)
- [Baseline 实现总结](../../../.ai/260118/0118-sumo-baseline-implementation.md)
