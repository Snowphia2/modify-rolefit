# SUMO 暂态/稳态自适应实验

## 概述

将暂态/稳态自适应框架应用于 SUMO 交通控制环境，实现基于路网最大等待时间的动态阶段判定和奖励调整。

## 核心特性

- **基础奖励**: 使用 SUMO 内置的 `pressure` 奖励（最大压力控制原理）
- **暂态整形**: 叠加计算出的整形奖励 ($R = R_{pressure} + w \cdot R_{stage}$)
- **核心状态**: 路网的最大等待时间 ($T_{max}$)
- **时间粒度**: `delta_time = 30s`（允许探测器使用 `window_size=10`，约 5 分钟历史）

## 配置参数

### 环境配置

- `reward_fn`: "pressure"（强制使用）
- `delta_time`: 30（强制设置）
- `transient_detector_config`: SUMO 专用的暂态判定器配置
- `transient_reward_config`: SUMO 专用的奖励整形器配置
- `transient_reward_enabled`: True（是否启用暂态奖励叠加）
- `extended_obs_enabled`: True（是否扩展观测空间）

### 暂态判定器配置

- `window_size`: 10（对应 5 分钟历史）
- `delta_steady`: 5.0 s/step（等待时间变化率阈值）
- `delta_collapse`: 30.0 s/step（等待时间快速上升阈值）
- `jerk_threshold`: 2.0 s/step²（加速度变化率阈值）
- `safe_range`: (0.0, 300.0) s（等待时间安全范围）

### 奖励整形器配置

- **稳态期**: 重点惩罚等待时间的方差，追求平稳
- **暂态期**: 重点奖励等待时间下降趋势（队列消散）
- **崩溃期**: 强惩罚，促使智能体学习避免崩溃

## 使用方法

### 创建运行配置

在 `sources/new_arch/runs/YYMMDD/{助记词}/` 目录下创建 `config.py`：

```python
from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.sumo_transient import SumoTransientEnv, SumoTransientConfig
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(SumoTransientConfig):
    """
    本次运行配置：覆盖默认参数
    
    可通过 Hydra 命令行覆盖任何字段：
    - mode=train/eval/render
    - env_cfg.net_file="packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml"
    - env_cfg.num_seconds=5000
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """
    mode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    SumoTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
```

### 命令行运行

```bash
# 训练模式
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config

# 评估模式
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config mode=eval

# 渲染模式
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config mode=render
```

### 命令行参数覆盖

```bash
# 覆盖环境配置
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config \
    env_cfg.net_file="packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml" \
    env_cfg.num_seconds=5000

# 覆盖算法配置
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config \
    algo_cfg.algo.gamma=0.99 \
    algo_cfg.algo.learning_rate=0.0001

# 覆盖 Wandb 配置
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config \
    wandb.project=my_project \
    wandb.group=experiment_1

# 禁用暂态奖励（仅使用基础 pressure 奖励）
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config \
    env_cfg.transient_reward_enabled=false

# 禁用观测扩展
uv run -m sources.new_arch.runs.YYMMDD.{助记词}.config \
    env_cfg.extended_obs_enabled=false
```

## 验证计划

运行一个简短的训练回合（debug 模式）以确保：

1. SUMO 仿真以 `step_length=30s` 启动
2. Agent 能够接收到非零的 `pressure` 奖励
3. `R_stage` 正在正确计算（通过日志/打印检查）
4. Observation 维度正确扩展（原始维度 + 3）

## 文件结构

```text
packages/MMARL_custom/mmarl_custom/customized_envs/sumo_transient/
├── __init__.py          # SumoTransientEnv 类定义
├── exp_config.py        # 配置类 (Detector/Reward 参数)
├── entrypoint.py        # 入口点
├── README.md            # 本文档
└── overrides/
    ├── __init__.py      # OverrideConfig 配置
    └── interface.py     # SumoTransientInterface (核心逻辑)
```

## 设计原则

- **消除特殊情况**: 统一管理历史队列和阶段判定，避免分散的 if/else
- **类型安全**: 使用 dataclass 配置，完整的类型注解
- **解耦设计**: 直接从 `root_env.sumo` 获取数据，不依赖 `infos`
- **零侵入**: 通过 Override 机制扩展，不修改框架代码
