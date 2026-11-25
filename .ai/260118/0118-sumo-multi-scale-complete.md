# SUMO Multi-Scale CustomizedEnv 完整文档

**日期**: 2026-01-18  
**版本**: 1.0  
**作者**: MMARL Framework Team

## 📋 目录

- [概述](#概述)
- [核心设计理念](#核心设计理念)
- [架构设计](#架构设计)
- [配置系统](#配置系统)
- [场景配置注册表](#场景配置注册表)
- [课程学习策略](#课程学习策略)
- [Baseline 配置](#baseline-配置)
- [批量训练脚本](#批量训练脚本)
- [使用指南](#使用指南)
- [扩展新场景](#扩展新场景)
- [技术细节](#技术细节)
- [常见问题](#常见问题)

---

## 概述

`SumoMultiScaleEnv` 是一个支持多场景规模的 SUMO 交通信号控制 CustomizedEnv，通过统一的实现支持 2x2、3x3、4x4 三种网格场景，避免了代码重复，实现了场景参数的自动适配。

### 核心特性

1. **统一的 CustomizedEnv**：三个场景共享同一套实现，避免代码重复
2. **参数自动适配**：场景文件、扰动强度、lane_id 根据规模自动调整
3. **灵活切换**：支持配置文件和命令行参数动态切换场景
4. **易于扩展**：添加新场景只需在注册表添加配置
5. **Baseline 支持**：通过配置开关实现 baseline（关闭扩展观测和暂态奖励）
6. **批量训练**：tmux 脚本支持 6 个实验并行运行

### 场景规模对比

| 场景 | 节点数 | 场景文件 | Surge 范围 | Lane 数量 | 课程阶段数 |
|-----|-------|---------|-----------|----------|----------|
| **2x2** | 4 | 2x2grid | 10-30 辆 | 4 | 6 (2 Surge + 4 LaneClose) |
| **3x3** | 9 | 3x3grid | 20-60 辆 | 9 | 11 (2 Surge + 9 LaneClose) |
| **4x4** | 16 | RESCO/grid4x4 | 40-120 辆 | 4 | 6 (2 Surge + 4 LaneClose) |

---

## 核心设计理念

### 1. 消除特殊情况

> "好代码就是不需要例外的代码。" —— Linus Torvalds

通过 `SumoSceneScale` 枚举和 `SCALE_REGISTRY` 注册表，所有场景使用统一的代码路径，边界情况自然融入常规逻辑。

```python
# 统一的配置类
@dataclass
class SumoMultiScaleEnvConfig(SumoEnvConfig):
    scale: SumoSceneScale = SumoSceneScale.LARGE_4x4
    
    def __post_init__(self):
        # 根据 scale 自动设置所有参数
        scale_cfg = SCALE_REGISTRY[self.scale]
        self.net_file = scale_cfg.net_file
        self.route_file = scale_cfg.route_file
        # ... 自动构建 Playbook
```

### 2. 配置即代码

使用 dataclass 而非 dict，提供完整的类型注解和 IDE 支持：

```python
@dataclass
class ScaleSpecificConfig:
    net_file: str
    route_file: str
    num_agents: int
    lane_ids: list[str]
    surge_min: int
    surge_max: int
```

### 3. 开闭原则

通过配置开关扩展功能，无需修改框架代码：

```python
# Baseline 通过配置开关实现
env_cfg: SumoMultiScaleEnvConfig = field(
    default_factory=lambda: SumoMultiScaleEnvConfig(
        scale=SumoSceneScale.SMALL_2x2,
        extended_obs_enabled=False,      # 关闭扩展观测
        transient_reward_enabled=False,  # 关闭暂态奖励
    )
)
```

---

## 架构设计

### 类层次结构

```
HydraRunConfig (Hydra 配置基类)
    ↓
SumoMultiScaleConfig
    ├── mode: RunMode
    ├── env_cfg: SumoMultiScaleEnvConfig
    ├── train_algo_cfg: SumoMultiScaleTrainAlgoConfig
    ├── eval_algo_cfg: SumoMultiScaleEvalAlgoConfig
    └── wandb: WandbConfig
        ↓ to_experiment()
ExperimentConfig
    ├── env_cfg: SumoMultiScaleEnvConfig
    ├── env_id: EnvId.SUMO
    └── algo_id: AlgoId.MAPPO
```

### 配置流转

```mermaid
graph TD
    A[Hydra 命令行参数] --> B[RunConfig]
    B --> C[SumoMultiScaleEnv.run]
    C --> D[SnapshotManager]
    D --> E[Entrypoint.run]
    E --> F[ExperimentConfig]
    F --> G[BaseInterfaceFactory]
    G --> H[SumoTransientInterface]
    H --> I[MMARLMultiWalkerEnv]
```

### 场景配置注册表

```python
SCALE_REGISTRY: dict[SumoSceneScale, ScaleSpecificConfig] = {
    SumoSceneScale.SMALL_2x2: ScaleSpecificConfig(...),
    SumoSceneScale.MEDIUM_3x3: ScaleSpecificConfig(...),
    SumoSceneScale.LARGE_4x4: ScaleSpecificConfig(...),
}
```

---

## 配置系统

### SumoMultiScaleEnvConfig

核心环境配置类，继承自 `SumoEnvConfig`：

```python
@dataclass
class SumoMultiScaleEnvConfig(SumoEnvConfig):
    """SUMO Multi-Scale 环境配置"""
    
    # 场景规模（关键参数）
    scale: SumoSceneScale = SumoSceneScale.LARGE_4x4
    
    # 扩展功能开关
    extended_obs_enabled: bool = True
    transient_reward_enabled: bool = True
    
    # 暂态框架配置
    transient_detector_config: TransientDetectorConfig = ...
    transient_reward_config: PhaseAdaptiveRewardConfig = ...
    
    # Playbook 配置（自动构建）
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)
    
    def __post_init__(self):
        """根据 scale 自动设置所有参数"""
        scale_cfg = SCALE_REGISTRY[self.scale]
        self.net_file = scale_cfg.net_file
        self.route_file = scale_cfg.route_file
        self.playbook_specs = self._build_curriculum_playbook(scale_cfg)
        # ...
```

### 配置开关机制

两个布尔开关控制扩展功能：

```python
# 主实验配置
extended_obs_enabled: bool = True   # 扩展观测空间
transient_reward_enabled: bool = True  # 暂态奖励整形

# Baseline 配置
extended_obs_enabled: bool = False  # 使用原始观测
transient_reward_enabled: bool = False  # 使用原始 reward
```

这些开关通过 `to_harl_env_args()` 传递到 `SumoTransientInterface`：

```python
def to_harl_env_args(self) -> dict[str, Any]:
    env_args = super().to_harl_env_args()
    env_args["_mmarl_transient"] = {
        "reward_enabled": self.transient_reward_enabled,
        "extended_obs_enabled": self.extended_obs_enabled,
        "detector_config": self.transient_detector_config.to_dict(),
        "reward_config": self.transient_reward_config.to_dict(),
    }
    return env_args
```

---

## 场景配置注册表

### SumoSceneScale 枚举

```python
class SumoSceneScale(Enum):
    """SUMO 场景规模枚举"""
    SMALL_2x2 = "2x2"   # 4 节点
    MEDIUM_3x3 = "3x3"  # 9 节点
    LARGE_4x4 = "4x4"  # 16 节点
```

### ScaleSpecificConfig

场景特定配置的数据类：

```python
@dataclass
class ScaleSpecificConfig:
    """场景特定配置"""
    
    net_file: str              # SUMO 路网文件路径
    route_file: str             # SUMO 路由文件路径
    num_agents: int             # 智能体（交通信号灯）数量
    lane_ids: list[str]         # 可用于 LaneClose 事件的车道 ID 列表
    surge_min: int              # 该规模下合适的最小 surge 车辆数
    surge_max: int              # 该规模下合适的最大 surge 车辆数
```

### SCALE_REGISTRY 示例

```python
SCALE_REGISTRY: dict[SumoSceneScale, ScaleSpecificConfig] = {
    SumoSceneScale.SMALL_2x2: ScaleSpecificConfig(
        net_file="packages/SUMO/sumo_rl/nets/2x2grid/2x2.net.xml",
        route_file="packages/SUMO/sumo_rl/nets/2x2grid/2x2.rou.xml",
        num_agents=4,
        lane_ids=["h12_0", "v12_0", "h21_0", "v21_0"],
        surge_min=10,
        surge_max=30,
    ),
    # ... 其他场景
}
```

### Lane ID 命名规则

不同场景使用不同的 lane 命名规则：

#### 2x2 Grid
- **格式**: `{h|v}{row}{col}_{lane_idx}`
- **示例**: `h12_0`, `v12_0`（h=水平，v=垂直）

#### 3x3 Grid
- **格式**: `{junction_id}{E|W|N|S}i_{lane_idx}`
- **示例**: `0Ei_0`, `4Si_0`（E/W/N/S=方向，i=incoming）

#### 4x4 Grid
- **格式**: `{from_junction}{to_junction}_{lane_idx}`
- **示例**: `A0B0_1`, `A2B2_1`

---

## 课程学习策略

### 统一的 2M 步课程学习

所有场景使用统一的课程学习策略，但扰动强度根据场景规模自动调整：

```
阶段 1 (0-600k):      无扰动 - 稳态学习
阶段 2 (600k-950k):   Small Surge - 较小流量激增
阶段 3 (950k-1.3M):   Large Surge - 较大流量激增
阶段 4+ (1.3M-2M):    LaneClose 轮换 - 根据 lane_ids 数量动态分配
```

### 动态 Playbook 构建

`_build_curriculum_playbook()` 方法根据场景规模动态生成课程阶段：

```python
def _build_curriculum_playbook(
    self, scale_cfg: ScaleSpecificConfig
) -> list[PlaybookSpec]:
    """构建课程学习 Playbook"""
    
    stages = []
    
    # 阶段 1: 无扰动
    stages.append(SumoStageParams(
        start_step=0,
        end_step=600_000,
        event_type=SumoEventType.NONE,
    ))
    
    # 阶段 2: Small Surge
    stages.append(SumoStageParams(
        start_step=600_000,
        end_step=950_000,
        event_type=SumoEventType.TRAFFIC_SURGE,
        surge_num_vehicles_min=scale_cfg.surge_min,
        surge_num_vehicles_max=int(scale_cfg.surge_min * 1.5),
    ))
    
    # 阶段 3: Large Surge
    stages.append(SumoStageParams(
        start_step=950_000,
        end_step=1_300_000,
        event_type=SumoEventType.TRAFFIC_SURGE,
        surge_num_vehicles_min=int(scale_cfg.surge_min * 1.5),
        surge_num_vehicles_max=scale_cfg.surge_max,
    ))
    
    # 阶段 4+: LaneClose 轮换
    num_lanes = len(scale_cfg.lane_ids)
    lane_stage_duration = (2_000_000 - 1_300_000) // num_lanes
    
    for i, lane_id in enumerate(scale_cfg.lane_ids):
        start = 1_300_000 + i * lane_stage_duration
        end = 1_300_000 + (i + 1) * lane_stage_duration
        stages.append(SumoStageParams(
            start_step=start,
            end_step=end,
            event_type=SumoEventType.LANE_CLOSE,
            lane_id=lane_id,
        ))
    
    return [PlaybookSpec(
        name="sumo_curriculum",
        params=SumoCurriculumParams(stages=stages),
    )]
```

### 评估配置

使用 Grid Playbook 进行全参数网格测试：

```python
def _build_eval_playbook(
    self, scale_cfg: ScaleSpecificConfig
) -> list[PlaybookSpec]:
    """构建评估 Playbook"""
    
    # Surge 强度：5 个等级
    surge_levels = [
        scale_cfg.surge_min + i * (scale_cfg.surge_max - scale_cfg.surge_min) // 4
        for i in range(5)
    ]
    
    # LaneClose：所有可用 lane
    lane_ids = scale_cfg.lane_ids
    
    return [PlaybookSpec(
        name="sumo_grid",
        params=SumoGridParams(
            surge_levels=surge_levels,
            lane_ids=lane_ids,
            windows=[
                DisturbanceWindow(start=200, end=700),
                DisturbanceWindow(start=1200, end=1700),
            ],
        ),
    )]
```

---

## Baseline 配置

### 设计理念

Baseline 使用相同的场景和课程学习 Playbook，但关闭扩展功能，确保公平对比：

| 特性 | 主实验 | Baseline |
|-----|--------|----------|
| 场景规模 | 2x2 / 3x3 / 4x4 | 2x2 / 3x3 / 4x4 (相同) |
| 课程学习 | ✓ (Surge + LaneClose) | ✓ (相同) |
| 扩展观测 | ✓ (等待时间、导数、阶段) | ✗ (原始观测) |
| 暂态奖励 | ✓ (自适应奖励整形) | ✗ (原始 pressure) |
| 算法 | MAPPO | MAPPO (相同) |
| 训练步数 | 2M | 2M (相同) |

### Baseline 配置示例

```python
@dataclass
class RunConfig(SumoMultiScaleConfig):
    mode: RunMode = RunMode.TRAIN
    
    # Baseline 配置：关闭扩展功能
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(
            scale=SumoSceneScale.SMALL_2x2,
            extended_obs_enabled=False,      # 关闭扩展观测
            transient_reward_enabled=False,  # 关闭暂态奖励
        )
    )
    
    # Wandb 标记为 baseline
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-multi-scale",
            group="baseline",
            tags=["baseline", "2x2", "sumo"],
        )
    )
```

### 为什么保留课程学习？

Baseline 保留课程学习 Playbook 的原因：

1. **对照组设计**：主实验和 baseline 面对相同的环境挑战
2. **真实性**：评估增强功能在复杂场景（有扰动）下的效果
3. **公平性**：两组实验的难度相同，只有方法不同

---

## 批量训练脚本

### run.sh 功能

`run.sh` 是一个 bash 脚本，使用 tmux 管理 6 个并行训练实验：

```bash
#!/bin/bash
# SUMO Multi-Scale 批量训练脚本
# 使用 tmux 分会话运行 6 个实验（主实验 3 个 + baseline 3 个）

# 实验列表
declare -a EXPERIMENTS=(
    "sumo_2x2:Main Experiment - 2x2 Grid (4 nodes)"
    "sumo_3x3:Main Experiment - 3x3 Grid (9 nodes)"
    "sumo_4x4:Main Experiment - 4x4 Grid (16 nodes)"
    "sumo_2x2_baseline:Baseline - 2x2 Grid (4 nodes)"
    "sumo_3x3_baseline:Baseline - 3x3 Grid (9 nodes)"
    "sumo_4x4_baseline:Baseline - 4x4 Grid (16 nodes)"
)
```

### 使用方式

```bash
# 启动所有实验
./run.sh start

# 查看实验状态
./run.sh status

# 停止所有实验
./run.sh stop

# 查看帮助
./run.sh help
```

### Tmux 会话管理

每个实验运行在独立的 tmux 会话中：

```bash
# 查看所有会话
tmux ls

# 连接到会话
tmux attach -t sumo_multi_scale_sumo_2x2

# 在会话中：
#   Ctrl+B, D - 分离会话（实验继续运行）
#   Ctrl+C    - 停止当前实验

# 关闭会话
tmux kill-session -t sumo_multi_scale_sumo_2x2
```

### 日志管理

所有日志输出到 `logs/<exp_name>.log`：

```bash
# 查看日志
tail -f logs/sumo_2x2.log
tail -f logs/sumo_2x2_baseline.log

# 同时查看多个日志
tail -f logs/sumo_2x2.log logs/sumo_2x2_baseline.log
```

---

## 使用指南

### 方式 1: 使用预配置的运行脚本

```bash
# 主实验
uv run python sources/new_arch/runs/260118/sumo_2x2/config.py
uv run python sources/new_arch/runs/260118/sumo_3x3/config.py
uv run python sources/new_arch/runs/260118/sumo_4x4/config.py

# Baseline
uv run python sources/new_arch/runs/260118/sumo_2x2_baseline/config.py
uv run python sources/new_arch/runs/260118/sumo_3x3_baseline/config.py
uv run python sources/new_arch/runs/260118/sumo_4x4_baseline/config.py
```

### 方式 2: 通过命令行参数切换场景

```bash
# 在任意配置文件中切换场景
uv run python sources/new_arch/runs/260118/sumo_4x4/config.py \
  env_cfg.scale=SMALL_2x2

uv run python sources/new_arch/runs/260118/sumo_4x4/config.py \
  env_cfg.scale=MEDIUM_3x3
```

### 方式 3: 在代码中自定义

```python
from dataclasses import dataclass, field
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleConfig,
    SumoMultiScaleEnvConfig,
)
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import SumoSceneScale

@dataclass
class MyRunConfig(SumoMultiScaleConfig):
    mode: RunMode = RunMode.TRAIN
    
    # 覆盖场景规模
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(
            scale=SumoSceneScale.SMALL_2x2
        )
    )
```

### 方式 4: 批量训练

```bash
cd sources/new_arch/runs/260118
./run.sh start
```

---

## 扩展新场景

### 步骤 1: 添加场景枚举

在 `exp_config.py` 中添加新的枚举值：

```python
class SumoSceneScale(Enum):
    SMALL_2x2 = "2x2"
    MEDIUM_3x3 = "3x3"
    LARGE_4x4 = "4x4"
    COLOGNE_8x8 = "cologne8"  # 新增
```

### 步骤 2: 添加场景配置

在 `SCALE_REGISTRY` 中添加配置：

```python
SCALE_REGISTRY: dict[SumoSceneScale, ScaleSpecificConfig] = {
    # ... 现有配置
    
    SumoSceneScale.COLOGNE_8x8: ScaleSpecificConfig(
        net_file="packages/SUMO/sumo_rl/nets/RESCO/cologne8/cologne8.net.xml",
        route_file="packages/SUMO/sumo_rl/nets/RESCO/cologne8/cologne8.rou.xml",
        num_agents=8,
        lane_ids=["lane1", "lane2", ...],  # 根据实际场景填写
        surge_min=15,
        surge_max=50,
    ),
}
```

### 步骤 3: 创建运行配置

创建对应的运行配置文件：

```python
# sources/new_arch/runs/260118/sumo_cologne8/config.py
@dataclass
class RunConfig(SumoMultiScaleConfig):
    mode: RunMode = RunMode.TRAIN
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(
            scale=SumoSceneScale.COLOGNE_8x8
        )
    )
```

### 步骤 4: 验证配置

运行验证脚本确保配置正确：

```bash
uv run python sources/new_arch/runs/260118/test_multi_scale.py
```

---

## 技术细节

### 配置开关传递机制

```python
# 1. 在 SumoMultiScaleEnvConfig 中定义开关
extended_obs_enabled: bool = True
transient_reward_enabled: bool = True

# 2. 在 to_harl_env_args() 中传递
def to_harl_env_args(self) -> dict[str, Any]:
    env_args = super().to_harl_env_args()
    env_args["_mmarl_transient"] = {
        "reward_enabled": self.transient_reward_enabled,
        "extended_obs_enabled": self.extended_obs_enabled,
        # ...
    }
    return env_args

# 3. 在 SumoTransientInterface 中使用
class SumoTransientInterface(SumoEnvInterface):
    def __init__(self, env_args: dict[str, Any]):
        transient_cfg = env_args.get("_mmarl_transient", {})
        self._transient_reward_enabled = transient_cfg.get("reward_enabled", True)
        self._extended_obs_enabled = transient_cfg.get("extended_obs_enabled", True)
    
    def step(self, action):
        if self._transient_reward_enabled:
            # 应用暂态奖励整形
        
        if self._extended_obs_enabled:
            # 扩展观测空间
```

### Playbook 动态构建

课程学习 Playbook 根据场景规模动态构建：

```python
def _build_curriculum_playbook(
    self, scale_cfg: ScaleSpecificConfig
) -> list[PlaybookSpec]:
    """根据场景规模动态构建课程学习 Playbook"""
    
    stages = []
    
    # 阶段 1: 无扰动（所有场景相同）
    stages.append(SumoStageParams(
        start_step=0,
        end_step=600_000,
        event_type=SumoEventType.NONE,
    ))
    
    # 阶段 2-3: Surge（根据场景 surge 范围调整）
    stages.append(SumoStageParams(
        start_step=600_000,
        end_step=950_000,
        event_type=SumoEventType.TRAFFIC_SURGE,
        surge_num_vehicles_min=scale_cfg.surge_min,
        surge_num_vehicles_max=int(scale_cfg.surge_min * 1.5),
    ))
    
    # 阶段 4+: LaneClose（根据 lane_ids 数量动态分配）
    num_lanes = len(scale_cfg.lane_ids)
    lane_stage_duration = (2_000_000 - 1_300_000) // num_lanes
    
    for i, lane_id in enumerate(scale_cfg.lane_ids):
        start = 1_300_000 + i * lane_stage_duration
        end = 1_300_000 + (i + 1) * lane_stage_duration
        stages.append(SumoStageParams(
            start_step=start,
            end_step=end,
            event_type=SumoEventType.LANE_CLOSE,
            lane_id=lane_id,
        ))
    
    return [PlaybookSpec(
        name="sumo_curriculum",
        params=SumoCurriculumParams(stages=stages),
    )]
```

### Metrics 配置

根据场景规模配置不同的 RankGroup：

```python
def _build_metric_configs(
    self, scale_cfg: ScaleSpecificConfig
) -> list[MetricSpec]:
    """构建 Metrics 配置"""
    
    rank_groups = [
        RankGroup(name="small", ranks=[0, 1]),
        RankGroup(
            name="large",
            ranks=list(range(2, min(5, scale_cfg.num_agents)))
        ),
        RankGroup(
            name="outage",
            ranks=list(range(5, min(9, scale_cfg.num_agents)))
        ),
    ]
    
    return [
        MetricSpec(
            name="sumo_rank_grouped",
            params=RankGroupedMetricParams(rank_groups=rank_groups),
        )
    ]
```

---

## 常见问题

### Q1: 如何切换场景？

**A**: 有三种方式：

1. **使用预配置脚本**：
   ```bash
   uv run python sources/new_arch/runs/260118/sumo_2x2/config.py
   ```

2. **命令行参数**：
   ```bash
   uv run python sources/new_arch/runs/260118/sumo_4x4/config.py \
     env_cfg.scale=SMALL_2x2
   ```

3. **代码中设置**：
   ```python
   env_cfg: SumoMultiScaleEnvConfig = field(
       default_factory=lambda: SumoMultiScaleEnvConfig(
           scale=SumoSceneScale.SMALL_2x2
       )
   )
   ```

### Q2: Baseline 和主实验的区别是什么？

**A**: Baseline 关闭了扩展观测和暂态奖励，但保留相同的课程学习 Playbook：

- **扩展观测**: Baseline 使用原始观测空间，主实验添加了等待时间、导数、阶段信息
- **暂态奖励**: Baseline 使用原始 pressure reward，主实验使用自适应奖励整形
- **课程学习**: 两者完全相同（Surge + LaneClose）

### Q3: 如何添加新场景？

**A**: 三个步骤：

1. 在 `SumoSceneScale` 枚举中添加新值
2. 在 `SCALE_REGISTRY` 中添加场景配置
3. 创建对应的运行配置文件

详见 [扩展新场景](#扩展新场景) 章节。

### Q4: 如何修改训练步数？

**A**: 在配置文件中修改：

```python
train_algo_cfg: SumoMultiScaleTrainAlgoConfig = field(
    default_factory=lambda: SumoMultiScaleTrainAlgoConfig(
        train=TrainConfig(num_env_steps=2_000_000)  # 修改这里
    )
)
```

注意：如果修改训练步数，需要同步更新 Playbook 的阶段划分。

### Q5: tmux 会话断开后如何恢复？

**A**: 使用 `tmux attach`：

```bash
# 查看所有会话
tmux ls

# 连接到会话
tmux attach -t sumo_multi_scale_sumo_2x2

# 或者使用状态命令
./run.sh status
```

### Q6: 如何只运行主实验或只运行 baseline？

**A**: 编辑 `run.sh`，注释掉不需要的实验：

```bash
declare -a EXPERIMENTS=(
    # 只运行主实验
    "sumo_2x2:Main Experiment - 2x2 Grid (4 nodes)"
    "sumo_3x3:Main Experiment - 3x3 Grid (9 nodes)"
    "sumo_4x4:Main Experiment - 4x4 Grid (16 nodes)"
    # "sumo_2x2_baseline:Baseline - 2x2 Grid (4 nodes)"  # 注释掉
    # ...
)
```

---

## 验证测试

### 主实验配置验证

```bash
uv run python sources/new_arch/runs/260118/test_multi_scale.py
```

验证内容：
1. ✓ 场景配置注册表正确
2. ✓ 环境配置自动适配
3. ✓ 评估配置正确
4. ✓ 配置转换为 ExperimentConfig

### Baseline 配置验证

```bash
uv run python sources/new_arch/runs/260118/test_baseline.py
```

验证内容：
1. ✓ Baseline 配置关闭扩展功能
2. ✓ Baseline 与主实验配置对比
3. ✓ Baseline 配置转换为 ExperimentConfig
4. ✓ 配置开关传递到 env_args

---

## 相关文档

- [SUMO Multi-Scale README](../../packages/MMARL_custom/mmarl_custom/customized_envs/sumo_multi_scale/README.md)
- [Baseline 实现总结](./0118-sumo-baseline-implementation.md)
- [Multi-Scale 实现总结](./0118-sumo-multi-scale-implementation.md)

---

## 总结

`SumoMultiScaleEnv` 通过统一的实现支持多场景规模，避免了代码重复，实现了场景参数的自动适配。通过配置开关机制，可以轻松创建 baseline 配置。tmux 批量训练脚本支持 6 个实验并行运行，大大提高了实验效率。

**核心优势**：
- ✅ 零代码重复
- ✅ 参数自动适配
- ✅ 灵活的场景切换
- ✅ 易于扩展
- ✅ 完整的验证测试
- ✅ 详细的文档

**适用场景**：
- 多场景规模的对比实验
- Baseline vs 主实验的性能评估
- 大规模并行训练
- 场景规模对性能影响的研究
