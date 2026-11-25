# MAPDN Multi-Scale CustomizedEnv 实现计划

**日期**: 2026-01-18  
**目标**: 参考 SUMO Multi-Scale 设计，为 MAPDN 实现统一的多场景规模 CustomizedEnv

---

## 1. 背景信息

### 1.1 MAPDN 三个 Case 的配置

| Case | 节点数 | 智能体数量 | action_scale | action_bias |
|------|--------|-----------|--------------|-------------|
| case33_3min_final | 33 | 6 | 0.8 | 0.0 |
| case141_3min_final | 141 | 22 | 0.6 | 0.0 |
| case322_3min_final | 322 | 38 | 0.8 | 0.0 |

### 1.2 参考设计

- **SUMO Multi-Scale**: `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_multi_scale/`
- **MAPDN Transient Curriculum**: `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/`

### 1.3 设计决策

- 负载扰动范围：所有场景统一使用 `add_value: -1.0 ~ 1.0`
- 同时创建 Baseline 配置（关闭扩展观测和暂态奖励）
- 完全复用 `mapdn_transient_curriculum` 的 Override 配置

---

## 2. 文件结构

```
packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_multi_scale/
├── __init__.py                 # MapdnMultiScaleEnv 类
├── exp_config.py               # 配置类（核心）
│   ├── MapdnSceneScale (Enum)           # 场景规模枚举
│   ├── ScaleSpecificConfig (dataclass)  # 场景特定配置
│   ├── SCALE_REGISTRY (dict)            # 场景配置注册表
│   ├── MapdnMultiScaleEnvConfig         # 环境配置（根据 scale 自动配置）
│   ├── MapdnMultiScaleEvalEnvConfig     # 评估环境配置
│   ├── MapdnMultiScaleConfig            # Hydra 配置类
│   └── MapdnMultiScaleBaselineConfig    # Baseline Hydra 配置类
├── entrypoint.py               # Entrypoint 类（复用 mapdn_transient_curriculum Override）
└── overrides/                  # 符号链接或直接导入
    └── __init__.py             # 重导出 mapdn_transient_curriculum 的 Override
```

---

## 3. 核心实现

### 3.1 场景规模枚举 (`MapdnSceneScale`)

```python
class MapdnSceneScale(Enum):
    """MAPDN 场景规模枚举"""
    SMALL_33 = "case33"      # 33 节点，6 智能体
    MEDIUM_141 = "case141"   # 141 节点，22 智能体
    LARGE_322 = "case322"    # 322 节点，38 智能体
```

### 3.2 场景特定配置 (`ScaleSpecificConfig`)

```python
@dataclass
class ScaleSpecificConfig:
    """场景特定配置"""
    scenario: str           # "case33_3min_final" 等
    num_agents: int         # 智能体数量
    action_scale: float     # 动作缩放
    action_bias: float      # 动作偏置
```

### 3.3 场景配置注册表 (`SCALE_REGISTRY`)

```python
SCALE_REGISTRY: dict[MapdnSceneScale, ScaleSpecificConfig] = {
    MapdnSceneScale.SMALL_33: ScaleSpecificConfig(
        scenario="case33_3min_final",
        num_agents=6,
        action_scale=0.8,
        action_bias=0.0,
    ),
    MapdnSceneScale.MEDIUM_141: ScaleSpecificConfig(
        scenario="case141_3min_final",
        num_agents=22,
        action_scale=0.6,
        action_bias=0.0,
    ),
    MapdnSceneScale.LARGE_322: ScaleSpecificConfig(
        scenario="case322_3min_final",
        num_agents=38,
        action_scale=0.8,
        action_bias=0.0,
    ),
}
```

### 3.4 环境配置类 (`MapdnMultiScaleEnvConfig`)

核心设计：在 `__post_init__` 中根据 `scale` 自动配置所有参数。

```python
@dataclass
class MapdnMultiScaleEnvConfig(MapdnEnvConfig):
    """MAPDN Multi-Scale 环境配置"""
    
    # 场景规模选择（关键参数）
    scale: MapdnSceneScale = MapdnSceneScale.SMALL_33
    
    # 暂态框架配置（复用 mapdn_transient 的配置函数）
    transient_detector_config: TransientDetectorConfig = field(
        default_factory=get_mapdn_detector_config
    )
    transient_reward_config: PhaseAdaptiveRewardConfig = field(
        default_factory=get_mapdn_reward_config
    )
    
    # 功能开关
    transient_reward_enabled: bool = True
    extended_obs_enabled: bool = False
    
    def __post_init__(self) -> None:
        """根据 scale 自动配置场景参数和课程学习 Playbook"""
        scale_cfg = SCALE_REGISTRY[self.scale]
        
        # 1. 自动设置场景参数
        self.scenario = scale_cfg.scenario
        self.action_scale = scale_cfg.action_scale
        self.action_bias = scale_cfg.action_bias
        
        # 2. 调用父类 __post_init__（处理 data_path）
        super().__post_init__()
        
        # 3. 设置默认 Metrics
        self.metric_cfgs = self.get_default_metric_specs()
        
        # 4. 构建课程学习 Playbook（根据智能体数量动态生成 Outage 阶段）
        self.playbook_specs = self._build_curriculum_playbook(scale_cfg)
```

### 3.5 课程学习 Playbook 构建

根据智能体数量动态生成 Outage 阶段：

```python
def _build_curriculum_playbook(self, scale_cfg: ScaleSpecificConfig) -> list[PlaybookSpec]:
    """根据场景规模构建课程学习 Playbook"""
    
    stages = []
    
    # 阶段 2：1M-1.5M 步，small 扰动（-1~0）
    stages.append(MapdnStageParams(
        start_step=1_000_000, end_step=1_500_000,
        event_type=MapdnEventType.LOAD_ADD,
        trigger_prob=0.004,
        add_value_min=-1.0, add_value_max=0.0,
    ))
    
    # 阶段 3：1.5M-2M 步，large 扰动（0~1）
    stages.append(MapdnStageParams(
        start_step=1_500_000, end_step=2_000_000,
        event_type=MapdnEventType.LOAD_ADD,
        trigger_prob=0.004,
        add_value_min=0.0, add_value_max=1.0,
    ))
    
    # 阶段 4+：Outage 轮换（根据智能体数量动态分配）
    num_agents = scale_cfg.num_agents
    outage_stage_duration = 1_200_000 // num_agents  # 1.2M 步分给所有 agent
    
    for i in range(num_agents):
        start = 2_000_000 + i * outage_stage_duration
        end = 2_000_000 + (i + 1) * outage_stage_duration
        stages.append(MapdnStageParams(
            start_step=start, end_step=end,
            event_type=MapdnEventType.OUTAGE,
            trigger_prob=0.004,
            outage_agent_idx=i,
        ))
    
    return [PlaybookSpec(
        name="mapdn_curriculum",
        impl_id="custom.mapdn.curriculum",
        params=MapdnCurriculumParams(stages=stages, ...),
    )]
```

### 3.6 Baseline 配置

通过配置开关实现 Baseline（关闭扩展功能，保留相同课程学习）：

```python
@dataclass
class MapdnMultiScaleBaselineConfig(MapdnMultiScaleConfig):
    """MAPDN Multi-Scale Baseline 配置"""
    
    env_cfg: MapdnMultiScaleEnvConfig = field(
        default_factory=lambda: MapdnMultiScaleEnvConfig(
            scale=MapdnSceneScale.SMALL_33,
            transient_reward_enabled=False,   # 关闭暂态奖励
            extended_obs_enabled=False,       # 关闭扩展观测
        )
    )
    
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            project="mmarl-mapdn-multi-scale",
            group="baseline",
            tags=["baseline", "mapdn", "multi-scale"],
        )
    )
```

---

## 4. Entrypoint 配置

复用 `mapdn_transient_curriculum` 的 Override 配置：

```python
from mmarl_custom.customized_envs.mapdn_transient_curriculum.overrides import (
    MapdnTransientCurriculumOverrideConfig,
)

class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig):
        override_cfg = MapdnTransientCurriculumOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment)
```

---

## 5. 运行配置文件结构

```
sources/new_arch/runs/260118/
├── mapdn_case33/
│   └── config.py              # SMALL_33 主实验
├── mapdn_case141/
│   └── config.py              # MEDIUM_141 主实验
├── mapdn_case322/
│   └── config.py              # LARGE_322 主实验
├── mapdn_case33_baseline/
│   └── config.py              # SMALL_33 baseline
├── mapdn_case141_baseline/
│   └── config.py              # MEDIUM_141 baseline
├── mapdn_case322_baseline/
│   └── config.py              # LARGE_322 baseline
└── run.sh                     # 批量训练脚本（tmux）
```

---

## 6. 实现步骤

### Step 1: 创建 CustomizedEnv 目录和核心文件

1. 创建 `mapdn_multi_scale/` 目录
2. 实现 `exp_config.py`（核心配置类）
3. 实现 `__init__.py`（CustomizedEnv 类）
4. 实现 `entrypoint.py`（复用 Override）

### Step 2: 创建运行配置

1. 创建 6 个运行配置文件（3 主实验 + 3 baseline）
2. 创建 `run.sh` 批量训练脚本

### Step 3: 验证测试

1. 验证配置类正确性
2. 验证场景自动适配
3. 验证 Playbook 动态生成

---

## 7. 关键设计原则

### 7.1 消除特殊情况

通过 `MapdnSceneScale` 枚举和 `SCALE_REGISTRY` 注册表，所有场景使用统一的代码路径。

### 7.2 配置即代码

使用 dataclass 而非 dict，提供完整的类型注解和 IDE 支持。

### 7.3 开闭原则

- 通过 `scale` 枚举扩展新场景，无需修改核心代码
- 通过 `transient_reward_enabled` / `extended_obs_enabled` 开关实现 Baseline

### 7.4 复用而非重复

- 完全复用 `mapdn_transient_curriculum` 的 Override 配置
- 复用 `get_mapdn_detector_config()` 和 `get_mapdn_reward_config()`

---

## 8. 预期产出

| 文件 | 描述 |
|------|------|
| `mapdn_multi_scale/__init__.py` | MapdnMultiScaleEnv 类 |
| `mapdn_multi_scale/exp_config.py` | 核心配置（~350 行） |
| `mapdn_multi_scale/entrypoint.py` | Entrypoint 类（~45 行） |
| `runs/260118/mapdn_case{33,141,322}/config.py` | 主实验配置（各 ~30 行） |
| `runs/260118/mapdn_case{33,141,322}_baseline/config.py` | Baseline 配置（各 ~35 行） |
| `runs/260118/run.sh` | 批量训练脚本（~100 行） |

---

## 9. 与 SUMO Multi-Scale 的对比

| 特性 | SUMO Multi-Scale | MAPDN Multi-Scale |
|------|------------------|-------------------|
| 场景数量 | 3（2x2, 3x3, 4x4） | 3（case33, case141, case322） |
| 场景特定参数 | net_file, route_file, lane_ids, surge_min/max | scenario, action_scale, num_agents |
| 扰动类型 | Surge + LaneClose | LoadAdd + Outage |
| 扰动范围 | 根据场景调整 | 统一 (-1.0 ~ 1.0) |
| Outage 阶段 | 按 lane_ids 数量分配 | 按 num_agents 数量分配 |
| Baseline | 关闭 extended_obs + transient_reward | 相同 |

---

确认后即可开始实施。
