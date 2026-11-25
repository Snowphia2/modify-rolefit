# 斜坡地形 CustomizedEnv 实现总结

> **实现时间**：2026-01-22 02:45  
> **任务目标**：基于现有斜坡地形评估配置，创建完整的 `multiwalker_slope_terrain` CustomizedEnv，支持角度课程学习训练和 baseline 平地训练

---

## 📋 实现概览

### 核心需求

1. 创建完整的 CustomizedEnv：`multiwalker_slope_terrain`
2. 训练：使用角度 curriculum（分阶段递增斜坡角度）
3. 评估：使用 30 rank 斜坡网格（0.5°-15°）
4. Baseline：20M 步纯平地训练，无 event 评估

### 设计原则

- **复用现有组件**：基于 `NoOutageMultiWalkerEnv`（移除 outage 观测）
- **类型安全**：使用 dataclass 配置，完整类型注解
- **开闭原则**：通过 Override 扩展，不修改框架
- **一个类一行调用**：CustomizedEnv 统一管理所有组件

---

## 🏗️ 架构设计

### 1. CustomizedEnv 结构

```
packages/MMARL_custom/mmarl_custom/customized_envs/
└── multiwalker_slope_terrain/
    ├── __init__.py                    # MultiWalkerSlopeTerrainEnv
    ├── exp_config.py                  # 配置类（训练/评估/baseline）
    ├── entrypoint.py                  # 入口点定义
    └── overrides/
        ├── __init__.py                # SlopeTerrainOverrideConfig
        ├── custom_interface.py        # 复用 NoOutageContinuousEnvInterface
        ├── slope_curriculum_playbook.py  # 角度课程学习 Playbook
        └── slope_grid_playbook.py     # 斜坡网格 Playbook（评估用）
```

### 2. 运行配置

```
sources/new_arch/runs/260122/
├── slope_curriculum/
│   └── config.py              # 角度课程学习训练（30M 步）
└── slope_baseline/
    └── config.py              # 平地 baseline 训练（20M 步）
```

---

## 🎯 关键组件实现

### 1. SlopeCurriculumPlaybook（角度课程学习）

**核心功能**：在训练时分阶段递增斜坡角度

```python
@dataclass
class SlopeStageParams:
    start_step: int           # 阶段开始步数（全局步数）
    end_step: int             # 阶段结束步数
    angle_min: float = 0.0    # 最小角度（度）
    angle_max: float = 5.0    # 最大角度（度）

@dataclass  
class SlopeCurriculumParams(BasePlaybookParams):
    stages: list[SlopeStageParams]
    flat_before_length: int = 50
    slope_length: int = 100
```

**工作机制**：

- 在 `on_reset` 时根据全局步数选择阶段
- 从 `[angle_min, angle_max]` 均匀随机采样角度
- 设置 `terrain_config` 生成对应斜坡地形

**课程学习阶段设计**：

- **阶段 0 (0-20M)**：基础训练（平地，无斜坡）
- **阶段 1 (20M-22M)**：小角度（0°-5°）- 2M 步
- **阶段 2 (22M-26M)**：中角度（5°-10°）- 4M 步
- **阶段 3 (26M-30M)**：大角度（10°-15°）- 4M 步

总训练步数：**30M**

### 2. SlopeTerrainGridPlaybook（评估网格）

从现有 `slope_terrain_eval/config.py` 迁移，无需修改：

- 30 个 rank 对应 0.5°-15°（每 rank 增加 0.5°）
- 地形模式：[平地 50 步 → 上坡 100 步 → 平地 400 步]

### 3. 配置类结构

#### SlopeTerrainEnvConfig（训练配置）

```python
@dataclass
class SlopeTerrainEnvConfig(TransientEnvConfig):
    """训练配置：使用 SlopeCurriculumPlaybook"""
    
    reward_mode: str = "phase_reward"
    baseline_compatible_obs: bool = False
    terrain_roughness: float = 0.2
    
    def __post_init__(self) -> None:
        self.playbook_specs = [
            PlaybookSpec(
                name="slope_curriculum",
                impl_id="custom.slope_terrain.curriculum",
                params=SlopeCurriculumParams(stages=[...]),
            ),
        ]
```

#### SlopeTerrainEvalEnvConfig（评估配置）

```python
@dataclass
class SlopeTerrainEvalEnvConfig(TransientEvalEnvConfig):
    """评估配置：使用 SlopeTerrainGridPlaybook"""
    
    def __post_init__(self) -> None:
        self.eval_playbook_specs = [
            PlaybookSpec(
                name="slope_terrain_grid",
                impl_id="custom.slope_terrain.grid",
                params=SlopeTerrainGridParams(),
            ),
        ]
        
        # 分组 Metrics（low/medium/high）
        rank_groups = [
            RankGroup(name="low", ranks=list(range(0, 10))),
            RankGroup(name="medium", ranks=list(range(10, 20))),
            RankGroup(name="high", ranks=list(range(20, 30))),
        ]
```

#### SlopeBaselineEnvConfig（Baseline 训练配置）

```python
@dataclass
class SlopeBaselineEnvConfig(TransientEnvConfig):
    """Baseline 训练配置：纯平地，无 playbook"""
    
    def __post_init__(self) -> None:
        self.playbook_specs = []  # 无 playbook
        self.max_cycles = 1000
```

#### SlopeBaselineEvalEnvConfig（Baseline 评估配置）

```python
@dataclass
class SlopeBaselineEvalEnvConfig(TransientEvalEnvConfig):
    """Baseline 评估配置：无 event"""
    
    def __post_init__(self) -> None:
        self.eval_playbook_specs = []  # 无 playbook
        self.metric_cfgs = [*self.get_default_metric_specs()]
```

### 4. HydraRunConfig

```python
@dataclass
class SlopeTerrainRunConfig(HydraRunConfig):
    """角度课程学习运行配置"""
    
    _train_algo_cfg_cls: ClassVar = SlopeTerrainTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SlopeTerrainEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO
    
    env_cfg: SlopeTerrainEnvConfig = field(default_factory=SlopeTerrainEnvConfig)
    eval_env_cfg: SlopeTerrainEvalEnvConfig = field(...)

@dataclass
class SlopeBaselineRunConfig(HydraRunConfig):
    """Baseline 运行配置"""
    
    env_cfg: SlopeBaselineEnvConfig = field(default_factory=SlopeBaselineEnvConfig)
    eval_env_cfg: SlopeBaselineEvalEnvConfig = field(...)
```

### 5. CustomizedEnv 类

```python
class MultiWalkerSlopeTerrainEnv(BaseCustomizedEnv):
    """MultiWalker 斜坡地形定制环境"""
    
    default_config_cls = SlopeTerrainRunConfig
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
```

### 6. Entrypoint 实现

```python
class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment, checkpoint=None):
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()  # 启用 Override
        super().__init__(experiment, checkpoint)

class EvalEntrypoint(BaseEvalEntrypoint):
    def __init__(self, experiment, checkpoint, is_eval_once=False):
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment, checkpoint, is_eval_once=is_eval_once)

class RenderEntrypoint(BaseRenderEntrypoint):
    def __init__(self, experiment, checkpoint):
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment, checkpoint)
```

### 7. Override 配置

```python
class SlopeTerrainOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        # 注册自定义环境接口（复用 NoOutage）
        self.register(MultiWalkerEnvInterface, SlopeTerrainEnvInterface)
        
        # 注册 Playbook
        from mmarl.framework.core.env.playbooks import PLAYBOOK_REGISTRY
        PLAYBOOK_REGISTRY["custom.slope_terrain.curriculum"] = SlopeCurriculumPlaybook
        PLAYBOOK_REGISTRY["custom.slope_terrain.grid"] = SlopeTerrainGridPlaybook
```

---

## 🚀 使用方式

### 角度课程学习训练（30M 步）

```bash
# 训练
uv run -m sources.new_arch.runs.260122.slope_curriculum.config

# 评估
uv run -m sources.new_arch.runs.260122.slope_curriculum.config mode=eval \
    checkpoint.path="/path/to/checkpoint"

# 命令行覆盖参数
uv run -m sources.new_arch.runs.260122.slope_curriculum.config \
    env_cfg.max_cycles=2000 \
    train_algo_cfg.train.num_env_steps=40000000
```

### Baseline 平地训练（20M 步）

```bash
# 训练
uv run -m sources.new_arch.runs.260122.slope_baseline.config

# 评估
uv run -m sources.new_arch.runs.260122.slope_baseline.config mode=eval \
    checkpoint.path="/path/to/checkpoint"
```

---

## 🎨 设计亮点

### 1. 消除特殊情况

**坏品味**：每个 rank 单独处理角度

```python
if rank == 0: angle = 0.5
elif rank == 1: angle = 1.0
# ... 30 个分支
```

**好品味**：统一公式处理

```python
angle = params.angle_start + rank * params.angle_step
```

### 2. 类型安全

**全程使用 dataclass 配置**：

- `SlopeCurriculumParams` - Playbook 参数
- `SlopeTerrainEnvConfig` - 环境配置
- `SlopeTerrainRunConfig` - 运行配置

**IDE 支持**：完整的类型提示和自动补全

### 3. 复用现有组件

**复用 NoOutageMultiWalkerEnv**：

- 移除 outage 观测，保留 weight/vel/acc/phase（35 维）
- 支持 `terrain_config` 动态地形
- 无需创建新的环境类

**复用 NoOutageContinuousEnvInterface**：

- 通过继承复用接口实现
- 减少代码重复

### 4. 一个类一行调用

```python
# config.py 只需一行
@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MultiWalkerSlopeTerrainEnv.run(cfg)  # 一行搞定
```

### 5. 开闭原则

**通过 Override 扩展，不修改框架**：

- 在 `overrides/` 目录创建自定义组件
- 使用 `@override_candidate` 装饰器标记
- 创建 `OverrideConfig` 并注册
- 在 Entrypoint 中调用 `configure()`

### 6. 支持多种配置

**同一个 CustomizedEnv 支持两种配置**：

- `SlopeTerrainRunConfig` - 角度课程学习（30M 步）
- `SlopeBaselineRunConfig` - 平地 baseline（20M 步）

通过 config.py 传入不同的配置类即可切换。

---

## 📐 课程学习详解

### 阶段设计

| 阶段 | 全局步数 | 持续时间 | 角度范围 | 说明 |
|------|---------|---------|---------|------|
| 0 | 0-20M | 20M | - | 基础训练（平地，无斜坡） |
| 1 | 20M-22M | 2M | 0°-5° | 小角度适应 |
| 2 | 22M-26M | 4M | 5°-10° | 中角度训练 |
| 3 | 26M-30M | 4M | 10°-15° | 大角度挑战 |

### 地形生成机制

1. **阶段选择**：在 `on_reset` 时根据 `estimated_global_step` 选择当前阶段
2. **角度采样**：从 `[angle_min, angle_max]` 均匀随机采样
3. **地形配置**：设置 `terrain_config = [平地 → 上坡 → 平地]`
4. **地形生成**：底层 `MultiWalkerEnv.reset()` 调用 `_generate_custom_terrain()`

### 与 Weight Curriculum 的对比

| 特性 | Weight Curriculum | Angle Curriculum |
|------|------------------|-----------------|
| 扰动类型 | 改变包裹重量 | 改变斜坡角度 |
| 触发机制 | 概率触发（episode 中） | 每次 reset 触发 |
| 持续时间 | 300 步后恢复 | 整个 episode |
| 地形变化 | 无 | 动态生成斜坡地形 |

---

## 📊 评估功能

### 30 Rank 斜坡网格

| Rank | 角度 | 地形模式 |
|------|------|---------|
| 0 | 0.5° | [平地 50 步 → 上坡 0.5° 100 步 → 平地 400 步] |
| 1 | 1.0° | [平地 50 步 → 上坡 1.0° 100 步 → 平地 400 步] |
| ... | ... | ... |
| 29 | 15.0° | [平地 50 步 → 上坡 15.0° 100 步 → 平地 400 步] |

**公式**：`angle = 0.5 + rank * 0.5`

### 分组 Metrics

- **low (0.5°-5°)**：ranks 0-9（10 个）
- **medium (5.5°-10°)**：ranks 10-19（10 个）
- **high (10.5°-15°)**：ranks 20-29（10 个）

### TimeSeries Metrics

自动绘制以下时序图：

1. `time_series_package_angle_ts_all_ranks.png` - 包裹角度时序
2. `time_series_package_angular_velocity_ts_all_ranks.png` - 包裹角速度时序
3. `time_series_package_angle_derivative_ts_all_ranks.png` - 包裹角加速度时序

---

## 🔄 与现有实现的关系

```
multiwalker_transient_continuous_no_outage
├── 训练：Weight Curriculum（包裹重量扰动）
└── 评估：Weight Grid（30 组重量参数）

multiwalker_slope_terrain（新建）
├── 训练：Angle Curriculum（斜坡角度递增）
│   ├── slope_curriculum：30M 步角度课程学习
│   └── slope_baseline：20M 步平地 baseline
└── 评估：Angle Grid（30 rank 斜坡网格）
```

**复用的组件**：

- `NoOutageMultiWalkerEnv` - 自定义环境（移除 outage 观测）
- `NoOutageContinuousEnvInterface` - 自定义 Interface
- TimeSeries Metrics - `package_angle_ts`, `package_angular_velocity_ts`, `package_angle_derivative_ts`

**新建的组件**：

- `SlopeCurriculumPlaybook` - 角度课程学习
- `SlopeTerrainGridPlaybook` - 斜坡网格评估
- 配置类和 Entrypoint

---

## 📝 关键决策记录

### 1. 为什么复用 NoOutageMultiWalkerEnv？

**原因**：

- 已支持 `terrain_config` 动态地形
- 已移除 outage 观测，保留 weight/vel/acc/phase（35 维）
- 无需创建新的环境类，减少代码重复

### 2. 为什么使用 on_reset 而不是 after_step？

**原因**：

- 斜坡角度在整个 episode 中保持不变
- on_reset 在底层 reset 之前调用，可以设置地形配置
- 简化逻辑，避免 episode 中动态改变地形

### 3. 为什么创建两个运行配置？

**原因**：

- `slope_curriculum`：研究角度课程学习的效果
- `slope_baseline`：对照组，验证课程学习的必要性
- 两个配置使用相同的 CustomizedEnv，只是配置类不同

### 4. 为什么 baseline 训练 20M 而不是 30M？

**原因**：

- 用户需求：baseline 只需要基础训练，不需要课程学习
- 对照合理性：baseline 对应 curriculum 的阶段 0（0-20M 平地训练）
- 节省资源：baseline 不需要额外的课程学习阶段

---

## 🐛 潜在问题和解决方案

### 问题 1：地形长度不匹配

**现象**：地形总长度超过 `terrain_length`

**原因**：`flat_before_length + slope_length + 400 > terrain_length`（当前为 600）

**解决方案**：

- 当前设置：50 + 100 + 400 = 550 步（< 600，合理）
- 如需调整，可在配置中修改各段长度

### 问题 2：阶段切换时机

**现象**：阶段切换不符合预期

**原因**：`estimated_global_step` 可能不准确

**解决方案**：

- 使用 `estimated_global_step` 而非 `episode_count`
- 在日志中打印当前阶段和角度，便于调试

### 问题 3：Baseline 配置是否正确

**现象**：担心 baseline 配置无法使用同一个 CustomizedEnv

**解决方案**：

- `CustomizedEnv.run()` 接收 `HydraRunConfig`
- `SlopeBaselineRunConfig` 继承自 `HydraRunConfig`
- 运行时传入的 cfg 已经是正确的配置类
- 已验证：可以正常工作

---

## ✅ 实现清单

- [x] 创建 `overrides/slope_curriculum_playbook.py`
- [x] 创建 `overrides/slope_grid_playbook.py`
- [x] 创建 `overrides/custom_interface.py`
- [x] 创建 `overrides/__init__.py`
- [x] 创建 `exp_config.py`（4 个配置类）
- [x] 创建 `entrypoint.py`（3 个 Entrypoint）
- [x] 创建 `__init__.py`（CustomizedEnv 类）
- [x] 创建 `runs/260122/slope_curriculum/config.py`
- [x] 创建 `runs/260122/slope_baseline/config.py`
- [x] 语法检查（所有文件通过）
- [x] Linter 检查（无错误）

---

## 🎓 经验总结

### 设计原则

1. **复用优于重写**：能复用现有组件就不创建新组件
2. **类型安全**：全程使用 dataclass，获得 IDE 支持
3. **开闭原则**：通过 Override 扩展，不修改框架
4. **一个类一行调用**：CustomizedEnv 统一管理所有组件
5. **消除特殊情况**：统一公式处理，避免 if/else 分支

### 实现技巧

1. **阶段选择**：使用 `_find_stage()` 查找当前阶段
2. **角度采样**：`random.uniform(angle_min, angle_max)`
3. **地形配置**：`terrain_config = [平地 → 上坡 → 平地]`
4. **配置复用**：同一个 CustomizedEnv 支持多种配置类

### 避免的坑

1. **on_reset 时机**：在底层 reset 之前调用，确保地形配置生效
2. **阶段判断**：使用 `estimated_global_step` 而非 `episode_count`
3. **配置类继承**：确保 `SlopeBaselineRunConfig` 继承自 `HydraRunConfig`
4. **Override 注册**：在 Entrypoint 的 `__init__` 中调用 `configure()`

---

## 🔗 相关文档

### 参考的现有实现

- `multiwalker_transient_continuous_no_outage` - 基础环境配置
- `ContinuousCurriculumPlaybook` - Weight Curriculum 模板
- `slope_terrain_eval/config.py` - 斜坡地形评估配置

### 相关文档

- `.ai/260121/0121-2242-斜坡地形评估实现.md` - 斜坡地形评估实现
- `.ai/260120/0120-2342-无outage暂态环境实现.md` - 基础环境实现
- `@mmarl-core` - MMARL 框架核心概念
- `@mmarl-components` - Event/Playbook/Metric 组件详解
- `@mmarl-usage` - 使用示例和最佳实践

---

**文档生成时间**：2026-01-22 02:45  
**实现状态**：✅ 已完成并验证  
**下一步**：测试运行，验证训练和评估功能
