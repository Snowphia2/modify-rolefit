# MAPDN 环境迁移到 MMARL 框架完整文档

**创建日期**: 2024-12-30  
**创建时间**: 18:06  
**文档版本**: 1.0

---

## 目录

1. [概述](#概述)
2. [架构设计](#架构设计)
3. [文件结构](#文件结构)
4. [核心组件](#核心组件)
5. [配置系统](#配置系统)
6. [事件系统迁移](#事件系统迁移)
7. [指标系统](#指标系统)
8. [标准实验配置](#标准实验配置)
9. [使用指南](#使用指南)
10. [注意事项与限制](#注意事项与限制)
11. [参考资源](#参考资源)

---

## 概述

本文档详细记录了将 MAPDN（Multi-Agent Power Distribution Network）电压控制环境从 HARL 框架迁移到 MMARL（Multi-Modal Multi-Agent Reinforcement Learning）框架的完整过程。

### 迁移目标

- **HARL 接口层**: 将现有的 `MapdnWrapperEnv` 和 `VoltageControl` 环境集成到 MMARL 框架
- **MMARL 扩展层**: 实现 MMARL 特定的功能，包括事件、指标和 Playbook 系统
- **标准实验配置**: 创建标准化的实验配置，便于复现和扩展

### 迁移原则

1. **保持兼容性**: 保持与现有 HARL 实现的兼容性，不破坏原有功能
2. **遵循 MMARL 模式**: 参考 MultiWalker 环境的实现模式
3. **类型安全**: 使用类型提示和 dataclass 确保类型安全
4. **配置驱动**: 使用 Hydra 配置系统，支持命令行覆盖

---

## 架构设计

### 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    MMARL Framework                           │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         CustomizedEnv (MapdnBaselineEnv)              │  │
│  │  ┌──────────────────────────────────────────────────┐ │  │
│  │  │      Entrypoint (Train/Eval/Render)             │ │  │
│  │  └──────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         MMARL Extension Layer                          │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │  │
│  │  │   Events     │  │   Metrics    │  │  Playbooks   │ │  │
│  │  └──────────────┘  └──────────────┘  └──────────────┘ │  │
│  └────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         HARL Interface Layer                           │  │
│  │  ┌──────────────────────────────────────────────────┐ │  │
│  │  │      MapdnEnvInterface (MMARLEnv)                │ │  │
│  │  │  ┌────────────────────────────────────────────┐ │ │  │
│  │  │  │   MapdnWrapperEnv (HARL)                   │ │ │  │
│  │  │  │  ┌──────────────────────────────────────┐ │ │ │  │
│  │  │  │  │   VoltageControl (MAPDN)            │ │ │ │  │
│  │  │  │  └──────────────────────────────────────┘ │ │ │  │
│  │  │  └────────────────────────────────────────────┘ │ │  │
│  │  └──────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 层次说明

1. **CustomizedEnv 层**: 提供统一的实验配置和入口点
2. **MMARL Extension 层**: 提供事件、指标、Playbook 等扩展功能
3. **HARL Interface 层**: 将 HARL 环境封装为 MMARL 兼容的接口
4. **原始环境层**: MAPDN 的原始 `VoltageControl` 环境

---

## 文件结构

### HARL 接口层

```
packages/MMARL/mmarl/framework/envs/mapdn/
├── harl/
│   ├── __init__.py
│   └── mapdn_interface.py          # MapdnEnvInterface
└── mmarl/
    ├── __init__.py
    ├── config.py                   # MapdnEnvConfig
    ├── mmarl_mapdn_env.py          # MMARLMapdnEnv
    ├── events/
    │   ├── __init__.py
    │   ├── base_event.py           # MapdnBaseEvent
    │   ├── params.py               # LoadChangeParams
    │   └── load_change_event.py    # LoadChangeEvent
    ├── metrics/
    │   ├── __init__.py
    │   ├── base_metric.py          # MapdnBaseMetric
    │   ├── voltage_deviation_metric.py
    │   ├── reactive_power_metric.py
    │   ├── line_loading_metric.py
    │   ├── voltage_violation_metric.py
    │   └── control_action_metric.py
    └── playbooks/
        ├── __init__.py
        └── base_playbook.py        # MapdnBasePlaybook
```

### CustomizedEnv 层

```
packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_baseline/
├── __init__.py                     # MapdnBaselineEnv
├── exp_config.py                   # MapdnBaselineConfig
└── entrypoint.py                   # Entrypoint classes
```

### 运行配置

```
sources/new_arch/runs/251230/mapdn_baseline/
└── config.py                       # RunConfig
```

---

## 核心组件

### 1. MapdnEnvInterface

**位置**: `packages/MMARL/mmarl/framework/envs/mapdn/harl/mapdn_interface.py`

**职责**: 将 HARL 的 `MapdnWrapperEnv` 封装为 MMARL 兼容的接口

**关键特性**:
- 继承 `MMARLEnv`，实现标准接口
- 处理动作格式转换（`ndarray` → `list[float]`）
- 处理奖励格式转换（单个 reward → 共享 reward）
- 管理截断逻辑（`max_cycles`）

**关键代码片段**:

```python
def step(self, actions: list[GeneralActionType]) -> StepReturnType:
    # 先更新 cur_step，再判断截断
    self.cur_step += 1
    
    # 转换 actions 格式
    acts: list[float] = [float(action.flatten()[0]) for action in actions]
    
    # 调用 library_env.step
    dict_obs, dict_rewards, dict_terminations, dict_truncations, dict_infos = (
        self.library_env.step(acts)
    )
    
    # 处理截断（max_cycles）
    if self.cur_step == self.max_cycles:
        dict_truncations = {agent: True for agent in self.agents}
    
    # 合并 termination 和 truncation
    dict_dones = {
        agent: dict_terminations[agent] or dict_truncations[agent]
        for agent in self.agents
    }
    
    # 处理 reward（转换为共享 reward）
    total_reward: float = sum([dict_rewards[agent] for agent in self.agents])
    rewards: list[list[float]] = [[total_reward]] * self.n_agents
    
    # 返回结果
    return (
        self.unwrap(dict_obs),
        self.repeat(global_state),
        rewards,
        self.unwrap(dict_dones),
        self.unwrap(dict_infos),
        self.get_avail_actions(),
    )
```

### 2. MapdnEnvConfig

**位置**: `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/config.py`

**职责**: 定义 MAPDN 环境的所有配置参数

**关键特性**:
- 继承 `BaseEnvConfig`
- 包含所有 MAPDN 环境参数（voltage_barrier_type、voltage_weight、q_weight 等）
- 实现 `to_harl_env_args()` 方法，转换为 HARL 期望的格式
- **关键修复**: `data_path` 需要包含 `scenario`

**关键代码片段**:

```python
def to_harl_env_args(self) -> dict[str, Any]:
    # 【关键】data_path 需要包含 scenario
    data_path_with_scenario = f"{self.data_path}{self.scenario}"
    
    env_args = {
        "voltage_barrier_type": self.voltage_barrier_type,
        "voltage_weight": self.voltage_weight,
        # ... 其他参数
        "data_path": data_path_with_scenario,  # 使用包含 scenario 的 data_path
        "scenario": self.scenario,
        # ...
    }
    return env_args
```

### 3. MMARLMapdnEnv

**位置**: `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/mmarl_mapdn_env.py`

**职责**: 组合 `MapdnEnvInterface` 和 `EnhancedMMARLEnv`，提供完整的 MMARL 功能

**关键特性**:
- 多重继承：`MMARLMapdnEnv(MapdnEnvInterface, EnhancedMMARLEnv)`
- 确保正确的初始化顺序：`EnhancedMMARLEnv.__init__` 先于 `MapdnEnvInterface.__init__`

---

## 配置系统

### MapdnBaselineConfig

**位置**: `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_baseline/exp_config.py`

**结构**:

```python
@dataclass
class MapdnBaselineConfig(HydraRunConfig):
    # 环境配置
    env_cfg: MapdnBaselineEnvConfig = field(default_factory=MapdnBaselineEnvConfig)
    
    # 算法配置
    train_algo_cfg: MapdnBaselineTrainAlgoConfig = field(...)
    eval_algo_cfg: MapdnBaselineEvalAlgoConfig = field(...)
    
    # Wandb 配置
    wandb: WandbConfig = field(...)
    
    # Checkpoint 配置
    checkpoint: CheckpointConfig = field(...)
```

### MapdnBaselineEnvConfig

**默认配置**:
- `scenario`: `"case33_3min_final"`（最常见的场景）
- `max_cycles`: `240`（MAPDN 标准）
- `action_scale` 和 `action_bias`: 根据 scenario 自动设置
  - `case33_3min_final`: `action_bias=0.0`, `action_scale=0.8`
  - `case141_3min_final`: `action_bias=0.0`, `action_scale=0.6`
  - `case322_3min_final`: `action_bias=0.0`, `action_scale=0.8`

---

## 事件系统迁移

### 设计原则

将 MAPDN 的原始事件（如 `LoadChangeEventManager`）迁移为 MMARL 标准事件。

### LoadChangeEvent

**位置**: `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/events/load_change_event.py`

**功能**: 在环境运行过程中动态修改负载（`powergrid.load["q_mvar"]`）

**实现**:

```python
class LoadChangeEvent(MapdnBaseEvent):
    def after_step(
        self,
        env: MMARLMapdnEnv,
        transition: MapdnStepTransition,
    ) -> None:
        params = self.params
        if params is None:
            return
        
        # 修改负载
        env.root_env.powergrid.load["q_mvar"] *= params.scale_factor
```

### LoadChangeParams

**位置**: `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/events/params.py`

**结构**:

```python
@dataclass
class LoadChangeParams(BaseEventParams):
    scale_factor: float = 1.0  # 负载缩放因子
```

---

## 指标系统

### 已实现的 Metrics

1. **VoltageDeviationMetric**: 电压偏差统计
   - 数据源: `env.root_env.powergrid.bus["vm_pu"]`

2. **ReactivePowerMetric**: 无功功率统计
   - 数据源: `env.root_env.powergrid.res_bus["q_mvar"]`

3. **LineLoadingMetric**: 线路负载统计
   - 数据源: `env.root_env.powergrid.line["loading_percent"]`

4. **VoltageViolationMetric**: 电压违规统计
   - 检查: `vm_pu` 是否超出 `[v_lower, v_upper]` 范围

5. **ControlActionMetric**: 控制动作统计
   - 数据源: `env.root_env.last_actions`

### Metric 注册

所有 Metrics 在 `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/__init__.py` 中注册：

```python
METRIC_REGISTRY["mapdn.voltage_deviation"] = VoltageDeviationMetric
METRIC_REGISTRY["mapdn.reactive_power"] = ReactivePowerMetric
METRIC_REGISTRY["mapdn.line_loading"] = LineLoadingMetric
METRIC_REGISTRY["mapdn.voltage_violation"] = VoltageViolationMetric
METRIC_REGISTRY["mapdn.control_action"] = ControlActionMetric
```

---

## 标准实验配置

### RunConfig

**位置**: `sources/new_arch/runs/251230/mapdn_baseline/config.py`

**使用方式**:

```python
@dataclass
class RunConfig(MapdnBaselineConfig):
    mode = RunMode.TRAIN

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MapdnBaselineEnv.run(cfg)
```

### 命令行使用

```bash
# 训练（默认模式）
uv run -m sources.new_arch.runs.251230.mapdn_baseline.config

# 评估
uv run -m sources.new_arch.runs.251230.mapdn_baseline.config mode=eval

# 渲染
uv run -m sources.new_arch.runs.251230.mapdn_baseline.config mode=render

# 命令行覆盖参数
uv run -m sources.new_arch.runs.251230.mapdn_baseline.config \
    env_cfg.scenario=case141_3min_final \
    env_cfg.max_cycles=500 \
    algo_cfg.algo.gamma=0.99 \
    wandb.project=my_project
```

---

## 使用指南

### 1. 基本训练

```bash
cd /root/proj/2507-multiwalker-harl
uv run -m sources.new_arch.runs.251230.mapdn_baseline.config
```

### 2. 自定义场景

```bash
uv run -m sources.new_arch.runs.251230.mapdn_baseline.config \
    env_cfg.scenario=case141_3min_final
```

### 3. 添加 Metrics

在配置文件中添加：

```python
env_cfg.metric_cfgs = [
    MetricSpec(
        name="voltage_deviation",
        impl_id="mapdn.voltage_deviation",
        params=VoltageDeviationParams(),
    ),
    # ... 其他 metrics
]
```

### 4. 添加 Events

```python
env_cfg.playbook_specs = [
    PlaybookSpec(
        name="load_change",
        events=[
            EventSpec(
                name="load_change",
                impl_id="mapdn.load_change",
                params=LoadChangeParams(scale_factor=1.2),
            ),
        ],
    ),
]
```

---

## 注意事项与限制

### 1. OmegaConf 序列化限制

**问题**: OmegaConf 在序列化时无法处理 `Literal` 类型注解

**影响**: 
- `MapdnEnvConfig` 中的 `voltage_barrier_type` 字段使用 `Literal` 类型
- 在 Hydra ConfigStore 注册时可能报错：`ValidationError: Unexpected type annotation: Literal[...]`

**解决方案**:
- Hydra 在运行时可能会处理（实际运行时可能正常）
- 如果遇到问题，可以考虑将 `Literal` 改为 `str` 类型

### 2. 默认 Metrics 设置

**问题**: 由于 OmegaConf 序列化限制，默认 metrics 不在初始化时自动设置

**影响**: 
- `MapdnBaselineEnvConfig` 的 `metric_cfgs` 默认为空列表
- 需要手动添加 metrics

**解决方案**:
- 通过命令行或配置文件手动添加 metrics
- 或调用 `get_default_metric_specs()` 方法获取默认 metrics

### 3. 数据路径配置

**关键**: `data_path` 必须包含 `scenario`

**实现**: 在 `to_harl_env_args()` 中自动拼接：
```python
data_path_with_scenario = f"{self.data_path}{self.scenario}"
```

### 4. 动作格式转换

**关键**: MAPDN 期望 `list[float]`，而不是 `ndarray`

**实现**: 在 `step()` 方法中转换：
```python
acts: list[float] = [float(action.flatten()[0]) for action in actions]
```

### 5. 奖励格式转换

**关键**: MAPDN 返回单个 reward，需要转换为共享 reward

**实现**: 
```python
total_reward: float = sum([dict_rewards[agent] for agent in self.agents])
rewards: list[list[float]] = [[total_reward]] * self.n_agents
```

---

## 参考资源

### 文档

- **MMARL README**: `packages/MMARL/README.md` - MMARL 框架完整文档
- **MultiWalker 示例**: `packages/MMARL/mmarl/framework/envs/multiwalker/` - 参考实现

### 关键文件

- **HARL MAPDN 实现**: `packages/HARL/harl/envs/mapdn/mapdn_env.py`
- **MAPDN 类型定义**: `packages/HARL/harl/envs/mapdn/mapdn_types.py`
- **原始事件**: `packages/HARL/harl/envs/mapdn/events/load_change.py`

### 配置示例

- **Gamma999 配置**: `packages/MMARL_custom/mmarl_custom/customized_envs/gamma999/` - 参考配置模式

---

## 迁移检查清单

- [x] HARL 接口层实现（`MapdnEnvInterface`）
- [x] MMARL 配置类（`MapdnEnvConfig`）
- [x] MMARL 环境类（`MMARLMapdnEnv`）
- [x] 事件系统迁移（`LoadChangeEvent`）
- [x] 指标系统实现（5 个 Metrics）
- [x] Playbook 基类（`MapdnBasePlaybook`）
- [x] CustomizedEnv 实现（`MapdnBaselineEnv`）
- [x] 标准实验配置（`RunConfig`）
- [x] 工厂类注册（`MapdnInterfaceFactory`）
- [x] 文档编写

---

## 后续改进建议

1. **解决 OmegaConf Literal 问题**: 考虑将 `Literal` 类型改为 `str`，或使用 OmegaConf 插件
2. **完善 Metrics**: 添加更多实用的 Metrics，如功率平衡、线路过载等
3. **扩展 Events**: 添加更多事件类型，如电压突变、线路故障等
4. **Playbook 实现**: 实现具体的 Playbook，组合多个事件形成完整测试场景
5. **性能优化**: 优化数据转换和访问性能
6. **测试覆盖**: 添加单元测试和集成测试

---

**文档结束**



















