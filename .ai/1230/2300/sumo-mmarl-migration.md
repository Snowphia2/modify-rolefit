# SUMO 环境迁移到 MMARL 框架完整文档

**创建日期**: 2024-12-30  
**创建时间**: 23:00  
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

本文档详细记录了将 SUMO（Simulation of Urban MObility）交通信号控制环境从 HARL 框架迁移到 MMARL（Multi-Modal Multi-Agent Reinforcement Learning）框架的完整过程。

### 迁移目标

- **HARL 接口层**: 将现有的 `PettingZooSumoEnv` 和 `SumoEnvironment` 环境集成到 MMARL 框架
- **MMARL 扩展层**: 实现 MMARL 特定的功能，包括事件、指标和 Playbook 系统
- **标准实验配置**: 创建标准化的实验配置，便于复现和扩展

### 迁移原则

1. **保持兼容性**: 保持与现有 HARL 实现的兼容性，不破坏原有功能
2. **遵循 MMARL 模式**: 参考 MultiWalker 和 MAPDN 环境的实现模式
3. **类型安全**: 使用类型提示和 dataclass 确保类型安全
4. **配置驱动**: 使用 Hydra 配置系统，支持命令行覆盖

---

## 架构设计

### 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    MMARL Framework                           │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         CustomizedEnv (SumoBaselineEnv)                │  │
│  │  ┌──────────────────────────────────────────────────┐ │  │
│  │  │      Entrypoint (Train/Eval/Render)             │ │  │
│  │  └──────────────────────────────────────────────────┘ │  │
│  └────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         MMARL Extension Layer                          │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐ │  │
│  │  │   Events     │  │   Metrics    │  │  Playbooks   │ │  │
│  │  │ LaneClose    │  │ WaitingTime  │  │   Base       │ │  │
│  │  │              │  │ QueueLength  │  │              │ │  │
│  │  │              │  │ AverageSpeed │  │              │ │  │
│  │  └──────────────┘  └──────────────┘  └──────────────┘ │  │
│  └────────────────────────────────────────────────────────┘  │
│  ┌────────────────────────────────────────────────────────┐  │
│  │         HARL Interface Layer                           │  │
│  │  ┌──────────────────────────────────────────────────┐ │  │
│  │  │      SumoEnvInterface (MMARLEnv)                 │ │  │
│  │  │  ┌────────────────────────────────────────────┐ │ │  │
│  │  │  │   PettingZooSumoEnv (HARL)                │ │ │  │
│  │  │  │  ┌──────────────────────────────────────┐ │ │ │  │
│  │  │  │  │   SumoEnvironment (SUMO-RL)         │ │ │ │  │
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
4. **原始环境层**: SUMO-RL 的原始 `SumoEnvironment` 环境

---

## 文件结构

### HARL 接口层

```
packages/MMARL/mmarl/framework/envs/sumo/
├── harl/
│   ├── __init__.py
│   └── sumo_interface.py          # SumoEnvInterface
└── mmarl/
    ├── __init__.py
    ├── config.py                   # SumoEnvConfig
    ├── mmarl_sumo_env.py           # MMARLSumoEnv
    ├── events/
    │   ├── __init__.py
    │   ├── base_event.py           # SumoBaseEvent
    │   ├── params.py               # LaneCloseParams
    │   └── lane_close_event.py    # LaneCloseEvent
    ├── metrics/
    │   ├── __init__.py
    │   ├── base_metric.py          # SumoBaseMetric
    │   ├── waiting_time_metric.py
    │   ├── queue_length_metric.py
    │   └── average_speed_metric.py
    └── playbooks/
        ├── __init__.py
        └── base_playbook.py        # SumoBasePlaybook
```

### CustomizedEnv 层

```
packages/MMARL_custom/mmarl_custom/customized_envs/sumo_baseline/
├── __init__.py                     # SumoBaselineEnv
├── exp_config.py                   # SumoBaselineConfig
└── entrypoint.py                   # Entrypoint classes
```

### 运行配置

```
sources/new_arch/runs/251230/sumo_baseline/
└── config.py                       # RunConfig
```

---

## 核心组件

### 1. SumoEnvInterface

**位置**: `packages/MMARL/mmarl/framework/envs/sumo/harl/sumo_interface.py`

**职责**: 将 HARL 的 `PettingZooSumoEnv` 封装为 MMARL 兼容的接口

**关键特性**:
- 继承 `MMARLEnv`，实现标准接口
- 处理动作格式转换（`ndarray` → `list[int]`，SUMO 使用离散动作）
- 处理奖励格式转换（单个 reward → 共享 reward）
- 管理截断逻辑（`max_cycles`）

**关键代码片段**:

```python
def step(self, actions: list[GeneralActionType]) -> StepReturnType:
    # 先更新 cur_step，再判断截断
    self.cur_step += 1
    
    # 转换 actions 格式（SUMO 使用离散动作）
    acts: list[int] = [int(action.flatten()[0]) for action in actions]
    
    # 调用 library_env.step
    obs, share_obs, rewards, dones, infos, avail_actions = self.library_env.step(acts)
    
    # 处理截断（max_cycles）
    if self.cur_step == self.max_cycles:
        for agent_idx in range(len(self.agents)):
            infos[agent_idx]["bad_transition"] = True
        dones = [True] * self.n_agents
    
    return (obs, share_obs, rewards, dones, infos, avail_actions)
```

### 2. SumoEnvConfig

**位置**: `packages/MMARL/mmarl/framework/envs/sumo/mmarl/config.py`

**职责**: 定义 SUMO 环境的所有配置参数

**关键特性**:
- 继承 `BaseEnvConfig`
- 包含所有 SUMO 环境参数（net_file、route_file、num_seconds、delta_time 等）
- 实现 `to_harl_env_args()` 方法，转换为 HARL 期望的格式
- **关键特性**: `max_cycles` 在 `__post_init__()` 中自动计算

**关键代码片段**:

```python
def __post_init__(self):
    """后处理：计算 max_cycles"""
    # SUMO 的 max_cycles 根据 num_seconds 和 delta_time 计算
    self.max_cycles = (self.num_seconds // self.delta_time) - 1

def to_harl_env_args(self) -> dict[str, Any]:
    env_args = {
        "net_file": self.net_file,
        "route_file": self.route_file,
        # ... 其他参数
        "virtual_display": tuple(self.virtual_display),  # 转换为 tuple
        # ...
    }
    return env_args
```

### 3. MMARLSumoEnv

**位置**: `packages/MMARL/mmarl/framework/envs/sumo/mmarl/mmarl_sumo_env.py`

**职责**: 组合 `SumoEnvInterface` 和 `EnhancedMMARLEnv`，提供完整的 MMARL 功能

**关键特性**:
- 多重继承：`MMARLSumoEnv(SumoEnvInterface, EnhancedMMARLEnv)`
- 确保正确的初始化顺序：`EnhancedMMARLEnv.__init__` 先于 `SumoEnvInterface.__init__`

---

## 配置系统

### SumoBaselineConfig

**位置**: `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_baseline/exp_config.py`

**结构**:

```python
@dataclass
class SumoBaselineConfig(HydraRunConfig):
    # 类变量：配置类型
    _train_algo_cfg_cls: ClassVar = SumoBaselineTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = SumoBaselineEvalAlgoConfig
    _env_id: ClassVar = EnvId.SUMO
    _algo_id: ClassVar = AlgoId.MAPPO
    
    # 实例属性：配置值
    env_cfg: SumoBaselineEnvConfig = field(default_factory=SumoBaselineEnvConfig)
    train_algo_cfg: SumoBaselineTrainAlgoConfig = field(...)
    eval_algo_cfg: SumoBaselineEvalAlgoConfig = field(...)
    wandb: WandbConfig = field(...)
    checkpoint: CheckpointConfig = field(...)
```

### SumoBaselineEnvConfig

**默认配置**:
- `net_file`: `"packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4.net.xml"`
- `route_file`: `"packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4_1.rou.xml"`
- `num_seconds`: `3000`
- `delta_time`: `5`
- `max_cycles`: 自动计算为 `(num_seconds // delta_time) - 1 = 599`

---

## 事件系统迁移

### 设计原则

将 SUMO 的原始事件（如 `LaneCloseEventManager`）迁移为 MMARL 标准事件。

### LaneCloseEvent

**位置**: `packages/MMARL/mmarl/framework/envs/sumo/mmarl/events/lane_close_event.py`

**功能**: 在环境运行过程中动态关闭车道（`sumo.lane.setDisallowed()`）

**实现**:

```python
class LaneCloseEvent(SumoBaseEvent):
    def after_step(
        self,
        env: MMARLSumoEnv,
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        params = self.params
        if params is None:
            return
        
        # 获取 traci 对象
        sumo = env.root_env.sumo
        
        # 关闭车道
        sumo.lane.setDisallowed(params.lane_id, ["all"])
        
        # 处理受影响的车辆
        vehicle_ids = sumo.vehicle.getIDList()
        for vehId in vehicle_ids:
            route = sumo.vehicle.getRoute(vehId)
            if "A2B2" in route:
                waiting_time = sumo.vehicle.getWaitingTime(vehId)
                if waiting_time > params.waiting_time_threshold:
                    sumo.vehicle.remove(vehId)
                else:
                    sumo.vehicle.rerouteEffort(vehId)
```

### LaneCloseParams

**位置**: `packages/MMARL/mmarl/framework/envs/sumo/mmarl/events/params.py`

**结构**:

```python
@dataclass
class LaneCloseParams(BaseEventParams):
    lane_id: str = "A2B2_1"  # 要关闭的车道 ID
    waiting_time_threshold: float = 100.0  # 等待时间阈值（秒）
    trigger_step: int | None = None  # 触发步数（None 表示立即触发）
```

---

## 指标系统

### 已实现的 Metrics

1. **WaitingTimeMetric**: 等待时间统计
   - 数据源: `env.root_env.sumo.vehicle.getWaitingTime(vehId)`
   - 返回: 所有车辆平均等待时间

2. **QueueLengthMetric**: 队列长度统计
   - 数据源: `env.root_env.sumo.lane.getLastStepVehicleNumber(lane_id)`
   - 返回: 所有信号灯平均队列长度

3. **AverageSpeedMetric**: 平均车速统计
   - 数据源: `env.root_env.sumo.vehicle.getSpeed(vehId)`
   - 返回: 所有车辆平均速度

### Metric 注册

所有 Metrics 在 `packages/MMARL/mmarl/framework/envs/sumo/mmarl/metrics/__init__.py` 中注册：

```python
METRIC_REGISTRY["sumo.waiting_time"] = WaitingTimeMetric
METRIC_REGISTRY["sumo.queue_length"] = QueueLengthMetric
METRIC_REGISTRY["sumo.average_speed"] = AverageSpeedMetric
```

---

## 标准实验配置

### RunConfig

**位置**: `sources/new_arch/runs/251230/sumo_baseline/config.py`

**使用方式**:

```python
@dataclass
class RunConfig(SumoBaselineConfig):
    mode = RunMode.TRAIN

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    SumoBaselineEnv.run(cfg)
```

### 命令行使用

```bash
# 训练（默认模式）
uv run -m sources.new_arch.runs.251230.sumo_baseline.config

# 评估
uv run -m sources.new_arch.runs.251230.sumo_baseline.config mode=eval

# 渲染
uv run -m sources.new_arch.runs.251230.sumo_baseline.config mode=render

# 命令行覆盖参数
uv run -m sources.new_arch.runs.251230.sumo_baseline.config \
    env_cfg.net_file="packages/SUMO/sumo_rl/nets/simple/simple.net.xml" \
    env_cfg.route_file="packages/SUMO/sumo_rl/nets/simple/simple.rou.xml" \
    env_cfg.num_seconds=5000 \
    algo_cfg.algo.gamma=0.99 \
    wandb.project=my_project
```

---

## 使用指南

### 1. 基本训练

```bash
cd /root/proj/2507-multiwalker-harl
uv run -m sources.new_arch.runs.251230.sumo_baseline.config
```

### 2. 自定义场景

```bash
uv run -m sources.new_arch.runs.251230.sumo_baseline.config \
    env_cfg.net_file="packages/SUMO/sumo_rl/nets/simple/simple.net.xml" \
    env_cfg.route_file="packages/SUMO/sumo_rl/nets/simple/simple.rou.xml"
```

### 3. 添加 Metrics

在配置文件中添加：

```python
env_cfg.metric_cfgs = [
    MetricSpec(
        name="waiting_time",
        impl_id="sumo.waiting_time",
        params=WaitingTimeParams(),
    ),
    # ... 其他 metrics
]
```

### 4. 添加 Events

```python
env_cfg.playbook_specs = [
    PlaybookSpec(
        name="lane_close",
        impl_cls=DefaultPlaybook,
        params=None,
        events=[
            EventSpec(
                name="lane_close",
                impl_id="sumo.lane_close",
                params=LaneCloseParams(lane_id="A2B2_1", trigger_step=100),
            ),
        ],
    ),
]
```

---

## 注意事项与限制

### 1. 动作空间处理

**关键**: SUMO 使用**离散动作空间** (Discrete)，与 MAPDN 的连续动作不同

**实现**: 在 `step()` 方法中转换：
```python
acts: list[int] = [int(action.flatten()[0]) for action in actions]
```

### 2. max_cycles 计算

**关键**: SUMO 的 max_cycles 根据 `num_seconds` 和 `delta_time` 计算

**实现**: 在 `SumoEnvConfig.__post_init__()` 中自动计算：
```python
self.max_cycles = (self.num_seconds // self.delta_time) - 1
```

### 3. root_env 访问

**关键**: SUMO 的环境层次较深，需要通过 `library_env._get_real_env()` 获取

**实现**: 
```python
root_env: SumoEnvironment = library_env._get_real_env()
sumo = root_env.sumo  # traci 对象
```

### 4. virtual_display 处理

**关键**: `virtual_display` 需要转换为 tuple（参考原实现）

**实现**: 在 `to_harl_env_args()` 中转换：
```python
env_args["virtual_display"] = tuple(self.virtual_display)
```

### 5. Metrics 数据源

**关键**: 所有 Metrics 直接从 `root_env` 获取数据，不依赖 `infos`

**实现**: 
- **traci API**: `env.root_env.sumo` (即 `traci` 对象)
- **traffic_signals**: `env.root_env.traffic_signals` (dict)
- **vehicle API**: `env.root_env.sumo.vehicle.*`

---

## 参考资源

### 文档

- **MMARL README**: `packages/MMARL/README.md` - MMARL 框架完整文档
- **MultiWalker 示例**: `packages/MMARL/mmarl/framework/envs/multiwalker/` - 参考实现
- **MAPDN 迁移文档**: `.ai/1230/1806/mapdn-mmarl-migration.md` - 参考迁移模式

### 关键文件

- **HARL SUMO 实现**: `packages/HARL/harl/envs/sumo/pettingzoo_sumo_env.py`
- **SUMO-RL 环境**: `packages/SUMO/sumo_rl/environment/env.py`
- **原始事件**: `packages/HARL/harl/envs/sumo/events/lane_closed.py`

### 配置示例

- **MAPDN 配置**: `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_baseline/` - 参考配置模式

---

## 迁移检查清单

- [x] HARL 接口层实现（`SumoEnvInterface`）
- [x] MMARL 配置类（`SumoEnvConfig`）
- [x] MMARL 环境类（`MMARLSumoEnv`）
- [x] 事件系统迁移（`LaneCloseEvent`）
- [x] 指标系统实现（3 个基础 Metrics）
- [x] Playbook 基类（`SumoBasePlaybook`）
- [x] CustomizedEnv 实现（`SumoBaselineEnv`）
- [x] 标准实验配置（`RunConfig`）
- [x] 工厂类注册（`SumoInterfaceFactory`）
- [x] 文档编写

---

## 后续改进建议

1. **扩展 Events**: 添加更多事件类型，如流量突增、信号灯故障等
2. **完善 Metrics**: 添加更多实用的 Metrics，如通行量、系统效率等
3. **Playbook 实现**: 实现具体的 Playbook，组合多个事件形成完整测试场景
4. **性能优化**: 优化数据转换和访问性能
5. **测试覆盖**: 添加单元测试和集成测试

---

**文档结束**

