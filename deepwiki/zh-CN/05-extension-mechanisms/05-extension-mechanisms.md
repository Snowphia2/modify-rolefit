# 扩展机制

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面时的上下文：

- [.cursor/plans/dataclass-kwargs-c430929f.plan.md](/.cursor/plans/dataclass-kwargs-c430929f.plan.md)
- [packages/MMARL/mmarl/framework/core/__init__.py](/packages/MMARL/mmarl/framework/core/__init__.py)
- [packages/MMARL/mmarl/framework/core/configs.py](/packages/MMARL/mmarl/framework/core/configs.py)
- [packages/MMARL/mmarl/framework/core/env/__init__.py](/packages/MMARL/mmarl/framework/core/env/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py)
- [packages/MMARL/mmarl/framework/core/env/env_id.py](/packages/MMARL/mmarl/framework/core/env/env_id.py)
- [packages/MMARL/mmarl/framework/core/env/events/__init__.py](/packages/MMARL/mmarl/framework/core/env/events/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/events/base_event.py](/packages/MMARL/mmarl/framework/core/env/events/base_event.py)
- [packages/MMARL/mmarl/framework/core/env/metrics/__init__.py](/packages/MMARL/mmarl/framework/core/env/metrics/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py)
- [packages/MMARL/mmarl/framework/core/env/playbooks/__init__.py](/packages/MMARL/mmarl/framework/core/env/playbooks/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py](/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/grouped_package_angle_metric.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/grouped_package_angle_metric.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py)

</details>



## 目的与范围

本文档描述了 **可扩展性系统**，该系统允许将自定义行为注入到 MMARL 环境中，而无需修改核心环境代码。框架提供了三种互补机制：**指标**（数据收集器）、**事件**（原子动作）以及 **剧本**（场景编排器）。这些钩子通过 `EnhancedMMARLEnv` 集成，并在环境执行期间的特定生命周期点被调用。

关于每种机制的详细实现，请参见：
- 指标实现：[5.1](#5.1)
- 事件与剧本实现：[5.2](#5.2)
- 课程学习模式：[5.3](#5.3)
- 评估网格模式：[5.4](#5.4)

关于更广泛的环境系统上下文，请参见 [2.5](#2.5)（环境接口系统）与 [2.6](#2.6)（增强环境系统）。

## 系统概览

扩展机制架构实现了三个设计目标：

1. **关注点分离**：环境专注于领域仿真逻辑；研究代码（课程策略、扰动场景、指标）被隔离在钩子实现中
2. **声明式配置**：钩子通过 `*Spec` 数据类进行指定（例如 `MetricSpec`、`EventSpec`、`PlaybookSpec`），并支持完整的 Hydra 序列化
3. **可复用性**：在可能的情况下，钩子实现与环境无关，在全局注册表中注册，并可在不同环境之间复用

### 三种钩子类型

| 钩子类型 | 用途 | 生命周期点 | 注册表 |
|-----------|---------|------------------|----------|
| **指标** | 数据收集与统计计算 | `after_step`、`on_episode_end` | `METRIC_REGISTRY` |
| **事件** | 原子级环境修改 | `on_reset`、`before_step`、`after_step` | `EVENT_REGISTRY` |
| **剧本** | 场景编排与配置覆写 | `on_reset`、`before_step`、`after_step`、`apply_config_override` | `PLAYBOOK_REGISTRY` |

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1)、[/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1)、[/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1)

## 架构与生命周期集成

### 钩子编排图

```mermaid
graph TB
    subgraph "Configuration Layer"
        EnvConfig["BaseEnvConfig"]
        MetricSpecs["metric_cfgs: list[MetricSpec]"]
        PlaybookSpecs["playbook_specs: list[PlaybookSpec]"]
    end
    
    subgraph "Environment Layer"
        Interface["MultiWalkerEnvInterface<br/>(or MapdnEnvInterface, etc.)"]
        Enhanced["EnhancedMMARLEnv<br/>Hook Orchestrator"]
        Concrete["MMARLMultiWalkerEnv<br/>Concrete Implementation"]
    end
    
    subgraph "Hook Registries"
        MetricRegistry["METRIC_REGISTRY<br/>{impl_id → BaseMetric}"]
        EventRegistry["EVENT_REGISTRY<br/>{impl_id → BaseEvent}"]
        PlaybookRegistry["PLAYBOOK_REGISTRY<br/>{impl_id → BasePlaybook}"]
    end
    
    subgraph "Hook Instances"
        Metrics["_metrics: list[BaseMetric]"]
        Events["_events: list[BaseEvent]"]
        Playbooks["_playbooks: list[BasePlaybook]"]
    end
    
    EnvConfig --> MetricSpecs
    EnvConfig --> PlaybookSpecs
    
    MetricSpecs --> MetricRegistry
    PlaybookSpecs --> PlaybookRegistry
    PlaybookSpecs --> EventRegistry
    
    MetricRegistry --> Metrics
    EventRegistry --> Events
    PlaybookRegistry --> Playbooks
    
    Metrics --> Enhanced
    Events --> Enhanced
    Playbooks --> Enhanced
    
    Interface --> Concrete
    Enhanced --> Concrete
    
    Concrete -.implements.-> Interface
    Concrete -.inherits.-> Enhanced
```

**来源**：[/packages/MMARL/mmarl/framework/core/configs.py#L371](/packages/MMARL/mmarl/framework/core/configs.py#L371)、[/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L1](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L1)、[/packages/MMARL/mmarl/framework/core/env/__init__.py#L1](/packages/MMARL/mmarl/framework/core/env/__init__.py#L1)

### 生命周期钩子调用顺序

```mermaid
sequenceDiagram
    participant Runner as HARL Runner
    participant Env as MMARLMultiWalkerEnv
    participant Enhanced as EnhancedMMARLEnv
    participant Playbook as BasePlaybook
    participant Event as BaseEvent
    participant Metric as BaseMetric
    participant Interface as MultiWalkerEnvInterface
    
    Note over Runner,Interface: Reset Phase
    Runner->>Env: reset()
    Env->>Enhanced: (super) reset()
    Enhanced->>Playbook: apply_config_override(env_cfg)
    Playbook-->>Enhanced: modified env_cfg
    Enhanced->>Interface: reset()
    Interface-->>Enhanced: obs, share_obs, avail
    Enhanced->>Playbook: on_reset(env, ctx)
    Enhanced->>Event: on_reset(env, ctx)
    Enhanced-->>Env: obs, share_obs, avail
    Env-->>Runner: obs, share_obs, avail
    
    Note over Runner,Interface: Step Phase
    Runner->>Env: step(actions)
    Env->>Enhanced: (super) step(actions)
    Enhanced->>Playbook: before_step(env, actions, ctx)
    Enhanced->>Event: before_step(env, actions, ctx)
    Enhanced->>Interface: step(actions)
    Interface-->>Enhanced: transition tuple
    Enhanced->>Playbook: after_step(env, transition, ctx)
    Enhanced->>Event: after_step(env, transition, ctx)
    Enhanced->>Metric: step(transition)
    Metric->>Metric: after_step(transition)
    Metric->>Metric: _data.append(value)
    Enhanced-->>Env: transition tuple
    Env-->>Runner: transition tuple
    
    Note over Runner,Interface: Episode End
    Runner->>Env: (episode done)
    Env->>Enhanced: _on_episode_end()
    Enhanced->>Metric: on_episode_end(episode_stats)
    Enhanced->>Metric: compute_statistics()
    Metric-->>Enhanced: statistics dict
```

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L203](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L203)、[/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46)、[/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48)

## 注册表模式

所有钩子类型都使用 **注册表模式**，将字符串标识符映射到实现类。这使得可以通过 Hydra 进行声明式配置，并支持在无需修改代码的情况下进行运行时扩展。

### 注册表结构

```mermaid
graph LR
    subgraph "Spec Configuration"
        Spec["MetricSpec/EventSpec/PlaybookSpec"]
        SpecName["name: str"]
        SpecImplId["impl_id: str"]
        SpecParams["params: BaseParams | None"]
    end
    
    subgraph "Registry Lookup"
        Registry["METRIC_REGISTRY /<br/>EVENT_REGISTRY /<br/>PLAYBOOK_REGISTRY"]
        ImplClass["Implementation Class"]
    end
    
    subgraph "Instance Construction"
        Build["spec.build()"]
        ResolveOverride["resolve_class(cls)"]
        Instance["Hook Instance"]
    end
    
    Spec --> SpecName
    Spec --> SpecImplId
    Spec --> SpecParams
    
    SpecImplId --> Registry
    Registry --> ImplClass
    
    Spec --> Build
    Build --> ResolveOverride
    ResolveOverride --> ImplClass
    ImplClass --> Instance
    SpecParams --> Instance
```

**注册表定义示例**：

```python
# From base_metric.py:538
METRIC_REGISTRY: dict[str, Type[BaseMetric]] = {}

# From base_event.py:156
EVENT_REGISTRY: dict[str, Type[BaseEvent]] = {}

# From base_playbook.py:188
PLAYBOOK_REGISTRY: dict[str, Type[BasePlaybook]] = {}
```

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L534](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L534)、[/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L152](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L152)、[/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L184](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L184)

### Spec 到实例的构建

每个 `*Spec` 数据类都提供一个 `build()` 方法，该方法会：

1. 使用 `impl_id` 在注册表中查找实现类
2. 通过 `resolve_class()` 解析类覆写（如果存在）
3. 构造一个实例，并将 `params` 传递给构造函数
4. 返回完全初始化的钩子实例

**指标构建示例**：

```python
# From base_metric.py:491-531
def build(self) -> BaseMetric:
    # Check ID registration
    if self.impl_id not in METRIC_REGISTRY:
        raise ValueError(f"Metric '{self.impl_id}' not found.")
    
    # Get class and resolve override
    cls = METRIC_REGISTRY[self.impl_id]
    resolved_cls = resolve_class(cls)
    
    # Build base metric instance
    if self.params is None:
        base_metric = resolved_cls()
    else:
        base_metric = resolved_cls(self.params)
    
    # Wrap with GroupedMetricAdapter if grouped_params provided
    if self.grouped_params is not None:
        return GroupedMetricAdapter(
            inner_metric=base_metric,
            grouped_params=self.grouped_params,
            name=self.name,
        )
    
    return base_metric
```

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491)、[/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L120](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L120)、[/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L160](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L160)

## 配置方法

钩子在 `BaseEnvConfig` 子类中进行配置，并通过 `EnhancedMMARLEnv` 初始化流程传递给环境。

### 配置流程图

```mermaid
graph TD
    subgraph "Configuration Definition"
        ConfigPy["config.py<br/>Hydra @dataclass"]
        EnvCfg["MultiWalkerEnvConfig<br/>extends BaseEnvConfig"]
        MetricCfgs["metric_cfgs: list[MetricSpec]"]
        PlaybookCfgs["playbook_specs: list[PlaybookSpec]"]
    end
    
    subgraph "Environment Creation"
        Factory["BaseInterfaceFactory"]
        DictToConfig["_dict_to_config()"]
        EnvArgs["env_args: dict"]
        SpecialKeys["_mmarl_metric_cfgs<br/>_mmarl_playbook_specs"]
    end
    
    subgraph "Hook Instantiation"
        Enhanced["EnhancedMMARLEnv.__init__()"]
        BuildMetrics["for spec in metric_cfgs:<br/>  spec.build()"]
        BuildPlaybooks["for spec in playbook_specs:<br/>  spec.build()"]
        GetEvents["for pb in playbooks:<br/>  pb.get_events()"]
    end
    
    ConfigPy --> EnvCfg
    EnvCfg --> MetricCfgs
    EnvCfg --> PlaybookCfgs
    
    EnvCfg --> Factory
    Factory --> DictToConfig
    DictToConfig --> EnvArgs
    EnvArgs --> SpecialKeys
    
    SpecialKeys --> Enhanced
    Enhanced --> BuildMetrics
    Enhanced --> BuildPlaybooks
    BuildPlaybooks --> GetEvents
```**BaseEnvConfig 中的关键配置字段**：

```python
# From configs.py:372-386
@dataclass
class BaseEnvConfig(ABC):
    metric_cfgs: list[MetricSpec] = field(default_factory=list)
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)
    eval_playbook_specs: list[PlaybookSpec] | None = None
    summary_specs: list[SummarySpec] = field(default_factory=list)
```

**来源**：[/packages/MMARL/mmarl/framework/core/configs.py#L372](/packages/MMARL/mmarl/framework/core/configs.py#L372), [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L32](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L32)

### 特殊元数据通道

框架使用带有 `_mmarl_` 前缀的特殊字典键，通过 HARL `env_args` 接口传递 hook 规范：

| 键 | 类型 | 用途 |
|-----|------|---------|
| `_mmarl_metric_cfgs` | `list[MetricSpec]` | 要实例化的指标规范 |
| `_mmarl_playbook_specs` | `list[PlaybookSpec]` | 要实例化的剧本规范 |
| `_mmarl_env_cfg` | `BaseEnvConfig` | 完整环境配置（用于重建） |

这些键会在环境创建期间被提取，并用于实例化 hooks：

```python
# Pattern used in BaseInterfaceFactory (not shown in files, but implied)
metric_cfgs = env_args.get("_mmarl_metric_cfgs", [])
playbook_specs = env_args.get("_mmarl_playbook_specs", [])

# Pass to EnhancedMMARLEnv
env = MMARLMultiWalkerEnv(
    cfg=env_cfg,
    playbook_specs=playbook_specs,
    metric_cfgs=metric_cfgs,
)
```

**来源**：[/packages/MMARL/mmarl/framework/core/configs.py#L405](/packages/MMARL/mmarl/framework/core/configs.py#L405)

## 多重继承集成

具体的环境实现使用**多重继承**将领域特定逻辑与 hook 功能结合起来：

```mermaid
graph BT
    MMARLEnv["MMARLEnv<br/>(Abstract Base)"]
    Interface["MultiWalkerEnvInterface<br/>(Domain Logic)"]
    Enhanced["EnhancedMMARLEnv<br/>(Hook System)"]
    Concrete["MMARLMultiWalkerEnv<br/>(Final Implementation)"]
    
    Interface --> MMARLEnv
    Enhanced --> MMARLEnv
    Concrete --> Interface
    Concrete --> Enhanced
    
    style MMARLEnv fill:#f9f9f9
    style Interface fill:#e6f3ff
    style Enhanced fill:#e6ffe6
    style Concrete fill:#fff0e6
```

**具体实现模式**：

```python
# From mmarl_multiwalker_env.py:21-51
@final
class MMARLMultiWalkerEnv(MultiWalkerEnvInterface, EnhancedMMARLEnv):
    """
    MMARLMultiWalkerEnv: Combines domain logic with hook functionality
    
    MRO: MMARLMultiWalkerEnv -> MultiWalkerEnvInterface 
         -> EnhancedMMARLEnv -> MMARLEnv
    """
    
    def __init__(
        self,
        cfg: "MultiWalkerEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ):
        # 1. Initialize hook system (no super().__init__() call)
        EnhancedMMARLEnv.__init__(self, playbook_specs, metric_cfgs)
        
        # 2. Initialize domain logic (calls MMARLEnv.__init__())
        MultiWalkerEnvInterface.__init__(self, cfg)
```

**关键设计决策**：`EnhancedMMARLEnv.__init__()` **不会**调用 `super().__init__()`，以避免对基础 `MMARLEnv` 类的重复初始化。领域接口类（`MultiWalkerEnvInterface`）负责调用 `MMARLEnv.__init__()`。

**来源**：[/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L20](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L20), [/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py#L31](/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py#L31)

## Hook 数据结构

### StepTransition

`StepTransition` 数据类封装了单次环境 step 的所有数据，为指标和事件提供类型安全的访问：

```python
# From base_metric.py:134-149
@dataclass
class StepTransition:
    observations: list[GeneralObsType]
    share_observations: list[GeneralShareObservationType]
    rewards: list[list[float]]
    dones: list[bool]
    infos: list[dict[str, Any]]
    action_available: list[ActionAvailableType] | None
    env: "MMARLEnv"  # Direct access to environment instance
```

**关键特性**：`env` 字段提供对环境实例的直接访问，使 hooks 能够查询内部状态（例如 MultiWalker 的 `env.root_env.package.angle`）。

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L134](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L134)

### 上下文字典

Hooks 接收包含随生命周期阶段变化的上下文信息的 `ctx: dict[str, Any]` 参数：

**Reset 上下文**：
- `env_rank`：VecEnv 中的环境 rank
- 环境特定的 reset 参数

**Step 上下文**：
- `step`：当前步数
- `env_rank`：环境 rank
- 阶段特定数据（例如 MultiWalker 的 `current_angle`、`current_slope_length`）

**Episode 结束上下文**：
- Episode 统计信息（成功、失败原因等）
- 聚合后的指标

**来源**：[/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L63](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L63), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L92](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L92)

## 组合：剧本包含事件

剧本实现了一种**组合模式**，其中高层场景生成事件列表：

```mermaid
graph TB
    subgraph "Playbook Layer"
        Curriculum["CurriculumPlaybook<br/>Staged Learning Strategy"]
        Grid["GridPlaybook<br/>Parameter Sweep"]
    end
    
    subgraph "Event Generation"
        GetEvents["get_events() → list[EventSpec]"]
    end
    
    subgraph "Event Layer"
        LoadAdd["LoadAddEvent<br/>Ramp Profile"]
        Outage["OutageEvent<br/>Agent Capacity Reduction"]
        Surge["SurgeEvent<br/>Traffic Injection"]
        LaneClose["LaneCloseEvent<br/>Road Closure"]
    end
    
    Curriculum --> GetEvents
    Grid --> GetEvents
    
    GetEvents --> LoadAdd
    GetEvents --> Outage
    GetEvents --> Surge
    GetEvents --> LaneClose
    
    style Curriculum fill:#e6f3ff
    style Grid fill:#e6f3ff
    style LoadAdd fill:#ffe6e6
    style Outage fill:#ffe6e6
    style Surge fill:#ffe6e6
    style LaneClose fill:#ffe6e6
```

**剧本事件生成示例**：

```python
# Pattern from base_playbook.py:68-78
class BasePlaybook(ABC):
    @abstractmethod
    def get_events(self) -> list["EventSpec"]:
        """
        Generate event specifications for this playbook.
        
        Example:
            return [
                EventSpec(name="load_add", impl_id="mapdn.load_add", params=...),
                EventSpec(name="outage", impl_id="mapdn.outage", params=...),
            ]
        """
        pass
```

**设计收益**：
- **可复用性**：简单事件（负载变化、故障）可在剧本之间复用
- **组合**：复杂场景（课程学习）通过组合简单事件实现
- **声明式**：事件生成是声明式的（返回规范列表）

**来源**：[/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L68](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L68)

## 参数配置层级

所有 hook 类型都使用统一的参数配置模式：

```mermaid
graph TB
    BaseParams["BaseParams<br/>(Empty Base)"]
    
    MetricParams["BaseMetricParams<br/>(Metric Base)"]
    EventParams["BaseEventParams<br/>(Event Base)"]
    PlaybookParams["BasePlaybookParams<br/>(Playbook Base)"]
    
    RankGroupedParams["RankGroupedMetricParams<br/>groups: list[RankGroup]<br/>include_overall: bool"]
    TimeSeriesParams["TimeSeriesMetricParams<br/>window_size: int"]
    
    LoadAddParams["LoadAddParams<br/>ramp_start_step: int<br/>ramp_end_step: int"]
    OutageParams["OutageParams<br/>outage_step: int<br/>affected_agents: list[int]"]
    
    CurriculumParams["CurriculumParams<br/>stages: list[Stage]<br/>progression_logic: str"]
    GridParams["GridParams<br/>parameter_ranges: dict"]
    
    BaseParams --> MetricParams
    BaseParams --> EventParams
    BaseParams --> PlaybookParams
    
    MetricParams --> RankGroupedParams
    MetricParams --> TimeSeriesParams
    
    EventParams --> LoadAddParams
    EventParams --> OutageParams
    
    PlaybookParams --> CurriculumParams
    PlaybookParams --> GridParams
```

**参数基类**：

```python
# From base_metric.py:57-78
@dataclass
class BaseParams:
    """Base for all param configs"""
    pass

@dataclass
class BaseMetricParams(BaseParams):
    """Base for metric params"""
    pass
```

**具体参数示例（分组指标）**：

```python
# From base_metric.py:82-103
@dataclass
class RankGroup:
    name: str  # e.g., "small", "large"
    ranks: list[int]  # e.g., [0, 1, 2, 3, 4]

@dataclass
class RankGroupedMetricParams(BaseMetricParams):
    groups: list[RankGroup] = field(default_factory=list)
    include_overall: bool = True
```

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L57](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L57), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L29](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L29), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L31](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L31)

## 统计配置

指标使用灵活的 `StatisticsConfig` 系统来指定要计算哪些统计量：

```python
# From base_metric.py:106-131
@dataclass
class StatisticsConfig:
    # Statistics to compute
    choices: list[str] = field(default_factory=lambda: [
        "cnt", "avg", "sum", 
        "freq_distribute", "freq_larger_than"
    ])
    
    # Frequency distribution parameters
    freq_distribute_args: dict[str, Any] = field(default_factory=dict)
    freq_larger_than_args: dict[str, Any] = field(default_factory=dict)
    freq_larger_than_percentage_args: dict[str, Any] = field(default_factory=dict)
    
    # Key prefix (defaults to metric name)
    key_name: Optional[str] = None
```

**由 `statistics_dicts()` 函数计算的统计量**：

| 选项 | 输出键 | 描述 |
|--------|------------|-------------|
| `"cnt"` | `{key_name}_cnt` | 数据点数量 |
| `"avg"` | `{key_name}_avg` | 均值 |
| `"sum"` | `{key_name}_sum` | 数值之和 |
| `"std"` | `{key_name}_std` | 标准差 |
| `"var"` | `{key_name}_var` | 方差 |
| `"freq_distribute"` | `{key_name}_0_to_5: count` | 分箱频率 |
| `"freq_larger_than"` | `{key_name} > 5: count` | 超过阈值的计数 |
| `"freq_larger_than_percentage"` | `{key_name} > 5%: 0.42` | 超过阈值的百分比 |

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L106](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L106), [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L242](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L242)

## 覆写 系统集成

扩展机制与**override 系统**集成，以支持运行时类替换：

```mermaid
graph LR
    Spec["MetricSpec<br/>impl_id='multiwalker.package_angle'"]
    Registry["METRIC_REGISTRY<br/>['multiwalker.package_angle']"]
    OrigClass["PackageAngleMetric"]
    OverrideMarker["@override_candidate"]
    ResolveClass["resolve_class(cls)"]
    FinalClass["Enhanced PackageAngleMetric<br/>(if override exists)"]
    
    Spec --> Registry
    Registry --> OrigClass
    OrigClass --> OverrideMarker
    OverrideMarker --> ResolveClass
    ResolveClass --> FinalClass
```

**build() 方法中的 覆写 解析**：

```python
# From base_metric.py:507-510
cls = METRIC_REGISTRY[self.impl_id]
resolved_cls = resolve_class(cls)  # Checks for overrides
base_metric = resolved_cls(self.params)
```

这使得实验可以在不修改已注册的类或配置文件的情况下替换 hook 实现。有关 override 系统的详细信息，请参见 [2.4](#2.4)。

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491), [/packages/MMARL/mmarl/framework/core/override.py](/packages/MMARL/mmarl/framework/core/override.py)（隐含）

## 分组指标适配器模式

框架提供了两种实现分组（基于 rank）指标的方法：

### 方法 1：继承 RankGroupedMetric（遗留）

```python
# From grouped_package_angle_metric.py:50-130
class GroupedPackageAngleMetric(RankGroupedMetric, MultiWalkerBaseMetric):
    def __init__(
        self,
        params: GroupedPackageAngleParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "package_angle",
    ):
        RankGroupedMetric.__init__(self, params, statistics_config, name)
    
    def after_step(self, transition) -> float | None:
        # Same implementation as ungrouped version
        return abs(transition.env.root_env.package.angle / 3.14 * 180)
```

### 方法 2：GroupedMetricAdapter（推荐）

```python
# Configuration approach using MetricSpec
MetricSpec(
    name="package_angle",
    impl_id="multiwalker.package_angle",  # Base metric
    grouped_params=RankGroupedMetricParams(
        groups=[
            RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
            RankGroup(name="large", ranks=[6, 7, 8, 9]),
        ],
        include_overall=True,
    ),
)
```

`GroupedMetricAdapter` 包装器会自动：
1. 根据 `env_rank` 将数据路由到相应分组
2. 为每个分组计算独立统计量
3. 可选地包含总体统计量
4. 生成分组结果键（例如 `package_angle_small_avg`、`package_angle_large_avg`）**Adapter 模式的优势**：
- **无代码重复**：使用任何现有指标并进行分组
- **声明式**：通过配置文件中的 `grouped_params` 配置分组
- **可复用**：同一个 adapter 适用于所有指标类型

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491), [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/grouped_package_angle_metric.py#L1](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/grouped_package_angle_metric.py#L1)

## 示例：完整的指标实现

下面是一个完整示例，展示如何实现并注册一个自定义指标：

```python
# 1. Define parameters
@dataclass
class PackageAngleParams(BaseMetricParams):
    # No additional parameters needed
    pass

# 2. Implement metric
class PackageAngleMetric(BaseMetric):
    wandb_summary = WandbSummaryType.MAX  # Track max angle
    preserve_on_reset = True  # Keep data across episodes
    
    def after_step(self, transition: StepTransition) -> float | None:
        # Extract package angle from environment
        package = transition.env.root_env.package
        if package is None:
            return None
        
        # Convert radians to degrees
        angle_deg = package.angle / 3.14 * 180
        return abs(angle_deg)
    
    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        # No special episode-end logic needed
        pass

# 3. Register metric
METRIC_REGISTRY["multiwalker.package_angle"] = PackageAngleMetric

# 4. Configure in environment config
env_cfg = MultiWalkerEnvConfig(
    metric_cfgs=[
        MetricSpec(
            name="package_angle",
            impl_id="multiwalker.package_angle",
            params=PackageAngleParams(),
        ),
    ],
)
```

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156)

## 环境特定的基类

环境可以提供基类，通过提供类型提示和工具方法来简化指标实现：

```python
# Pattern for environment-specific metric base
class MultiWalkerBaseMetric(BaseMetric):
    """Base class for MultiWalker metrics with type hints"""
    
    def after_step(
        self, 
        transition: MultiWalkerStepTransition  # Typed!
    ) -> float | None:
        pass

# Type alias with environment-specific root_env type
@dataclass
class MultiWalkerStepTransition:
    # ... same fields as StepTransition ...
    env: MMARLMultiWalkerEnv  # Specific environment type!
```

该模式提供：
- **类型安全**：IDE 对 `transition.env.root_env` 字段的自动补全
- **文档**：清晰表明该指标支持哪个环境
- **验证**：如果指标用于错误的环境，会出现类型错误

**来源**：[/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/base_metric.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/base_metric.py)（从用法中隐含）

## 关键设计原则

### 1. 消除特殊情况

hook 系统使用一致的模式来避免条件逻辑：
- `after_step()` 返回 `None` 会自动跳过存储
- `preserve_on_reset=True` 无需显式检查即可跨 episode 保留数据
- 通过 adapter，分组指标与常规指标使用相同 API

### 2. 数据驱动的统计

指标遵循标准流程：
1. `after_step()` 返回标量值
2. 值会自动累积到 `_data` 列表中
3. `compute_statistics()` 从原始数据生成统计信息
4. 框架负责统计计算的时机

### 3. 声明式配置

所有 hook 都支持完整的 Hydra 序列化：
- `*Spec` dataclass 捕获配置
- 注册表模式支持基于 ID 的查找
- 参数使用嵌套 dataclass（而不是任意 dict）

### 4. 直接访问环境

hook 会接收带有 `env` 字段的 `StepTransition`，从而实现：
- 直接查询环境状态（无序列化开销）
- 访问模拟器内部（`root_env`）
- 类型安全的访问模式（通过环境特定的基类）

**来源**：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48)

---