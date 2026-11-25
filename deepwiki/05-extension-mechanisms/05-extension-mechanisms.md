# Extension Mechanisms

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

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



## Purpose and Scope

This document describes the **extensibility system** that enables custom behaviors to be injected into MMARL environments without modifying core environment code. The framework provides three complementary mechanisms: **Metrics** (data collectors), **Events** (atomic actions), and **Playbooks** (scenario orchestrators). These hooks are integrated through `EnhancedMMARLEnv` and invoked at specific lifecycle points during environment execution.

For detailed implementation of each mechanism, see:
- Metrics implementation: [5.1](#5.1)
- Events and Playbooks implementation: [5.2](#5.2)
- Curriculum learning patterns: [5.3](#5.3)
- Evaluation grid patterns: [5.4](#5.4)

For the broader environment system context, see [2.5](#2.5) (Environment Interface System) and [2.6](#2.6) (Enhanced Environment System).

## System Overview

The extension mechanism architecture achieves three design goals:

1. **Separation of Concerns**: Environments focus on domain simulation logic; research code (curriculum strategies, disturbance scenarios, metrics) is isolated in hook implementations
2. **Declarative Configuration**: Hooks are specified via `*Spec` dataclasses (e.g., `MetricSpec`, `EventSpec`, `PlaybookSpec`) that support complete Hydra serialization
3. **Reusability**: Hook implementations are environment-agnostic where possible, registered in global registries, and reusable across different environments

### Three Hook Types

| Hook Type | Purpose | Lifecycle Points | Registry |
|-----------|---------|------------------|----------|
| **Metric** | Data collection and statistics computation | `after_step`, `on_episode_end` | `METRIC_REGISTRY` |
| **Event** | Atomic environment modifications | `on_reset`, `before_step`, `after_step` | `EVENT_REGISTRY` |
| **Playbook** | Scenario orchestration and config overrides | `on_reset`, `before_step`, `after_step`, `apply_config_override` | `PLAYBOOK_REGISTRY` |

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1)

## Architecture and Lifecycle Integration

### Hook Orchestration Diagram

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

**Sources**: [/packages/MMARL/mmarl/framework/core/configs.py#L371](/packages/MMARL/mmarl/framework/core/configs.py#L371), [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L1](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L1), [/packages/MMARL/mmarl/framework/core/env/__init__.py#L1](/packages/MMARL/mmarl/framework/core/env/__init__.py#L1)

### Lifecycle Hook Invocation Sequence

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

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L203](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L203), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48)

## Registry Pattern

All hook types use a **registry pattern** that maps string identifiers to implementation classes. This enables declarative configuration via Hydra and supports runtime extension without code modification.

### Registry Structure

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

**Example registry definitions**:

```python
# From base_metric.py:538
METRIC_REGISTRY: dict[str, Type[BaseMetric]] = {}

# From base_event.py:156
EVENT_REGISTRY: dict[str, Type[BaseEvent]] = {}

# From base_playbook.py:188
PLAYBOOK_REGISTRY: dict[str, Type[BasePlaybook]] = {}
```

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L534](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L534), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L152](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L152), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L184](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L184)

### Spec to Instance Construction

Each `*Spec` dataclass provides a `build()` method that:

1. Looks up the implementation class in the registry using `impl_id`
2. Resolves class overrides via `resolve_class()` (if any exist)
3. Constructs an instance, passing `params` to the constructor
4. Returns the fully initialized hook instance

**Metric construction example**:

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

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L120](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L120), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L160](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L160)

## Configuration Approach

Hooks are configured in `BaseEnvConfig` subclasses and passed to environments through the `EnhancedMMARLEnv` initialization flow.

### Configuration Flow Diagram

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
```

**Key configuration fields in BaseEnvConfig**:

```python
# From configs.py:372-386
@dataclass
class BaseEnvConfig(ABC):
    metric_cfgs: list[MetricSpec] = field(default_factory=list)
    playbook_specs: list[PlaybookSpec] = field(default_factory=list)
    eval_playbook_specs: list[PlaybookSpec] | None = None
    summary_specs: list[SummarySpec] = field(default_factory=list)
```

**Sources**: [/packages/MMARL/mmarl/framework/core/configs.py#L372](/packages/MMARL/mmarl/framework/core/configs.py#L372), [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L32](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L32)

### Special Metadata Channels

The framework uses special dictionary keys prefixed with `_mmarl_` to pass hook specifications through the HARL `env_args` interface:

| Key | Type | Purpose |
|-----|------|---------|
| `_mmarl_metric_cfgs` | `list[MetricSpec]` | Metric specifications to instantiate |
| `_mmarl_playbook_specs` | `list[PlaybookSpec]` | Playbook specifications to instantiate |
| `_mmarl_env_cfg` | `BaseEnvConfig` | Full environment config (for reconstruction) |

These keys are extracted during environment creation and used to instantiate hooks:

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

**Sources**: [/packages/MMARL/mmarl/framework/core/configs.py#L405](/packages/MMARL/mmarl/framework/core/configs.py#L405)

## Multi-Inheritance Integration

Concrete environment implementations use **multiple inheritance** to combine domain-specific logic with hook functionality:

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

**Concrete implementation pattern**:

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

**Key design decision**: `EnhancedMMARLEnv.__init__()` does **not** call `super().__init__()` to avoid duplicate initialization of the base `MMARLEnv` class. The domain interface class (`MultiWalkerEnvInterface`) is responsible for calling `MMARLEnv.__init__()`.

**Sources**: [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L20](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py#L20), [/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py#L31](/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py#L31)

## Hook Data Structures

### StepTransition

The `StepTransition` dataclass encapsulates all data from a single environment step, providing type-safe access for metrics and events:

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

**Key feature**: The `env` field provides direct access to the environment instance, enabling hooks to query internal state (e.g., `env.root_env.package.angle` for MultiWalker).

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L134](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L134)

### Context Dictionaries

Hooks receive `ctx: dict[str, Any]` parameters containing contextual information that varies by lifecycle phase:

**Reset context**:
- `env_rank`: Environment rank in VecEnv
- Environment-specific reset parameters

**Step context**:
- `step`: Current step number
- `env_rank`: Environment rank
- Phase-specific data (e.g., `current_angle`, `current_slope_length` for MultiWalker)

**Episode end context**:
- Episode statistics (success, failure reasons, etc.)
- Aggregated metrics

**Sources**: [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L63](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L63), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L92](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L92)

## Composition: Playbooks Contain Events

Playbooks implement a **composition pattern** where high-level scenarios generate lists of events:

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

**Playbook event generation example**:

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

**Design benefits**:
- **Reusability**: Simple events (load changes, outages) are reusable across playbooks
- **Composition**: Complex scenarios (curriculum learning) compose simple events
- **Declarative**: Event generation is declarative (return list of specs)

**Sources**: [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L68](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L68)

## Parameter Configuration Hierarchy

All hook types use a unified parameter configuration pattern:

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

**Parameter base classes**:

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

**Concrete parameter example (Grouped Metrics)**:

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

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L57](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L57), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L29](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L29), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L31](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L31)

## Statistics Configuration

Metrics use a flexible `StatisticsConfig` system to specify which statistics to compute:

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

**Statistics computed by `statistics_dicts()` function**:

| Choice | Output Key | Description |
|--------|------------|-------------|
| `"cnt"` | `{key_name}_cnt` | Count of data points |
| `"avg"` | `{key_name}_avg` | Mean value |
| `"sum"` | `{key_name}_sum` | Sum of values |
| `"std"` | `{key_name}_std` | Standard deviation |
| `"var"` | `{key_name}_var` | Variance |
| `"freq_distribute"` | `{key_name}_0_to_5: count` | Frequency in bins |
| `"freq_larger_than"` | `{key_name} > 5: count` | Count above thresholds |
| `"freq_larger_than_percentage"` | `{key_name} > 5%: 0.42` | Percentage above thresholds |

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L106](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L106), [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L242](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L242)

## Override System Integration

The extension mechanism integrates with the **override system** to support runtime class substitution:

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

**Override resolution in build() methods**:

```python
# From base_metric.py:507-510
cls = METRIC_REGISTRY[self.impl_id]
resolved_cls = resolve_class(cls)  # Checks for overrides
base_metric = resolved_cls(self.params)
```

This allows experiments to substitute hook implementations without modifying registered classes or configuration files. See [2.4](#2.4) for details on the override system.

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491), [/packages/MMARL/mmarl/framework/core/override.py](/packages/MMARL/mmarl/framework/core/override.py) (implied)

## Grouped Metrics Adapter Pattern

The framework provides two approaches to implementing grouped (rank-based) metrics:

### Approach 1: Inherit RankGroupedMetric (Legacy)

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

### Approach 2: GroupedMetricAdapter (Recommended)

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

The `GroupedMetricAdapter` wrapper automatically:
1. Routes data to appropriate groups based on `env_rank`
2. Computes separate statistics per group
3. Optionally includes overall statistics
4. Generates grouped result keys (e.g., `package_angle_small_avg`, `package_angle_large_avg`)

**Benefits of Adapter pattern**:
- **No code duplication**: Use any existing metric with grouping
- **Declarative**: Configure grouping via `grouped_params` in config files
- **Reusable**: Same adapter works for all metric types

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L491), [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/grouped_package_angle_metric.py#L1](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/grouped_package_angle_metric.py#L1)

## Example: Complete Metric Implementation

Here's a complete example showing how to implement and register a custom metric:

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

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156)

## Environment-Specific Base Classes

Environments can provide base classes that simplify metric implementation by providing type hints and utility methods:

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

This pattern provides:
- **Type safety**: IDE autocomplete for `transition.env.root_env` fields
- **Documentation**: Clear indication of which environment the metric supports
- **Validation**: Type errors if metric used with wrong environment

**Sources**: [/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/base_metric.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/base_metric.py) (implied from usage)

## Key Design Principles

### 1. Eliminate Special Cases

The hook system uses consistent patterns to avoid conditional logic:
- `after_step()` returning `None` automatically skips storage
- `preserve_on_reset=True` retains data across episodes without explicit checks
- Grouped metrics use same API as regular metrics via adapter

### 2. Data-Driven Statistics

Metrics follow a standard flow:
1. `after_step()` returns scalar values
2. Values automatically accumulate in `_data` list
3. `compute_statistics()` generates statistics from raw data
4. Framework handles timing of statistics computation

### 3. Declarative Configuration

All hooks support complete Hydra serialization:
- `*Spec` dataclasses capture configuration
- Registry pattern enables ID-based lookup
- Parameters use nested dataclasses (not arbitrary dicts)

### 4. Direct Environment Access

Hooks receive `StepTransition` with `env` field, enabling:
- Direct query of environment state (no serialization overhead)
- Access to simulator internals (`root_env`)
- Type-safe access patterns (via environment-specific base classes)

**Sources**: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L156), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L46), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L48)

---

