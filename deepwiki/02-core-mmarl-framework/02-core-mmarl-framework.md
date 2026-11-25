# Core MMARL Framework

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.cursor/plans/dataclass-kwargs-c430929f.plan.md](/.cursor/plans/dataclass-kwargs-c430929f.plan.md)
- [packages/HARL/harl/envs/env_wrappers.py](/packages/HARL/harl/envs/env_wrappers.py)
- [packages/MMARL/mmarl/framework/core/__init__.py](/packages/MMARL/mmarl/framework/core/__init__.py)
- [packages/MMARL/mmarl/framework/core/configs.py](/packages/MMARL/mmarl/framework/core/configs.py)
- [packages/MMARL/mmarl/framework/core/entrypoint_base.py](/packages/MMARL/mmarl/framework/core/entrypoint_base.py)
- [packages/MMARL/mmarl/framework/core/env/__init__.py](/packages/MMARL/mmarl/framework/core/env/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py)
- [packages/MMARL/mmarl/framework/core/env/enhanced_env.py](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py)
- [packages/MMARL/mmarl/framework/core/env/env_id.py](/packages/MMARL/mmarl/framework/core/env/env_id.py)
- [packages/MMARL/mmarl/framework/core/env/events/__init__.py](/packages/MMARL/mmarl/framework/core/env/events/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/events/base_event.py](/packages/MMARL/mmarl/framework/core/env/events/base_event.py)
- [packages/MMARL/mmarl/framework/core/env/interface_factory.py](/packages/MMARL/mmarl/framework/core/env/interface_factory.py)
- [packages/MMARL/mmarl/framework/core/env/metrics/time_series_metric.py](/packages/MMARL/mmarl/framework/core/env/metrics/time_series_metric.py)
- [packages/MMARL/mmarl/framework/core/env/playbooks/__init__.py](/packages/MMARL/mmarl/framework/core/env/playbooks/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py)
- [packages/MMARL/mmarl/framework/core/eval_entrypoint.py](/packages/MMARL/mmarl/framework/core/eval_entrypoint.py)
- [packages/MMARL/mmarl/framework/core/visualization/__init__.py](/packages/MMARL/mmarl/framework/core/visualization/__init__.py)
- [packages/MMARL/mmarl/framework/core/visualization/steady_state_analyzer.py](/packages/MMARL/mmarl/framework/core/visualization/steady_state_analyzer.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py](/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py)

</details>



The Core MMARL Framework provides foundational abstractions for defining, configuring, and executing multi-agent reinforcement learning experiments. This document covers the architectural components that enable type-safe, reproducible experiments with extensible environment behaviors.

**Scope**: This page documents the core framework abstractions (configuration classes, entrypoints, environment interfaces, and the hook system). For details on specific subsystems, see:
- Experiment execution flow → [Experiment Lifecycle](#2.1)
- Entrypoint implementations → [Entrypoint System](#2.2)
- Configuration transformation pipeline → [Configuration System](#2.3)
- Environment creation and factory pattern → [Environment Interface System](#2.5)
- Hook injection and lifecycle → [Enhanced Environment System](#2.6)

---

## Framework Architecture

The framework follows a layered architecture separating concerns between experiment orchestration, environment abstraction, and algorithm execution:

**Diagram: Core Framework Component Architecture**

```mermaid
graph TB
    subgraph "Configuration Layer"
        ExperimentConfig["ExperimentConfig<br/>(Top-level experiment definition)"]
        BaseEnvConfig["BaseEnvConfig<br/>(Environment parameters)"]
        BaseAlgoConfig["BaseAlgoConfig<br/>(Algorithm parameters)"]
        EnvId["EnvId<br/>(Environment identifier enum)"]
        AlgoId["AlgoId<br/>(Algorithm identifier enum)"]
    end
    
    subgraph "Orchestration Layer"
        BaseEntrypoint["BaseEntrypoint<br/>(Experiment lifecycle manager)"]
        BaseTrainEntrypoint["BaseTrainEntrypoint<br/>(Training orchestration)"]
        BaseEvalEntrypoint["BaseEvalEntrypoint<br/>(Evaluation orchestration)"]
        BaseRenderEntrypoint["BaseRenderEntrypoint<br/>(Rendering orchestration)"]
    end
    
    subgraph "Environment Abstraction Layer"
        MMARLEnv["MMARLEnv<br/>(Abstract environment interface)"]
        EnhancedMMARLEnv["EnhancedMMARLEnv<br/>(Hook management wrapper)"]
        BaseInterfaceFactory["BaseInterfaceFactory<br/>(Environment creation factory)"]
    end
    
    subgraph "Extensibility Layer"
        MetricSpec["MetricSpec<br/>(Metric configuration)"]
        EventSpec["EventSpec<br/>(Event configuration)"]
        PlaybookSpec["PlaybookSpec<br/>(Playbook configuration)"]
    end
    
    subgraph "Execution Layer"
        HARLRunner["HARL Runner<br/>(Training/evaluation loop)"]
    end
    
    ExperimentConfig --> BaseEnvConfig
    ExperimentConfig --> BaseAlgoConfig
    ExperimentConfig --> EnvId
    ExperimentConfig --> AlgoId
    
    BaseEntrypoint --> ExperimentConfig
    BaseTrainEntrypoint --> BaseEntrypoint
    BaseEvalEntrypoint --> BaseEntrypoint
    BaseRenderEntrypoint --> BaseEntrypoint
    
    BaseEntrypoint --> HARLRunner
    HARLRunner --> BaseInterfaceFactory
    BaseInterfaceFactory --> EnhancedMMARLEnv
    BaseInterfaceFactory --> MMARLEnv
    EnhancedMMARLEnv --> MMARLEnv
    
    BaseEnvConfig --> MetricSpec
    BaseEnvConfig --> PlaybookSpec
    EnhancedMMARLEnv --> MetricSpec
    EnhancedMMARLEnv --> EventSpec
    EnhancedMMARLEnv --> PlaybookSpec
```

Sources: [/packages/MMARL/mmarl/framework/core/__init__.py#L1](/packages/MMARL/mmarl/framework/core/__init__.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1), [/packages/MMARL/mmarl/framework/core/configs.py#L1](/packages/MMARL/mmarl/framework/core/configs.py#L1)

---

## Configuration System

The framework uses strongly-typed dataclasses for configuration management, organized hierarchically to separate environment and algorithm concerns.

### Configuration Class Hierarchy

| Class | Purpose | Key Fields |
|-------|---------|------------|
| `ExperimentConfig` | Top-level experiment definition | `env_id`, `env_cfg`, `algo_id`, `algo_cfg`, `wandb`, `run_group` |
| `BaseEnvConfig` | Environment-side configuration | `metric_cfgs`, `playbook_specs`, `eval_playbook_specs` |
| `BaseAlgoConfig` | Algorithm-side configuration | `seed`, `device`, `train`, `eval`, `render`, `model`, `algo` |
| `EnvId` | Environment identifier enum | `harl_name`, `raw_env_cls`, `interface_factory` |
| `AlgoId` | Algorithm identifier enum | `harl_name`, `runner_cls` |

**Diagram: Configuration Object Structure**

```mermaid
graph LR
    subgraph "ExperimentConfig"
        EC_EnvId["env_id: EnvId"]
        EC_EnvCfg["env_cfg: BaseEnvConfig"]
        EC_AlgoId["algo_id: AlgoId"]
        EC_AlgoCfg["algo_cfg: BaseAlgoConfig"]
        EC_Wandb["wandb: WandbConfig | None"]
        EC_RunGroup["run_group: RunGroupConfig"]
    end
    
    subgraph "BaseEnvConfig"
        Env_Metrics["metric_cfgs: list[MetricSpec]"]
        Env_Playbooks["playbook_specs: list[PlaybookSpec]"]
        Env_EvalPlaybooks["eval_playbook_specs: list[PlaybookSpec] | None"]
        Env_Summaries["summary_specs: list[SummarySpec]"]
    end
    
    subgraph "BaseAlgoConfig"
        Algo_Seed["seed: SeedConfig"]
        Algo_Device["device: DeviceConfig"]
        Algo_Train["train: TrainConfig"]
        Algo_Eval["eval: EvalConfig"]
        Algo_Model["model: ModelConfig"]
        Algo_Algo["algo: AlgoParamConfig"]
    end
    
    ExperimentConfig --> EC_EnvId
    ExperimentConfig --> EC_EnvCfg
    ExperimentConfig --> EC_AlgoId
    ExperimentConfig --> EC_AlgoCfg
    ExperimentConfig --> EC_Wandb
    ExperimentConfig --> EC_RunGroup
    
    EC_EnvCfg --> Env_Metrics
    EC_EnvCfg --> Env_Playbooks
    EC_EnvCfg --> Env_EvalPlaybooks
    EC_EnvCfg --> Env_Summaries
    
    EC_AlgoCfg --> Algo_Seed
    EC_AlgoCfg --> Algo_Device
    EC_AlgoCfg --> Algo_Train
    EC_AlgoCfg --> Algo_Eval
    EC_AlgoCfg --> Algo_Model
    EC_AlgoCfg --> Algo_Algo
```

Sources: [/packages/MMARL/mmarl/framework/core/configs.py#L446](/packages/MMARL/mmarl/framework/core/configs.py#L446), [/packages/MMARL/mmarl/framework/core/configs.py#L371](/packages/MMARL/mmarl/framework/core/configs.py#L371), [/packages/MMARL/mmarl/framework/core/configs.py#L417](/packages/MMARL/mmarl/framework/core/configs.py#L417)

### Configuration Transformation Pipeline

The framework transforms configurations through multiple stages to maintain compatibility with HARL while providing type safety:

1. **Hydra Layer**: Dynamic `OmegaConf` DictConfig (runtime flexibility)
2. **MMARL Layer**: Strongly-typed dataclasses (type safety)
3. **HARL Layer**: Dictionary format (compatibility)

```python
# Stage 1: Hydra configuration (OmegaConf)
cfg: DictConfig = ...

# Stage 2: Convert to typed dataclass
experiment: ExperimentConfig = OmegaConf.to_object(cfg)

# Stage 3: Convert to HARL format
env_args: dict = experiment.env_cfg.to_harl_env_args()
algo_args: dict = experiment.algo_cfg.to_harl_algo_args()
```

Sources: [/packages/MMARL/mmarl/framework/core/configs.py#L404](/packages/MMARL/mmarl/framework/core/configs.py#L404), [/packages/MMARL/mmarl/framework/core/configs.py#L434](/packages/MMARL/mmarl/framework/core/configs.py#L434)

---

## Environment Interface System

The framework defines a two-tier environment abstraction that separates core interface from extensibility features.

### Environment Interface Hierarchy

**Diagram: Environment Class Structure**

```mermaid
graph TB
    MMARLEnv["MMARLEnv<br/>(Abstract base interface)<br/>step(), reset(), close()"]
    
    EnhancedMMARLEnv["EnhancedMMARLEnv<br/>(Hook management)<br/>_events, _playbooks, _metrics"]
    
    MultiWalkerInterface["MultiWalkerEnvInterface<br/>(Environment-specific implementation)<br/>library_env, root_env"]
    
    MMARLMultiWalkerEnv["MMARLMultiWalkerEnv<br/>(Concrete environment with hooks)<br/>Multiple inheritance"]
    
    MMARLEnv --> EnhancedMMARLEnv
    MMARLEnv --> MultiWalkerInterface
    EnhancedMMARLEnv --> MMARLMultiWalkerEnv
    MultiWalkerInterface --> MMARLMultiWalkerEnv
```

Sources: [/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L52](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L52), [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31), [/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py#L31](/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py#L31)

### MMARLEnv Protocol

The `MMARLEnv` abstract base class defines the standard interface all environments must implement:

| Method | Return Type | Purpose |
|--------|-------------|---------|
| `step(actions)` | `StepReturnType` | Execute one environment step |
| `reset()` | `ResetReturnType` | Reset environment to initial state |
| `close()` | `None` | Clean up resources |
| `render()` | `np.ndarray \| None` | Generate visualization |
| `seed(seed)` | `None` | Set random seed |
| `get_num_agents()` | `int` | Return agent count |
| `get_agents()` | `list[str]` | Return agent identifiers |
| `get_single_observation_space(agent)` | `gym.spaces.Box` | Return observation space |
| `get_single_action_space(agent)` | `gym.spaces.Box \| Discrete` | Return action space |

**Type Aliases**:
- `StepReturnType`: `tuple[list[obs], list[share_obs], list[list[reward]], list[done], list[info], list[avail_actions] | None]`
- `ResetReturnType`: `tuple[list[obs], list[share_obs], list[avail_actions] | None]`

Sources: [/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L22](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L22), [/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L101](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L101)

### EnhancedMMARLEnv Hook System

`EnhancedMMARLEnv` wraps `MMARLEnv` to provide hook injection without modifying the core interface:

**Diagram: Hook Lifecycle Integration**

```mermaid
sequenceDiagram
    participant Runner
    participant EnhancedEnv as EnhancedMMARLEnv
    participant Events as _events
    participant Playbooks as _playbooks
    participant CoreEnv as Core step/reset
    participant Metrics as _metrics
    
    Runner->>EnhancedEnv: reset()
    EnhancedEnv->>Events: on_reset(env, ctx)
    EnhancedEnv->>Playbooks: on_reset(env, ctx)
    EnhancedEnv->>CoreEnv: super().reset()
    CoreEnv-->>EnhancedEnv: obs, share_obs, avail_actions
    EnhancedEnv->>Metrics: reset()
    EnhancedEnv-->>Runner: obs, share_obs, avail_actions
    
    Runner->>EnhancedEnv: step(actions)
    EnhancedEnv->>Events: before_step(env, actions, ctx)
    EnhancedEnv->>Playbooks: before_step(env, actions, ctx)
    EnhancedEnv->>CoreEnv: super().step(actions)
    CoreEnv-->>EnhancedEnv: obs, rewards, dones, infos
    EnhancedEnv->>Events: after_step(env, transition, ctx)
    EnhancedEnv->>Playbooks: after_step(env, transition, ctx)
    EnhancedEnv->>Metrics: step(transition)
    
    alt Episode Done
        EnhancedEnv->>Metrics: on_episode_end(episode_stats)
    end
    
    EnhancedEnv-->>Runner: obs, rewards, dones, infos
```

Sources: [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L107](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L107), [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L240](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L240)

### BaseInterfaceFactory

The `BaseInterfaceFactory` pattern abstracts environment creation and VecEnv wrapping:

| Method | Purpose | Returns |
|--------|---------|---------|
| `make_train_env(seed, n_threads, env_args)` | Create training VecEnv | `ShareSubprocVecEnv \| ShareDummyVecEnv` |
| `make_eval_env(seed, n_threads, env_args)` | Create evaluation VecEnv | `ShareSubprocVecEnv \| ShareDummyVecEnv` |
| `make_render_env(seed, env_args, n_threads)` | Create rendering environment(s) | `(env, manual_render, manual_expand_dims, manual_delay, env_num)` |
| `_create_env_instance(env_cfg, playbook_specs, metric_cfgs)` | Create single environment | `MMARLEnv` |

**Key Design**: Factory methods extract configuration from `env_args` dictionary and reconstruct typed config objects:

```python
def _extract_mmarl_args(env_args: dict) -> tuple[BaseEnvConfig, list[PlaybookSpec], list[MetricSpec]]:
    env_cfg_raw = env_args.get("_mmarl_env_cfg")
    
    if isinstance(env_cfg_raw, BaseEnvConfig):
        env_cfg = env_cfg_raw
    elif isinstance(env_cfg_raw, dict):
        env_cfg = self._dict_to_config(env_cfg_raw)
    else:
        env_cfg = self._dict_to_config(env_args)
    
    playbook_specs = env_args.get("_mmarl_playbook_specs")
    metric_cfgs = env_args.get("_mmarl_metric_cfgs")
    return env_cfg, playbook_specs, metric_cfgs
```

Sources: [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L284](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L284), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L368](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L368)

---

## Entrypoint System

Entrypoints orchestrate the complete experiment lifecycle, managing configuration, runner initialization, and result collection.

### Entrypoint Class Hierarchy

**Diagram: Entrypoint Inheritance Structure**

```mermaid
graph TB
    BaseEntrypoint["BaseEntrypoint<br/>_to_harl_config()<br/>_build_runner()<br/>_init_wandb()"]
    
    BaseTrainEntrypoint["BaseTrainEntrypoint<br/>run() for training"]
    
    BaseEvalEntrypoint["BaseEvalEntrypoint<br/>_resolve_checkpoint()<br/>run() for evaluation"]
    
    BaseRenderEntrypoint["BaseRenderEntrypoint<br/>run() for rendering"]
    
    BaseDebugEntrypoint["BaseDebugEntrypoint<br/>run() for debugging"]
    
    BaseEntrypoint --> BaseTrainEntrypoint
    BaseEntrypoint --> BaseEvalEntrypoint
    BaseEntrypoint --> BaseRenderEntrypoint
    BaseEntrypoint --> BaseDebugEntrypoint
```

Sources: [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29), [/packages/MMARL/mmarl/framework/core/eval_entrypoint.py#L22](/packages/MMARL/mmarl/framework/core/eval_entrypoint.py#L22)

### Key Responsibilities

The `BaseEntrypoint` class provides core functionality inherited by all entrypoint variants:

| Method | Purpose |
|--------|---------|
| `_to_harl_config(mode, exp_name)` | Transform `ExperimentConfig` → HARL format (`args`, `algo_args`, `env_args`) |
| `_build_runner(mode, exp_name)` | Instantiate HARL runner with configuration |
| `_generate_run_group(mode)` | Generate timestamped directory path (format: `YYMMDD/HHmm/ss-mmm-env_name`) |
| `_init_wandb(exp_name, job_type, mnemonic)` | Initialize experiment tracking |
| `_collect_eval_metrics()` | Retrieve metrics from eval environments |
| `_output_eval_metrics()` | Save metrics to JSON and display rich table |

Sources: [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L374](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L374), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L533](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L533)

### Configuration Injection Pattern

The entrypoint injects MMARL-specific metadata into `env_args` for the factory:

```python
# In BaseEntrypoint._to_harl_config()
env_args["_use_mmarl_env"] = True
env_args["_mmarl_env_id"] = self.experiment.env_id
env_args["_mmarl_env_cfg"] = active_env_cfg
env_args["_mmarl_playbook_specs"] = active_env_cfg.playbook_specs
env_args["_mmarl_metric_cfgs"] = active_env_cfg.metric_cfgs

# Optional: Evaluation-specific configuration
if eval_env_cfg is not None:
    env_args["_mmarl_eval_env_cfg"] = eval_env_cfg
    env_args["_mmarl_eval_playbook_specs"] = raw_env_cfg.eval_playbook_specs
```

Sources: [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L175](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L175)

---

## Registry Pattern

The framework uses registries to enable declarative configuration and support runtime extension.

### Registry Types

| Registry | Type | Purpose | Registration Method |
|----------|------|---------|---------------------|
| `METRIC_REGISTRY` | `dict[str, Type[BaseMetric]]` | Map metric IDs to implementation classes | Decorator `@register_metric("id")` |
| `EVENT_REGISTRY` | `dict[str, Type[BaseEvent]]` | Map event IDs to implementation classes | Direct registration |
| `PLAYBOOK_REGISTRY` | `dict[str, Type[BasePlaybook]]` | Map playbook IDs to implementation classes | Direct registration |

### Spec Pattern

Each registry uses a corresponding `*Spec` dataclass for declarative configuration:

**Diagram: Spec Pattern Structure**

```mermaid
graph LR
    subgraph "Configuration Layer"
        MetricSpec["MetricSpec<br/>name, impl_id, params"]
        EventSpec["EventSpec<br/>name, impl_id, params"]
        PlaybookSpec["PlaybookSpec<br/>name, impl_id, params"]
    end
    
    subgraph "Registry Layer"
        MetricRegistry["METRIC_REGISTRY<br/>impl_id → class"]
        EventRegistry["EVENT_REGISTRY<br/>impl_id → class"]
        PlaybookRegistry["PLAYBOOK_REGISTRY<br/>impl_id → class"]
    end
    
    subgraph "Implementation Layer"
        BaseMetric["BaseMetric<br/>after_step()<br/>compute_statistics()"]
        BaseEvent["BaseEvent<br/>on_reset()<br/>before_step()<br/>after_step()"]
        BasePlaybook["BasePlaybook<br/>get_events()<br/>apply_config_override()"]
    end
    
    MetricSpec -->|"build()"| MetricRegistry
    MetricRegistry --> BaseMetric
    
    EventSpec -->|"build()"| EventRegistry
    EventRegistry --> BaseEvent
    
    PlaybookSpec -->|"build()"| PlaybookRegistry
    PlaybookRegistry --> BasePlaybook
```

Sources: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L105](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L105), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L141](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L141)

### Spec Build Process

Each spec implements a `build()` method that resolves the implementation class and instantiates it:

```python
@dataclass
class MetricSpec:
    name: str
    impl_id: str
    params: BaseMetricParams | None = None
    
    def build(self) -> BaseMetric:
        if self.impl_id not in METRIC_REGISTRY:
            raise ValueError(f"Metric '{self.impl_id}' not found.")
        
        cls = METRIC_REGISTRY[self.impl_id]
        resolved_cls = resolve_class(cls)  # Apply overrides if registered
        return resolved_cls(params=self.params, name=self.name)
```

Sources: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L165](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L165), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L120](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L120)

---

## Environment Identifier System

The `EnvId` enum provides a type-safe way to reference environments with associated metadata:

### EnvId Structure

```python
class EnvId(str, Enum):
    # (harl_name, raw_env_cls, interface_factory)
    PETTINGZOO_MW = (
        "pettingzoo_mw",
        None,
        MultiWalkerInterfaceFactory()
    )
    
    MAPDN = (
        "mapdn",
        None,
        MapdnInterfaceFactory()
    )
    
    SUMO = (
        "sumo",
        None,
        SumoInterfaceFactory()
    )
```

### EnvId Fields

| Field | Type | Purpose |
|-------|------|---------|
| `harl_name` | `str` | HARL-compatible environment name (used in args) |
| `raw_env_cls` | `Type \| None` | Direct environment class reference (legacy path) |
| `interface_factory` | `BaseInterfaceFactory \| None` | Factory for creating MMARL-wrapped environments |

**Usage Pattern**:

```python
# Access factory methods
env_id = EnvId.PETTINGZOO_MW
train_env = env_id.interface_factory.make_train_env(seed, n_threads, env_args)

# Access HARL name for compatibility
args = {"env": env_id.harl_name}
```

Sources: [/packages/MMARL/mmarl/framework/core/env/env_id.py#L395](/packages/MMARL/mmarl/framework/core/env/env_id.py#L395)

---

## Override System

The framework includes a class substitution system for customizing behavior without modifying core code.

### Override Registration

Classes register as override candidates using the `@override_candidate` decorator:

```python
from mmarl.framework.core.override import override_candidate, OverrideConfig

@override_candidate(
    base_class=MultiWalkerEnvInterface,
    priority=10,
    config=OverrideConfig(enabled=True, reason="Custom terrain generation")
)
class CustomMultiWalkerEnv(MultiWalkerEnvInterface):
    # Custom implementation
    pass
```

### Override Resolution

The `resolve_class()` function checks the override registry and returns the appropriate class:

```python
from mmarl.framework.core.override import resolve_class

base_cls = MultiWalkerEnvInterface
resolved_cls = resolve_class(base_cls)  # May return CustomMultiWalkerEnv
```

Integration points:
- `BaseInterfaceFactory._create_env_instance()` [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L544](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L544)
- `MetricSpec.build()` [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L178](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L178)
- `EventSpec.build()` [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L138](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L138)
- `PlaybookSpec.build()` [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L178](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L178)

Sources: [/packages/MMARL/mmarl/framework/core/override.py#L1](/packages/MMARL/mmarl/framework/core/override.py#L1) (inferred from usage patterns)

---

## Type System and Protocols

The framework uses Python's type system extensively to ensure correctness at development time.

### Core Type Aliases

```python
# Agent identifier
TypeAgentId = str

# Observation/action types
GeneralObsType = np.ndarray[tuple[int], np.dtype[np.float32 | np.int32]]
GeneralActionType = np.ndarray[tuple[int], np.dtype[np.float32 | np.int32]]
GeneralShareObservationType = GeneralObsType
ActionAvailableType = list[int]

# Return types
StepReturnType = tuple[
    list[GeneralObsType],                    # observations
    list[GeneralShareObservationType],       # share_observations
    list[list[float]],                       # rewards
    list[bool],                               # dones
    list[dict[str, Any]],                    # infos
    list[ActionAvailableType] | None,        # action_available
]

ResetReturnType = tuple[
    list[GeneralObsType],                    # observations
    list[GeneralShareObservationType],       # share_observations
    list[ActionAvailableType] | None,        # action_available
]
```

Sources: [/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L7](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L7)

### Protocol Definition

The `MMARLEnvProtocol` enables duck-typed checking without concrete inheritance:

```python
class MMARLEnvProtocol(Protocol):
    """Type checking protocol for MMARL environments"""
    cur_step: int
    
    def step(self, actions: list[GeneralActionType]) -> StepReturnType: ...
    def reset(self) -> ResetReturnType: ...
```

This allows code to accept any object with the required interface, enabling flexible composition patterns.

Sources: [/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L38](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L38)

---

## Integration with HARL

The framework maintains compatibility with HARL while adding type safety and extensibility.

**Diagram: MMARL-HARL Integration Boundary**

```mermaid
graph LR
    subgraph "MMARL Layer (Typed)"
        ExpConfig["ExperimentConfig<br/>(dataclass)"]
        EnvConfig["BaseEnvConfig<br/>(dataclass)"]
        AlgoConfig["BaseAlgoConfig<br/>(dataclass)"]
        Factory["BaseInterfaceFactory<br/>(environment creation)"]
    end
    
    subgraph "Conversion Boundary"
        ToHarl["to_harl_env_args()<br/>to_harl_algo_args()"]
        FromDict["_dict_to_config()<br/>(reconstruction)"]
    end
    
    subgraph "HARL Layer (Dicts)"
        EnvArgs["env_args: dict"]
        AlgoArgs["algo_args: dict"]
        HARLRunner["HARL Runner<br/>(OnPolicy/OffPolicy)"]
    end
    
    ExpConfig --> EnvConfig
    ExpConfig --> AlgoConfig
    
    EnvConfig --> ToHarl
    AlgoConfig --> ToHarl
    
    ToHarl --> EnvArgs
    ToHarl --> AlgoArgs
    
    EnvArgs --> HARLRunner
    AlgoArgs --> HARLRunner
    
    HARLRunner --> Factory
    Factory --> FromDict
    FromDict --> EnvConfig
```

Sources: [/packages/MMARL/mmarl/framework/core/configs.py#L405](/packages/MMARL/mmarl/framework/core/configs.py#L405), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L368](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L368), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L457](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L457)

### Key Conversion Points

1. **Config → HARL**: `BaseEnvConfig.to_harl_env_args()` and `BaseAlgoConfig.to_harl_algo_args()` serialize configurations to dictionaries
2. **Metadata Injection**: Entrypoint adds `_mmarl_*` keys to `env_args` for factory use
3. **HARL → Config**: `BaseInterfaceFactory._dict_to_config()` reconstructs typed config objects
4. **Environment Creation**: Factory methods (`make_train_env`, `make_eval_env`) bridge HARL's dictionary interface to MMARL's typed interface

This design enables gradual migration from HARL's dictionary-based approach while maintaining full backward compatibility.

---

