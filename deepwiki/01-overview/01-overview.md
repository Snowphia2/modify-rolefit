# Overview

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.cursor/Dockerfile](/.cursor/Dockerfile)
- [.cursor/environment.json](/.cursor/environment.json)
- [Dockerfile](/Dockerfile)
- [configure_env.sh](/configure_env.sh)
- [packages/HARL/harl/envs/env_wrappers.py](/packages/HARL/harl/envs/env_wrappers.py)
- [packages/MMARL/mmarl/framework/core/entrypoint_base.py](/packages/MMARL/mmarl/framework/core/entrypoint_base.py)
- [packages/MMARL/mmarl/framework/core/env/enhanced_env.py](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py)
- [packages/MMARL/mmarl/framework/core/env/interface_factory.py](/packages/MMARL/mmarl/framework/core/env/interface_factory.py)
- [packages/MMARL/mmarl/framework/core/env/metrics/time_series_metric.py](/packages/MMARL/mmarl/framework/core/env/metrics/time_series_metric.py)
- [packages/MMARL/mmarl/framework/core/eval_entrypoint.py](/packages/MMARL/mmarl/framework/core/eval_entrypoint.py)
- [packages/MMARL/mmarl/framework/core/visualization/__init__.py](/packages/MMARL/mmarl/framework/core/visualization/__init__.py)
- [packages/MMARL/mmarl/framework/core/visualization/steady_state_analyzer.py](/packages/MMARL/mmarl/framework/core/visualization/steady_state_analyzer.py)
- [pyproject.toml](/pyproject.toml)
- [uv.lock](/uv.lock)

</details>



MMARL is a multi-agent reinforcement learning research platform located at [https://github.com/iTechs-MARL/2512-mmarl](https://github.com/iTechs-MARL/2512-mmarl). The framework extends HARL (Heterogeneous-Agent Reinforcement Learning) with three specialized capabilities:

1. **Hook-Based Environment Extensions** - `EnhancedMMARLEnv` [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31) injects composable hooks (`BaseEvent`, `BasePlaybook`, `BaseMetric`) into environment lifecycles without modifying base environment code

2. **Phase-Adaptive Training** - `TransientDetector` identifies system phases (Steady/Transient/Collapse) using higher-order derivatives, enabling `PhaseAdaptiveRewardShaper` to adjust reward weights based on detected phase

3. **Batch Evaluation Infrastructure** - `CheckpointEvalRunner` and `CrossProductEvalRunner` [/packages/MMARL/mmarl/framework/core/eval_runner.py](/packages/MMARL/mmarl/framework/core/eval_runner.py) execute N×M checkpoint-environment matrices with parallel subprocess execution and structured output

The framework implements a four-layer architecture:
- **Layer 1: Experiment Orchestration** - `BaseCustomizedEnv` [/packages/MMARL/mmarl/framework/core/customized_env.py#L50](/packages/MMARL/mmarl/framework/core/customized_env.py#L50), `BaseEntrypoint` [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29)
- **Layer 2: Environment Abstraction** - `EnhancedMMARLEnv`, `BaseInterfaceFactory` [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)
- **Layer 3: Algorithm Execution** - `OnPolicyBaseRunner`, `OffPolicyBaseRunner` [/packages/HARL/harl/runners/](/packages/HARL/harl/runners/)
- **Layer 4: Environment Implementations** - `MultiWalkerEnvInterface`, `MapdnEnvInterface`, `SumoEnvInterface`, `OvercookedEnvInterface`

**Wiki Navigation:**
- **Architecture Overview** (Section 1.1) - System architecture and layer responsibilities
- **Package Structure** (Section 1.2) - Monorepo organization and workspace dependencies
- **Experiment Lifecycle** (Section 2.1) - Complete execution flow from config to results
- **Configuration System** (Section 2.3) - Hydra integration and config transformation
- **Environment Interface** (Section 2.5) - Environment creation and registration
- **Extension Mechanisms** (Section 5) - Hooks, playbooks, events, and metrics
- **Checkpoint Evaluation** (Section 7) - Batch evaluation infrastructure
- **Transient Detection** (Section 8) - Phase-adaptive reward shaping

Sources: [/packages/MMARL/mmarl/framework/core/customized_env.py#L1](/packages/MMARL/mmarl/framework/core/customized_env.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1), [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L1](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L1)

---

## Framework Capabilities

### Scriptable Scenario Capabilities

The framework uses a hook-based extension system that allows defining complex scenarios through configuration rather than code modification:

- **Events** - Dynamic environment changes triggered at specific steps (e.g., load fluctuations, component failures)
- **Playbooks** - Coordinated sequences of events representing complete scenarios (e.g., curriculum training stages)
- **Metrics** - Pluggable data collectors that extract domain-specific statistics during episodes

All three extensions are registered via `@registry.register()` decorators, configured through dataclasses (`EventSpec`, `PlaybookSpec`, `MetricSpec`), and managed by `EnhancedMMARLEnv` without modifying base environment code.

Sources: [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1), [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1)

#### Phase-Adaptive Training

The transient framework extends MDP observations with higher-order derivatives to enable phase-aware training:

**Phase Detection (`TransientDetector`):**
- Maintains sliding window of state history `x[t-W:t]` with configurable `window_size`
- Computes velocity $\bar{x}'$ and acceleration $\bar{x}''$ via finite differences
- Classifies phases using convergence direction constraint $\overline{x' \cdot x''}_W \leq 0$:
  - **STEADY**: $|\bar{x}'| \leq \delta_{steady}$ AND velocity-acceleration alignment indicates convergence
  - **TRANSIENT**: System recovering but not yet stable
  - **COLLAPSE**: $x$ exceeds bounds OR $|\bar{x}'| > \delta_{collapse}$

**Adaptive Reward (`PhaseAdaptiveRewardShaper`):**
- Decomposes reward as $R = w_1 R_{target} + w_2 R_{constraint} + w_3 R_{stage}$
- Adjusts weights by phase: Steady emphasizes $R_{target}$ precision, Transient increases $R_{stage}$ weight to tolerate temporary deviations during recovery
- $R_{stage}$ penalizes acceleration variance in TRANSIENT (encourage smooth convergence) and state variance in STEADY (maintain stability)

Validated on MultiWalker (package angle $\theta$) and MAPDN (bus voltage $V$). Migration framework defined in [/sources/new_arch/docs/transient_migration_plan.md](/sources/new_arch/docs/transient_migration_plan.md).

Sources: [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/transient_detector.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/transient_detector.py#L1), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/phase_adaptive_reward.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/phase_adaptive_reward.py#L1), [/sources/new_arch/docs/transient_migration_plan.md#L1](/sources/new_arch/docs/transient_migration_plan.md#L1)

#### Batch Evaluation Infrastructure

The checkpoint evaluation system provides systematic model comparison:

**Checkpoint Resolution (`CheckpointConfig.resolve_path()`):**
- `path`: Absolute path to model directory
- `run`: WandB run name format (`MMDD-HHmm-ss-mmm-env[-mnemonic]`), resolves locally or downloads from cloud
- `from_experiment`: Searches `results/` for latest checkpoint in experiment directory
- `relative_path`: Path relative to experiment's `results/` directory

**Parallel Evaluation:**
- `CheckpointEvalRunner`: Sequential checkpoint testing with subprocess execution
- `CrossProductEvalRunner`: N checkpoints × M environments with parameter grid expansion
- Each evaluation spawns `uv run -m config mode=eval checkpoint.run=...` subprocess
- Collects `metrics.json` from distributed result directories

**Output:**
- `InteractiveSelector`: Terminal UI with arrow-key navigation for ad-hoc testing
- Excel reports with per-environment sheets, per-thread rows, and reproduce command generation

Sources: [/packages/MMARL/mmarl/framework/core/configs.py#L68](/packages/MMARL/mmarl/framework/core/configs.py#L68), [/packages/MMARL/mmarl/framework/core/eval_runner.py#L1](/packages/MMARL/mmarl/framework/core/eval_runner.py#L1), [/packages/MMARL/mmarl/framework/core/interactive_selector.py#L1](/packages/MMARL/mmarl/framework/core/interactive_selector.py#L1)

---

## Layered Architecture

The repository follows a four-layer design that separates experiment orchestration (Layer 1), environment abstraction (Layer 2), algorithm execution (Layer 3), and environment implementations (Layer 4).

### Architecture Layers and Information Flow

```mermaid
graph TB
    subgraph Layer_1["Layer 1: Experiment Orchestration"]
        BaseCustomizedEnv["BaseCustomizedEnv<br/>customized_env.py<br/>run(), _infer_directories()"]
        HydraRunConfig["HydraRunConfig<br/>hydra_config.py<br/>to_experiment()"]
        BaseEntrypoint["BaseEntrypoint<br/>entrypoint_base.py<br/>_build_runner(), _to_harl_config()"]
        ExperimentConfig["ExperimentConfig<br/>configs.py<br/>env_id, algo_id, env_cfg"]
    end
    
    subgraph Layer_2["Layer 2: Environment Abstraction"]
        EnhancedMMARLEnv["EnhancedMMARLEnv<br/>enhanced_env.py<br/>step(), reset(), _events, _playbooks"]
        BaseInterfaceFactory["BaseInterfaceFactory<br/>interface_factory.py<br/>make_train_env(), make_eval_env()"]
        BaseEvent["BaseEvent<br/>events/base_event.py<br/>on_reset(), before_step(), after_step()"]
        BasePlaybook["BasePlaybook<br/>playbooks/base_playbook.py<br/>get_events(), apply_config_override()"]
        BaseMetric["BaseMetric<br/>metrics/base_metric.py<br/>step(), result(), compute_statistics()"]
    end
    
    subgraph Layer_3["Layer 3: Algorithm Execution"]
        OnPolicyBaseRunner["OnPolicyBaseRunner<br/>harl/runners/<br/>run(), collect(), compute()"]
        OffPolicyBaseRunner["OffPolicyBaseRunner<br/>harl/runners/<br/>run(), insert(), train()"]
        ALGO_REGISTRY["ALGO_REGISTRY<br/>harl/algorithms/<br/>MAPPO, HAPPO, HASAC, MADDPG"]
    end
    
    subgraph Layer_4["Layer 4: Environment Implementations"]
        MultiWalkerEnvInterface["MultiWalkerEnvInterface<br/>envs/multiwalker/<br/>step(), get_obs_space()"]
        MapdnEnvInterface["MapdnEnvInterface<br/>envs/mapdn/<br/>step(), _get_voltage_obs()"]
        SumoEnvInterface["SumoEnvInterface<br/>envs/sumo/<br/>reset(), _compute_pressure()"]
        OvercookedEnvInterface["OvercookedEnvInterface<br/>envs/overcooked/<br/>step(), close()"]
    end
    
    HydraRunConfig -->|"to_experiment()"| BaseCustomizedEnv
    BaseCustomizedEnv -->|"instantiate"| ExperimentConfig
    ExperimentConfig --> BaseEntrypoint
    BaseEntrypoint -->|"_to_harl_config()"| OnPolicyBaseRunner
    BaseEntrypoint -->|"_to_harl_config()"| OffPolicyBaseRunner
    
    BaseEntrypoint -->|"env_args"| BaseInterfaceFactory
    BaseInterfaceFactory -->|"_create_env_instance()"| EnhancedMMARLEnv
    EnhancedMMARLEnv -->|"_events list"| BaseEvent
    EnhancedMMARLEnv -->|"_playbooks list"| BasePlaybook
    EnhancedMMARLEnv -->|"_metrics list"| BaseMetric
    
    OnPolicyBaseRunner -->|"algo_id.runner_cls"| ALGO_REGISTRY
    OnPolicyBaseRunner -->|"make_train_env()"| MultiWalkerEnvInterface
    OnPolicyBaseRunner -->|"make_train_env()"| MapdnEnvInterface
    OnPolicyBaseRunner -->|"make_train_env()"| SumoEnvInterface
    
    OffPolicyBaseRunner -->|"algo_id.runner_cls"| ALGO_REGISTRY
    OffPolicyBaseRunner -->|"make_train_env()"| MultiWalkerEnvInterface
    OffPolicyBaseRunner -->|"make_train_env()"| MapdnEnvInterface
```

**Layer Responsibilities:**

| Layer | Key Classes | File Locations | Primary Responsibility |
|-------|-------------|----------------|------------------------|
| **Orchestration** | `BaseCustomizedEnv`, `BaseEntrypoint`, `HydraRunConfig` | [/mmarl/framework/core/](/mmarl/framework/core/) | Load Hydra configs, create snapshot directories, dispatch to runners, collect metrics |
| **Abstraction** | `EnhancedMMARLEnv`, `BaseInterfaceFactory` | [/mmarl/framework/core/env/](/mmarl/framework/core/env/) | Inject hooks at lifecycle points, wrap environments with VecEnv, provide unified MMARLEnv interface |
| **Execution** | `OnPolicyBaseRunner`, `OffPolicyBaseRunner` | [/harl/runners/](/harl/runners/) | Execute training/evaluation loops via `run()`/`eval()`, manage replay buffers, call `compute()`/`train()` |
| **Implementation** | `*EnvInterface` classes | [/mmarl/framework/envs/](/mmarl/framework/envs/) | Wrap third-party libraries (PettingZoo, MAPDN, SUMO), implement `step()`/`reset()`/`render()` |

Sources: [/packages/MMARL/mmarl/framework/core/customized_env.py#L50](/packages/MMARL/mmarl/framework/core/customized_env.py#L50), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29), [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

---

## Core Components

### Component Interaction Map

```mermaid
graph LR
    subgraph Configuration["Configuration Layer"]
        HydraRunConfig["HydraRunConfig<br/>hydra_config.py:72-167<br/>mode, env_cfg, algo_cfg"]
        BaseEnvConfig["BaseEnvConfig<br/>configs.py:372-414<br/>metric_cfgs, playbook_specs"]
        BaseAlgoConfig["BaseAlgoConfig<br/>configs.py:236-290<br/>train, eval, model"]
    end
    
    subgraph Execution["Execution Layer"]
        BaseEntrypoint["BaseEntrypoint<br/>entrypoint_base.py:29-394<br/>_build_runner(), _to_harl_config()"]
        OnPolicyBaseRunner["OnPolicyBaseRunner<br/>harl/runners/<br/>run(), eval(), collect()"]
        HARL_Config["HARL Config Dict<br/>{args, algo_args, env_args}"]
    end
    
    subgraph Environment["Environment Layer"]
        BaseInterfaceFactory["BaseInterfaceFactory<br/>interface_factory.py:25-573<br/>make_train_env(), _create_env_instance()"]
        EnhancedMMARLEnv["EnhancedMMARLEnv<br/>enhanced_env.py:31-363<br/>step(), reset(), _events, _playbooks, _metrics"]
        VecEnv["ShareSubprocVecEnv<br/>harl/envs/env_wrappers.py:238-356<br/>step_async(), step_wait()"]
    end
    
    subgraph Extensions["Extension Layer"]
        BasePlaybook["BasePlaybook<br/>playbooks/base_playbook.py<br/>get_events(), apply_config_override()"]
        BaseMetric["BaseMetric<br/>metrics/base_metric.py<br/>step(), result(), compute_statistics()"]
        BaseEvent["BaseEvent<br/>events/base_event.py<br/>on_reset(), before_step(), after_step()"]
    end
    
    HydraRunConfig -->|"contains"| BaseEnvConfig
    HydraRunConfig -->|"contains"| BaseAlgoConfig
    HydraRunConfig -->|"to_experiment()"| BaseEntrypoint
    
    BaseEntrypoint -->|"_to_harl_config()"| HARL_Config
    HARL_Config -->|"runner_cls(**cfg)"| OnPolicyBaseRunner
    HARL_Config -->|"env_args"| BaseInterfaceFactory
    
    BaseInterfaceFactory -->|"_wrap_vec_env()"| VecEnv
    VecEnv -->|"contains n instances"| EnhancedMMARLEnv
    
    BaseEnvConfig -->|"playbook_specs"| BasePlaybook
    BaseEnvConfig -->|"metric_cfgs"| BaseMetric
    BasePlaybook -->|"get_events()"| BaseEvent
    
    EnhancedMMARLEnv -->|"_playbooks: list[BasePlaybook]"| BasePlaybook
    EnhancedMMARLEnv -->|"_metrics: list[BaseMetric]"| BaseMetric
    EnhancedMMARLEnv -->|"_events: list[BaseEvent]"| BaseEvent
```

**Data Flow Through Layers:**

1. `HydraRunConfig.to_experiment()` creates `ExperimentConfig` with `env_cfg` and `algo_cfg`
2. `BaseEntrypoint._to_harl_config()` converts to HARL dict format with `_mmarl_*` keys injected into `env_args`
3. `BaseInterfaceFactory.make_train_env()` extracts `_mmarl_env_cfg` and creates `EnhancedMMARLEnv` instances
4. `ShareSubprocVecEnv` wraps N environment instances for parallel execution
5. `EnhancedMMARLEnv` orchestrates hooks at lifecycle points (`on_reset`, `before_step`, `after_step`)

Sources: [/packages/MMARL/mmarl/framework/core/configs.py#L372](/packages/MMARL/mmarl/framework/core/configs.py#L372), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L284](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L284), [/packages/HARL/harl/envs/env_wrappers.py#L238](/packages/HARL/harl/envs/env_wrappers.py#L238)

### Key Class Responsibilities

| Class | File Location | Key Methods | Primary Responsibility |
|-------|---------------|-------------|------------------------|
| `BaseCustomizedEnv` | [/customized_env.py#L50](/customized_env.py#L50) | `run()`, `_infer_directories()`, `generate_run_group()` | Orchestrates experiment lifecycle: loads Hydra config, creates snapshot directories, dispatches to entrypoints |
| `HydraRunConfig` | [/hydra_config.py#L72](/hydra_config.py#L72) | `to_experiment()` | Declarative configuration container with mode-aware conversion to `ExperimentConfig` |
| `BaseEntrypoint` | [/entrypoint_base.py#L29](/entrypoint_base.py#L29) | `_to_harl_config()`, `_build_runner()`, `_init_wandb()` | Converts structured configs to HARL dict format, builds runners via `algo_id.runner_cls`, manages Wandb integration |
| `ExperimentConfig` | [/configs.py#L447](/configs.py#L447) | `to_harl_env_args()`, `to_harl_algo_args()` | Type-safe experiment specification combining `env_id`, `env_cfg`, `algo_id`, `algo_cfg` |
| `EnvId` | [/env_id.py#L369](/env_id.py#L369) | `interface_factory` property | Enum registry mapping environment identifiers to `BaseInterfaceFactory` instances |
| `BaseInterfaceFactory` | [/interface_factory.py#L25](/interface_factory.py#L25) | `make_train_env()`, `make_eval_env()`, `_create_env_instance()` | Creates environment instances with VecEnv wrapping (ShareSubprocVecEnv or ShareDummyVecEnv) |
| `EnhancedMMARLEnv` | [/enhanced_env.py#L31](/enhanced_env.py#L31) | `step()`, `reset()`, `get_metrics_results()` | Injects hooks (`_events`, `_playbooks`, `_metrics`) into environment lifecycle without modifying base class |
| `OnPolicyBaseRunner` | [/on_policy_base_runner.py#L27](/on_policy_base_runner.py#L27) | `run()`, `collect()`, `compute()`, `train()` | HARL on-policy training/evaluation loop executor for PPO-based algorithms |
| `OffPolicyBaseRunner` | [/off_policy_base_runner.py#L27](/off_policy_base_runner.py#L27) | `run()`, `insert()`, `train()` | HARL off-policy training/evaluation loop executor for SAC/DDPG-based algorithms |

Sources: [/packages/MMARL/mmarl/framework/core/__init__.py#L1](/packages/MMARL/mmarl/framework/core/__init__.py#L1), [/packages/MMARL/mmarl/framework/core/env/__init__.py#L1](/packages/MMARL/mmarl/framework/core/env/__init__.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29)

---

## Experiment Execution Flow

The framework follows a pipeline pattern where each stage transforms data and passes it to the next stage.

### Execution Pipeline Diagram

```mermaid
sequenceDiagram
    participant User
    participant config_py["config.py"]
    participant BaseCustomizedEnv
    participant BaseEntrypoint
    participant OnPolicyBaseRunner
    participant VecEnv["ShareSubprocVecEnv"]
    participant EnhancedMMARLEnv
    
    User->>config_py: "uv run -m config mode=TRAIN"
    config_py->>BaseCustomizedEnv: "run(HydraRunConfig)"
    
    BaseCustomizedEnv->>BaseCustomizedEnv: "to_experiment()<br/>→ ExperimentConfig"
    BaseCustomizedEnv->>BaseCustomizedEnv: "_infer_directories()<br/>→ results_dir, logs_dir"
    BaseCustomizedEnv->>BaseCustomizedEnv: "SnapshotManager.create_snapshots()"
    
    BaseCustomizedEnv->>BaseEntrypoint: "__init__(ExperimentConfig)"
    BaseEntrypoint->>BaseEntrypoint: "_to_harl_config(mode)<br/>→ {args, algo_args, env_args}"
    BaseEntrypoint->>OnPolicyBaseRunner: "__init__(args, algo_args, env_args)"
    
    OnPolicyBaseRunner->>VecEnv: "make_train_env(env_args)"
    VecEnv->>EnhancedMMARLEnv: "factory._create_train_instance()"
    EnhancedMMARLEnv-->>VecEnv: "EnhancedMMARLEnv instance"
    VecEnv-->>OnPolicyBaseRunner: "ShareSubprocVecEnv"
    
    OnPolicyBaseRunner->>OnPolicyBaseRunner: "run() training loop"
    loop Episodes
        OnPolicyBaseRunner->>VecEnv: "step(actions)"
        VecEnv->>EnhancedMMARLEnv: "step(actions)"
        EnhancedMMARLEnv->>EnhancedMMARLEnv: "before_step(), after_step()<br/>metric.step()"
        EnhancedMMARLEnv-->>VecEnv: "obs, rewards, dones"
        VecEnv-->>OnPolicyBaseRunner: "batched results"
        OnPolicyBaseRunner->>OnPolicyBaseRunner: "compute(), train()"
    end
    
    OnPolicyBaseRunner-->>BaseEntrypoint: "training complete"
    BaseEntrypoint->>BaseEntrypoint: "_collect_eval_metrics()"
    BaseEntrypoint->>BaseEntrypoint: "_log_model_to_wandb()"
    BaseEntrypoint-->>User: "Experiment complete"
```

Sources: [/packages/MMARL/mmarl/framework/core/customized_env.py#L122](/packages/MMARL/mmarl/framework/core/customized_env.py#L122), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L366](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L366), [/packages/HARL/harl/runners/on_policy_base_runner.py#L235](/packages/HARL/harl/runners/on_policy_base_runner.py#L235)

### Execution Stages

1. **Configuration Loading** ([/customized_env.py#L122](/customized_env.py#L122))
   - Hydra loads YAML configs into `HydraRunConfig` dataclass
   - `to_experiment()` converts to strongly-typed `ExperimentConfig`
   - `SnapshotManager` creates results directories with timestamped paths

2. **Entrypoint Initialization** ([/entrypoint_base.py#L42](/entrypoint_base.py#L42))
   - Loads override configurations from `overrides/` directory
   - Converts `ExperimentConfig` to HARL-compatible format via `_to_harl_config()`
   - Injects MMARL-specific parameters into `env_args`

3. **Runner Construction** ([/entrypoint_base.py#L366](/entrypoint_base.py#L366))
   - Retrieves runner class from `algo_id.runner_cls`
   - Runner creates train/eval environments via factory pattern
   - Initializes actor/critic networks and replay buffers

4. **Training Loop** ([/on_policy_base_runner.py#L235](/on_policy_base_runner.py#L235))
   - Collects rollouts from vectorized environments
   - Computes advantages and updates policy via PPO/HAPPO
   - Periodically evaluates and logs metrics

5. **Results Collection** ([/entrypoint_base.py#L601](/entrypoint_base.py#L601))
   - Collects metrics from `EnhancedMMARLEnv` instances
   - Logs to Wandb and saves to JSON files
   - Saves model checkpoints to timestamped directories

Sources: [/packages/MMARL/mmarl/framework/core/customized_env.py#L1](/packages/MMARL/mmarl/framework/core/customized_env.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1), [/packages/HARL/harl/runners/on_policy_base_runner.py#L1](/packages/HARL/harl/runners/on_policy_base_runner.py#L1)

---

## Environment Registry and Factory Pattern

The framework uses a registry-factory pattern to support multiple environments without hardcoding.

### Environment Factory System

```mermaid
graph TB
    subgraph Registry["Registry Layer"]
        EnvId["EnvId Enum<br/>env_id.py"]
        PETTINGZOO_MW["PETTINGZOO_MW"]
        MAPDN["MAPDN"]
        SUMO["SUMO"]
        
        EnvId --> PETTINGZOO_MW
        EnvId --> MAPDN
        EnvId --> SUMO
    end
    
    subgraph Factory["Factory Layer"]
        BaseInterfaceFactory["BaseInterfaceFactory<br/>make_train_env()<br/>_create_env_instance()"]
        
        MultiWalkerInterfaceFactory["MultiWalkerInterfaceFactory<br/>_get_base_interface_cls()<br/>_get_mmarl_env_cls()"]
        MapdnInterfaceFactory["MapdnInterfaceFactory"]
        SumoInterfaceFactory["SumoInterfaceFactory"]
        
        BaseInterfaceFactory <|-- MultiWalkerInterfaceFactory
        BaseInterfaceFactory <|-- MapdnInterfaceFactory
        BaseInterfaceFactory <|-- SumoInterfaceFactory
        
        PETTINGZOO_MW -.->|"interface_factory"| MultiWalkerInterfaceFactory
        MAPDN -.->|"interface_factory"| MapdnInterfaceFactory
        SUMO -.->|"interface_factory"| SumoInterfaceFactory
    end
    
    subgraph Interface["Interface Layer"]
        MultiWalkerEnvInterface["MultiWalkerEnvInterface<br/>step(), get_obs_space()"]
        MapdnEnvInterface["MapdnEnvInterface<br/>step(), reset()"]
        SumoEnvInterface["SumoEnvInterface<br/>render(), close()"]
        
        MultiWalkerInterfaceFactory -->|"_get_base_interface_cls()"| MultiWalkerEnvInterface
    end
    
    subgraph Enhanced["Enhanced Layer"]
        MMARLMultiWalkerEnv["MMARLMultiWalkerEnv<br/>step() with hooks"]
        EnhancedMMARLEnv["EnhancedMMARLEnv<br/>before_step(), after_step()"]
        
        MultiWalkerInterfaceFactory -->|"_get_mmarl_env_cls()"| MMARLMultiWalkerEnv
        MMARLMultiWalkerEnv -.inherits.- MultiWalkerEnvInterface
        MMARLMultiWalkerEnv -.inherits.- EnhancedMMARLEnv
    end
    
    BaseEntrypoint["BaseEntrypoint<br/>env_args[_use_mmarl_env]"] -->|"env_id"| EnvId
    EnvId -->|"interface_factory"| MultiWalkerInterfaceFactory
    MultiWalkerInterfaceFactory -->|"make_train_env()"| MMARLMultiWalkerEnv
```

Sources: [/packages/MMARL/mmarl/framework/core/env/env_id.py#L1](/packages/MMARL/mmarl/framework/core/env/env_id.py#L1), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

### Adding a New Environment

To integrate a new environment (e.g., `MyEnv`), implement these components:

1. **Environment Interface** ([/base_mmarl_env_interface.py#L52](/base_mmarl_env_interface.py#L52))
   - Implement `MMARLEnv` protocol with `step()`, `reset()`, `render()`
   - Define observation/action spaces via `get_*_space()` methods

2. **Interface Factory** ([/interface_factory.py#L25](/interface_factory.py#L25))
   - Extend `BaseInterfaceFactory`
   - Implement `_get_base_interface_cls()`, `_get_mmarl_env_cls()`, `_get_env_config_cls()`

3. **Enhanced Environment** ([/enhanced_env.py#L31](/enhanced_env.py#L31))
   - Multiple inheritance: `class MMARLMyEnv(MyEnvInterface, EnhancedMMARLEnv)`
   - Automatically gains hook support for metrics, events, playbooks

4. **Environment Config** ([/configs.py#L372](/configs.py#L372))
   - Extend `BaseEnvConfig` with environment-specific parameters
   - Define `metric_cfgs`, `playbook_specs` fields

5. **Registry Entry** ([/env_id.py#L369](/env_id.py#L369))
   - Add enum member to `EnvId` with `interface_factory` field

Sources: [/packages/MMARL/mmarl/framework/core/env/env_id.py#L20](/packages/MMARL/mmarl/framework/core/env/env_id.py#L20), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

---

## Extension Mechanisms

The framework provides three composable extension points for customizing environment behavior without modifying core code.

### Extension Architecture

| Extension Type | Registration | Lifecycle Hooks | Configuration |
|----------------|-------------|-----------------|---------------|
| **Metric** | `METRIC_REGISTRY` dict | `reset()`, `step()`, `on_episode_end()`, `result()` | `MetricSpec(impl_id, params)` |
| **Event** | `EVENT_REGISTRY` dict | `on_reset()`, `before_step()`, `after_step()` | `EventSpec(impl_id, params)` |
| **Playbook** | `PLAYBOOK_REGISTRY` dict | `get_events()`, `apply_config_override()`, `on_reset()` | `PlaybookSpec(impl_id, params)` |

Sources: [/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1)

### Hook Execution Order in EnhancedMMARLEnv

```mermaid
sequenceDiagram
    participant OnPolicyBaseRunner
    participant EnhancedMMARLEnv
    participant BasePlaybook
    participant BaseEvent
    participant BaseMetric
    participant MultiWalkerEnvInterface
    
    Note over OnPolicyBaseRunner,MultiWalkerEnvInterface: Episode Reset
    OnPolicyBaseRunner->>EnhancedMMARLEnv: "reset()"
    
    loop "For each Event in _events"
        EnhancedMMARLEnv->>BaseEvent: "on_reset(env, ctx)"
        BaseEvent-->>EnhancedMMARLEnv: "Modify env state"
    end
    
    loop "For each Playbook in _playbooks"
        EnhancedMMARLEnv->>BasePlaybook: "on_reset(env, ctx)"
        BasePlaybook-->>EnhancedMMARLEnv: "Coordinate events"
    end
    
    EnhancedMMARLEnv->>MultiWalkerEnvInterface: "super().reset()"
    MultiWalkerEnvInterface-->>EnhancedMMARLEnv: "obs, share_obs, avail_actions"
    
    loop "For each Metric in _metrics"
        EnhancedMMARLEnv->>BaseMetric: "reset()"
    end
    
    EnhancedMMARLEnv-->>OnPolicyBaseRunner: "obs, share_obs, avail_actions"
    
    Note over OnPolicyBaseRunner,MultiWalkerEnvInterface: Environment Step
    OnPolicyBaseRunner->>EnhancedMMARLEnv: "step(actions)"
    
    loop "For each Event in _events"
        EnhancedMMARLEnv->>BaseEvent: "before_step(env, actions, ctx)"
    end
    
    loop "For each Playbook in _playbooks"
        EnhancedMMARLEnv->>BasePlaybook: "before_step(env, actions, ctx)"
    end
    
    EnhancedMMARLEnv->>MultiWalkerEnvInterface: "super().step(actions)"
    MultiWalkerEnvInterface-->>EnhancedMMARLEnv: "obs, rewards, dones, infos"
    
    loop "For each Event in _events"
        EnhancedMMARLEnv->>BaseEvent: "after_step(env, transition, ctx)"
    end
    
    loop "For each Playbook in _playbooks"
        EnhancedMMARLEnv->>BasePlaybook: "after_step(env, transition, ctx)"
    end
    
    loop "For each Metric in _metrics"
        EnhancedMMARLEnv->>BaseMetric: "step(transition)"
    end
    
    alt "Episode terminated (done[0] == True)"
        loop "For each Metric in _metrics"
            EnhancedMMARLEnv->>BaseMetric: "on_episode_end(stats)"
            BaseMetric-->>EnhancedMMARLEnv: "Finalize episode data"
        end
    end
    
    EnhancedMMARLEnv-->>OnPolicyBaseRunner: "obs, rewards, dones, infos, avail_actions"
```

**Hook Execution Guarantees:**

1. **Events execute before Playbooks** in both `on_reset()` and lifecycle hooks
2. **Playbooks coordinate multiple events** through `get_events()` method
3. **Metrics observe but never modify** environment state
4. **All hooks execute before/after core logic** - never during `super().step()`

Sources: [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L107](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L107), [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L218](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L218)

---

## Configuration System

The framework uses Hydra for declarative configuration with a two-stage transformation pipeline: (1) user-friendly `HydraRunConfig` → structured `ExperimentConfig`, (2) structured config → HARL's legacy dictionary format.

### Configuration Transformation Pipeline

```mermaid
flowchart LR
    subgraph User["User Layer"]
        config_py["config.py<br/>@hydra.main"]
        conf_yaml["conf/*.yaml<br/>env/algo/sweep"]
    end
    
    subgraph MMARL_Config["MMARL Configuration"]
        HydraRunConfig["HydraRunConfig<br/>mode, env_cfg, algo_cfg"]
        to_experiment["to_experiment()<br/>validate, convert"]
        ExperimentConfig["ExperimentConfig<br/>env_id, env_cfg, algo_id"]
    end
    
    subgraph Transform["Transformation"]
        _to_harl_config["_to_harl_config(mode)<br/>flatten to dicts"]
        args["args<br/>{env, algo, exp_name}"]
        algo_args["algo_args<br/>{train, eval, model}"]
        env_args["env_args<br/>{_mmarl_* keys}"]
    end
    
    subgraph HARL["HARL Execution"]
        Runner_init["OnPolicyBaseRunner.__init__<br/>or OffPolicyBaseRunner"]
        make_train_env["make_train_env(env_args)<br/>factory pattern"]
        ALGO_REGISTRY["ALGO_REGISTRY<br/>{MAPPO, HAPPO, HASAC}"]
    end
    
    conf_yaml --> config_py
    config_py --> HydraRunConfig
    HydraRunConfig --> to_experiment
    to_experiment --> ExperimentConfig
    
    ExperimentConfig --> _to_harl_config
    _to_harl_config --> args
    _to_harl_config --> algo_args
    _to_harl_config --> env_args
    
    args --> Runner_init
    algo_args --> Runner_init
    env_args --> make_train_env
    
    Runner_init --> make_train_env
    Runner_init --> ALGO_REGISTRY
```

**Key Transformation Methods:**

| Method | Location | Input | Output | Purpose |
|--------|----------|-------|--------|---------|
| `to_experiment()` | [/hydra_config.py#L116](/hydra_config.py#L116) | `HydraRunConfig` | `ExperimentConfig` | Select env/algo configs by `RunMode`, validate types |
| `_to_harl_config()` | [/entrypoint_base.py#L101](/entrypoint_base.py#L101) | `ExperimentConfig` | `{args, algo_args, env_args}` | Flatten to HARL format, inject `_mmarl_*` keys |
| `apply_config_override()` | [/base_playbook.py#L120](/base_playbook.py#L120) | `BaseEnvConfig` | `BaseEnvConfig` | Playbook modifies config before conversion |

**MMARL-Specific Injection:**

The transformation injects framework parameters via special `_mmarl_*` keys in `env_args`:

```python
env_args = {
    "_use_mmarl_env": True,
    "_mmarl_env_id": experiment.env_id,
    "_mmarl_env_cfg": active_env_cfg,
    "_mmarl_playbook_specs": active_env_cfg.playbook_specs,
    "_mmarl_metric_cfgs": active_env_cfg.metric_cfgs,
    "_mmarl_eval_playbook_specs": raw_env_cfg.eval_playbook_specs  # For eval mode
}
```

This design allows MMARL to pass custom configurations through HARL without modifying its internals.

Sources: [/packages/MMARL/mmarl/framework/core/hydra_config.py#L72](/packages/MMARL/mmarl/framework/core/hydra_config.py#L72), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101), [/packages/MMARL/mmarl/framework/core/configs.py#L372](/packages/MMARL/mmarl/framework/core/configs.py#L372)

---

## Checkpoint and Evaluation System

The framework provides batch evaluation tools for systematic model comparison across environments.

### Checkpoint Resolution Methods

| Method | Config Field | Example | Use Case |
|--------|-------------|---------|----------|
| Explicit Path | `checkpoint.path` | `/path/to/models` | Manual specification |
| Wandb Run | `checkpoint.run` | `1217-1530-42-158-pettingzoo_mw` | Download from cloud |
| Experiment Name | `checkpoint.from_experiment` | `251216_baseline99` | Auto-find latest |
| Relative Path | `checkpoint.relative_path` | `251216/train/models` | Results-relative |

Sources: [/packages/MMARL/mmarl/framework/core/configs.py#L68](/packages/MMARL/mmarl/framework/core/configs.py#L68)

### Evaluation Modes

The framework supports three evaluation patterns:

1. **Single Evaluation** ([/eval_entrypoint.py#L190](/eval_entrypoint.py#L190))
   - Load one checkpoint, evaluate in one environment
   - Collect metrics across multiple rollout threads
   - Output `metrics.json` and rich table summary

2. **Cross-Product Evaluation** (See [Checkpoint Evaluation System](#7))
   - Evaluate N checkpoints × M environments in parallel
   - Generate Excel file with one sheet per environment
   - Used for systematic model comparison

3. **Eval-Once Mode** ([/eval_entrypoint.py#L54](/eval_entrypoint.py#L54))
   - Collect only first episode from each thread
   - Reduces evaluation time for quick checks
   - Activated via `is_eval_once=True` parameter

Sources: [/packages/MMARL/mmarl/framework/core/eval_entrypoint.py#L1](/packages/MMARL/mmarl/framework/core/eval_entrypoint.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L705](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L705)

---

## Package Organization

The repository follows a monorepo structure with logical separation of concerns.

### Directory Structure

```
2512-mmarl/
├── packages/
│   ├── HARL/                    # Underlying RL framework
│   │   ├── harl/
│   │   │   ├── runners/         # OnPolicyBaseRunner, OffPolicyBaseRunner
│   │   │   ├── envs/            # Environment wrappers (VecEnv)
│   │   │   └── algorithms/      # Actor/Critic implementations
│   │
│   ├── MMARL/                   # Core framework
│   │   ├── mmarl/framework/
│   │   │   ├── core/            # Entrypoints, configs, base classes
│   │   │   │   ├── entrypoint_base.py
│   │   │   │   ├── configs.py
│   │   │   │   └── env/         # MMARLEnv, EnhancedMMARLEnv, factories
│   │   │   └── envs/            # Environment integrations
│   │   │       ├── multiwalker/
│   │   │       ├── mapdn/
│   │   │       ├── sumo/
│   │   │       └── overcooked/
│   │
│   ├── MMARL_custom/            # Custom environment extensions
│   │   └── mmarl_custom/
│   │       └── customized_envs/
│   │           ├── multiwalker_transient/
│   │           ├── multiwalker_transient_reward/
│   │           └── multiwalker_transient_continuous/
│   │
│   ├── MAPDN/                   # Power grid environment
│   ├── SUMO/                    # Traffic control environment
│   └── overcooked_ai/           # Cooperative task environment
│
└── sources/
    └── new_arch/
        └── runs/                # Experiment configurations
            └── YYMMDD/          # Date-organized runs
                └── exp_name/
                    ├── config.py        # Hydra entry point
                    └── logs/            # Execution logs
```

Sources: [/packages/MMARL/mmarl/framework/core/__init__.py#L1](/packages/MMARL/mmarl/framework/core/__init__.py#L1), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/entrypoint.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/entrypoint.py#L1)

---

## Design Principles

The codebase follows several architectural patterns to achieve extensibility and maintainability:

1. **Separation of Concerns**: MMARL (experiment management) sits on top of HARL (RL algorithms) without modifying it
2. **Protocol-Based Interfaces**: `MMARLEnv` protocol enables duck-typed environment integration
3. **Registry Pattern**: Enums (`EnvId`, `AlgoId`) map identifiers to factory instances
4. **Factory Pattern**: `BaseInterfaceFactory` encapsulates environment instantiation logic
5. **Composition Over Inheritance**: `EnhancedMMARLEnv` uses multiple inheritance to combine interface and hooks
6. **Declarative Configuration**: Hydra dataclasses with `to_experiment()` conversion pipeline
7. **Zero-Intrusion Extension**: Metrics, events, and playbooks added without modifying base classes

Sources: [/packages/MMARL/mmarl/framework/core/customized_env.py#L1](/packages/MMARL/mmarl/framework/core/customized_env.py#L1), [/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L52](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L52), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

---

