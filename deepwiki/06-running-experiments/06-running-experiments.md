# Running Experiments

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [.vscode/settings.json](/.vscode/settings.json)
- [packages/MMARL/mmarl/framework/core/customized_env.py](/packages/MMARL/mmarl/framework/core/customized_env.py)
- [packages/MMARL/mmarl/framework/core/debug/__init__.py](/packages/MMARL/mmarl/framework/core/debug/__init__.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/debug/__init__.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/debug/__init__.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/debug/mw_debug_session.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/debug/mw_debug_session.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/__init__.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/__init__.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py)
- [sources/new_arch/eval_runs/260113/sumo_baseline/eval.py](/sources/new_arch/eval_runs/260113/sumo_baseline/eval.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/config_n2_baseline.py](/sources/new_arch/runs/260116/variable_n_curriculum/config_n2_baseline.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/config_n5_baseline.py](/sources/new_arch/runs/260116/variable_n_curriculum/config_n5_baseline.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/config_n6_baseline.py](/sources/new_arch/runs/260116/variable_n_curriculum/config_n6_baseline.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/config_n7_baseline.py](/sources/new_arch/runs/260116/variable_n_curriculum/config_n7_baseline.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/config_n8_baseline.py](/sources/new_arch/runs/260116/variable_n_curriculum/config_n8_baseline.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/config_n9_baseline.py](/sources/new_arch/runs/260116/variable_n_curriculum/config_n9_baseline.py)
- [sources/new_arch/runs/260116/variable_n_curriculum/run_baseline.sh](/sources/new_arch/runs/260116/variable_n_curriculum/run_baseline.sh)
- [sources/new_arch/runs/260118/run.sh](/sources/new_arch/runs/260118/run.sh)

</details>



This page provides a practical guide to launching and managing experiments in the MMARL framework. It covers command-line invocation, configuration structure, execution modes, and batch processing patterns. 

For details on specific experiment types, see:
- Training configuration and monitoring: [Training Experiments](#6.1)
- Evaluation task setup and checkpoint testing: [Evaluation Experiments](#6.2)
- Visualization and rendering options: [Rendering and Visualization](#6.3)
- Experiment tracking and metrics: [Wandb Integration](#6.4)
- Interactive debugging tools: [Debug System](#6.5)

For information about the checkpoint evaluation infrastructure, see [Checkpoint Evaluation System](#7).

---

## Command-Line Interface

All experiments are executed through Python configuration files using the `uv` package manager:

```bash
uv run python sources/new_arch/runs/YYMMDD/experiment_name/config.py
```

The framework uses **Hydra** for configuration management, allowing command-line overrides:

```bash
# Override training parameters
uv run python config.py mode=TRAIN algo_cfg.train.n_rollout_threads=16

# Override environment parameters  
uv run python config.py env_cfg.n_walkers=5 eval_env_cfg.n_walkers=5

# Change execution mode
uv run python config.py mode=EVAL checkpoint.path=/path/to/model.pt
```

**Sources:** [/packages/MMARL/mmarl/framework/core/customized_env.py#L131](/packages/MMARL/mmarl/framework/core/customized_env.py#L131)

---

## Execution Flow

The following diagram shows how a command-line invocation is processed through the framework layers:

```mermaid
graph TB
    CLI["Command Line<br/>uv run python config.py"]
    Hydra["@hydra.main<br/>Hydra Decorator"]
    Main["main(cfg: RunConfig)"]
    CustomizedEnv["CustomizedEnv.run(cfg)"]
    
    subgraph "Configuration Processing"
        ToObject["OmegaConf.to_object()<br/>DictConfig → Dataclass"]
        InferPaths["_infer_directories()<br/>_infer_mnemonic()"]
        GenerateGroup["PathManager.generate_run_group()<br/>YYMMDD_HHMM_EnvName"]
    end
    
    subgraph "Snapshot Creation"
        SnapshotMgr["SnapshotManager<br/>create_snapshots()"]
        CodeSnapshot["Code Snapshot<br/>results/run_group/snapshot/"]
        ConfigSnapshot["Config Snapshot<br/>logs/run_group/config.yaml"]
    end
    
    subgraph "Entrypoint Execution"
        ToExperiment["cfg.to_experiment()<br/>ExperimentConfig"]
        GetEntrypoint["get_entrypoint(mode)<br/>TrainEntrypoint | EvalEntrypoint | RenderEntrypoint"]
        RunEntrypoint["entrypoint.run()<br/>mnemonic (train) or ()"]
    end
    
    CLI --> Hydra
    Hydra --> Main
    Main --> CustomizedEnv
    CustomizedEnv --> ToObject
    ToObject --> InferPaths
    InferPaths --> GenerateGroup
    GenerateGroup --> SnapshotMgr
    SnapshotMgr --> CodeSnapshot
    SnapshotMgr --> ConfigSnapshot
    CodeSnapshot --> ToExperiment
    ConfigSnapshot --> ToExperiment
    ToExperiment --> GetEntrypoint
    GetEntrypoint --> RunEntrypoint
```

**Sources:** [/packages/MMARL/mmarl/framework/core/customized_env.py#L131](/packages/MMARL/mmarl/framework/core/customized_env.py#L131)

---

## Execution Modes

The framework supports seven execution modes, specified via the `mode` parameter in configuration:

| Mode | Purpose | Required Parameters | Typical Use Case |
|------|---------|---------------------|------------------|
| `TRAIN` | Train agents from scratch or resume | `env_cfg`, `algo_cfg` | Primary training loop with periodic evaluation |
| `EVAL` | Evaluate trained checkpoint | `checkpoint`, `eval_env_cfg`, `eval_algo_cfg` | Comprehensive checkpoint testing |
| `RENDER` | Visualize agent behavior | `checkpoint`, `render_cfg` | Generate videos or interactive visualization |
| `EVAL_ONCE` | Single evaluation pass | `checkpoint`, `eval_env_cfg` | Quick checkpoint verification |
| `EVAL_EVERY` | Thread-synchronized evaluation | `checkpoint`, `eval_env_cfg` | Grid-based systematic testing |
| `DEBUG` | Interactive debugging | `checkpoint`, `debug_handler` | Step-through debugging with TensorBoard |
| `DEBUG_SESSION` | Scripted debugging | `checkpoint`, `debug_session` | Automated diagnostic routines |
| `SWEEP` | Hyperparameter search | `sweep`, `config_file_path` | Multi-run parameter optimization |

**Mode Selection Logic:**

```mermaid
graph TD
    Start["cfg.mode"]
    
    CheckSweep{"mode == 'sweep'?"}
    RunSweep["BaseSweepEntrypoint<br/>_run_sweep()"]
    
    CheckEval{"mode in eval modes?"}
    CheckCheckpoint{"checkpoint configured?"}
    ErrorNoCheckpoint["Error: Checkpoint required"]
    
    CheckDebug{"mode == 'debug'?"}
    CheckHandler{"debug_handler provided?"}
    ErrorNoHandler["Error: Handler required"]
    
    CheckDebugSession{"mode == 'debug_session'?"}
    CheckSessionCfg{"debug_session configured?"}
    ErrorNoSession["Error: Session config required"]
    
    GetBundle["get_entrypoints()<br/>EntrypointBundle"]
    SelectMode["Select entrypoint by mode<br/>train | eval | render | debug"]
    CreateEntrypoint["Instantiate entrypoint<br/>(experiment, checkpoint)"]
    RunEntrypoint["entrypoint.run()"]
    
    Start --> CheckSweep
    CheckSweep -->|Yes| RunSweep
    CheckSweep -->|No| CheckEval
    
    CheckEval -->|Yes| CheckCheckpoint
    CheckCheckpoint -->|No| ErrorNoCheckpoint
    CheckCheckpoint -->|Yes| GetBundle
    
    CheckEval -->|No| CheckDebug
    CheckDebug -->|Yes| CheckHandler
    CheckHandler -->|No| ErrorNoHandler
    CheckHandler -->|Yes| GetBundle
    
    CheckDebug -->|No| CheckDebugSession
    CheckDebugSession -->|Yes| CheckSessionCfg
    CheckSessionCfg -->|No| ErrorNoSession
    CheckSessionCfg -->|Yes| GetBundle
    
    CheckDebugSession -->|No| GetBundle
    
    GetBundle --> SelectMode
    SelectMode --> CreateEntrypoint
    CreateEntrypoint --> RunEntrypoint
```

**Sources:** [/packages/MMARL/mmarl/framework/core/customized_env.py#L161](/packages/MMARL/mmarl/framework/core/customized_env.py#L161), [/packages/MMARL/mmarl/framework/core/customized_env.py#L212](/packages/MMARL/mmarl/framework/core/customized_env.py#L212)

---

## Configuration File Structure

Every experiment is defined by a `config.py` file that follows this standard structure:

```python
# Import framework components
import hydra
from hydra.core.config_store import ConfigStore
from dataclasses import dataclass, field

# Import environment-specific components
from mmarl_custom.customized_envs.environment_name import CustomizedEnvClass
from mmarl_custom.customized_envs.environment_name.exp_config import BaseRunConfig

# Define experiment configuration
@dataclass
class RunConfig(BaseRunConfig):
    """Experiment-specific configuration"""
    mode: RunMode = RunMode.TRAIN
    
    env_cfg: EnvConfig = field(default_factory=lambda: EnvConfig(...))
    algo_cfg: AlgoConfig = field(default_factory=lambda: AlgoConfig(...))
    eval_env_cfg: EvalEnvConfig = field(default_factory=lambda: EvalEnvConfig(...))

# Register with Hydra
cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

# Entry point
@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    CustomizedEnvClass.run(cfg)

if __name__ == "__main__":
    main()
```

**Key Components:**

1. **RunConfig dataclass**: Inherits from environment-specific base config, defines experiment parameters
2. **ConfigStore registration**: Enables Hydra's structured configuration system
3. **@hydra.main decorator**: Activates Hydra's configuration management and command-line override parsing
4. **CustomizedEnv.run()**: Unified entry point that orchestrates the entire execution pipeline

**Sources:** [/sources/new_arch/runs/260116/variable_n_curriculum/config_n2_baseline.py#L1](/sources/new_arch/runs/260116/variable_n_curriculum/config_n2_baseline.py#L1)

---

## Path Management and Reproducibility

The framework maintains a consistent directory structure for experiment artifacts:

```mermaid
graph TB
    subgraph "Inferred Paths"
        ConfigFile["config.py<br/>sources/new_arch/runs/YYMMDD/exp_name/"]
        NewArch["new_arch/<br/>(found by walking up)"]
        ResultsBase["results/<br/>new_arch/results/"]
        LogsBase["logs/<br/>config.py parent dir"]
    end
    
    subgraph "Run Group Generation"
        EnvId["env_id from env_cfg"]
        Timestamp["Current timestamp<br/>YYMMDD_HHMM"]
        RunGroup["run_group<br/>YYMMDD_HHMM_EnvName"]
        ManualPath["manual_path override<br/>(optional)"]
    end
    
    subgraph "Output Structure"
        ResultsRun["results/{run_group}/<br/>result/train/ or result/eval/"]
        LogsRun["logs/{run_group}/<br/>config_snapshot.yaml"]
        Snapshot["results/{run_group}/snapshot/<br/>code snapshot"]
    end
    
    ConfigFile --> NewArch
    NewArch --> ResultsBase
    ConfigFile --> LogsBase
    
    EnvId --> Timestamp
    Timestamp --> RunGroup
    ManualPath -.override.-> RunGroup
    
    RunGroup --> ResultsRun
    RunGroup --> LogsRun
    RunGroup --> Snapshot
```

**Path Inference Logic:**

| Path Type | Inference Method | Example |
|-----------|------------------|---------|
| `results_dir` | Walk up from config.py to `new_arch/`, append `results/` | `sources/new_arch/results/` |
| `logs_dir` | config.py parent directory + `logs/` | `sources/new_arch/runs/260116/exp_name/logs/` |
| `run_group` | `PathManager.generate_run_group(env_name)` or manual override | `260116_1430_MultiWalker` |
| `mnemonic` | Extract from path: `runs/YYMMDD/{mnemonic}/config.py` | `multiwalker_curriculum` |

**Snapshot Creation:**

Before execution begins, `SnapshotManager` captures:
1. **Code snapshot**: Complete source tree at `results/{run_group}/snapshot/`
2. **Config snapshot**: Resolved YAML configuration at `logs/{run_group}/config_snapshot.yaml`

This ensures experiments can be reproduced even as code evolves.

**Sources:** [/packages/MMARL/mmarl/framework/core/customized_env.py#L414](/packages/MMARL/mmarl/framework/core/customized_env.py#L414), [/packages/MMARL/mmarl/framework/core/customized_env.py#L175](/packages/MMARL/mmarl/framework/core/customized_env.py#L175)

---

## Command-Line Override Patterns

Hydra enables flexible parameter modification without editing config files:

### Training Overrides

```bash
# Adjust training duration
uv run python config.py algo_cfg.train.num_env_steps=50000000

# Modify parallelism
uv run python config.py \
    algo_cfg.train.n_rollout_threads=32 \
    algo_cfg.eval.n_eval_rollout_threads=16

# Change random seed
uv run python config.py algo_cfg.seed=12345
```

### Environment Overrides

```bash
# Modify environment parameters
uv run python config.py \
    env_cfg.n_walkers=5 \
    env_cfg.forward_reward=10.0 \
    env_cfg.terminate_reward=-100.0

# Override evaluation environment (different from training)
uv run python config.py \
    eval_env_cfg.n_walkers=7 \
    'eval_env_cfg.eval_playbook_specs=[...]'
```

### Mode and Checkpoint Overrides

```bash
# Switch to evaluation mode
uv run python config.py \
    mode=EVAL \
    checkpoint.path=results/260116_1430_MultiWalker/result/train/models/walker_0/actor.pt

# Use checkpoint from another experiment
uv run python config.py \
    mode=RENDER \
    checkpoint.from_experiment=260115_2130_MultiWalker \
    checkpoint.relative_path=result/train/models
```

**Sources:** [/packages/MMARL/mmarl/framework/core/customized_env.py#L144](/packages/MMARL/mmarl/framework/core/customized_env.py#L144), [/sources/new_arch/eval_runs/260113/sumo_baseline/eval.py#L52](/sources/new_arch/eval_runs/260113/sumo_baseline/eval.py#L52)

---

## Batch Execution with Tmux

For running multiple experiments in parallel, the framework provides shell script orchestration patterns:

**Tmux Execution Pattern:**

```mermaid
graph LR
    subgraph "Shell Script"
        ScriptStart["run.sh"]
        ExpList["EXPERIMENTS array<br/>name:description pairs"]
        StartFunc["start_experiment()<br/>Create tmux session"]
    end
    
    subgraph "Tmux Sessions"
        Session1["tmux: exp_1<br/>uv run config_1.py"]
        Session2["tmux: exp_2<br/>uv run config_2.py"]
        SessionN["tmux: exp_N<br/>uv run config_N.py"]
    end
    
    subgraph "Monitoring"
        Logs["logs/exp_1.log<br/>logs/exp_2.log<br/>logs/exp_N.log"]
        Status["run.sh status<br/>Show running sessions"]
    end
    
    ScriptStart --> ExpList
    ExpList --> StartFunc
    StartFunc --> Session1
    StartFunc --> Session2
    StartFunc --> SessionN
    
    Session1 --> Logs
    Session2 --> Logs
    SessionN --> Logs
    
    Status --> Session1
    Status --> Session2
    Status --> SessionN
```

**Tmux Script Structure:**

```bash
#!/bin/bash

# Configuration
SESSION_PREFIX="experiment_batch"
BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${BASE_DIR}/logs"

# Experiment definitions
declare -a EXPERIMENTS=(
    "exp_1:Description of experiment 1"
    "exp_2:Description of experiment 2"
    "exp_n:Description of experiment N"
)

# Start function
start_experiment() {
    local exp_name=$1
    local session_name="${SESSION_PREFIX}_${exp_name}"
    local config_path="${BASE_DIR}/${exp_name}/config.py"
    local log_file="${LOG_DIR}/${exp_name}.log"
    
    # Kill existing session if present
    tmux has-session -t "${session_name}" 2>/dev/null && \
        tmux kill-session -t "${session_name}"
    
    # Create new session and run experiment
    tmux new-session -d -s "${session_name}" \
        "cd ${BASE_DIR}/../../../.. && \
         uv run python ${config_path} 2>&1 | tee ${log_file}"
}

# Execute all experiments
for exp_info in "${EXPERIMENTS[@]}"; do
    IFS=':' read -r exp_name description <<< "$exp_info"
    start_experiment "${exp_name}" "${description}"
    sleep 2  # Stagger launches
done
```

**Common Commands:**

| Command | Purpose |
|---------|---------|
| `./run.sh start` | Launch all experiments in separate tmux sessions |
| `./run.sh status` | Show which experiments are running |
| `./run.sh stop` | Terminate all experiments |
| `tmux ls` | List all tmux sessions |
| `tmux attach -t session_name` | Attach to a running session |
| `tail -f logs/exp_name.log` | Monitor experiment output |

**Tmux Session Management:**

- **Detach**: `Ctrl+B, D` - Leave session running in background
- **Kill**: `Ctrl+C` inside session - Stop the experiment
- **Reattach**: `tmux attach -t session_name` - Return to detached session

**Sources:** [/sources/new_arch/runs/260118/run.sh#L1](/sources/new_arch/runs/260118/run.sh#L1), [/sources/new_arch/runs/260116/variable_n_curriculum/run_baseline.sh#L1](/sources/new_arch/runs/260116/variable_n_curriculum/run_baseline.sh#L1)

---

## CustomizedEnv and Entrypoint Resolution

The `BaseCustomizedEnv` class serves as the central orchestrator, mapping modes to appropriate entrypoints:

```mermaid
graph TB
    subgraph "CustomizedEnv Hierarchy"
        BaseCustomizedEnv["BaseCustomizedEnv<br/>(Abstract)"]
        ConcreteEnv["MultiWalkerSlopeTerrainEnv<br/>MapdnCurriculumEnv<br/>SumoCurriculumEnv"]
        
        BaseCustomizedEnv --> ConcreteEnv
    end
    
    subgraph "Required Implementations"
        ConfigCls["default_config_cls<br/>Class attribute"]
        GetEntrypoints["get_entrypoints()<br/>Returns EntrypointBundle"]
    end
    
    subgraph "EntrypointBundle"
        Bundle["EntrypointBundle<br/>train: TrainEntrypoint<br/>eval: EvalEntrypoint<br/>render: RenderEntrypoint<br/>debug?: DebugEntrypoint<br/>eval_once?: EvalEntrypoint<br/>eval_every?: EvalEntrypoint<br/>debug_session?: DebugSessionEntrypoint<br/>sweep?: SweepEntrypoint"]
    end
    
    subgraph "Execution Flow"
        Run["CustomizedEnv.run(cfg)"]
        GetMode["cfg.mode → mode string"]
        GetEP["get_entrypoint(mode)"]
        Instantiate["Instantiate with<br/>ExperimentConfig + CheckpointConfig"]
        Execute["entrypoint.run()"]
    end
    
    ConcreteEnv --> ConfigCls
    ConcreteEnv --> GetEntrypoints
    GetEntrypoints --> Bundle
    
    Bundle --> Run
    Run --> GetMode
    GetMode --> GetEP
    GetEP --> Instantiate
    Instantiate --> Execute
```

**Entrypoint Selection Rules:**

1. **eval_once mode**: Uses `eval_once` entrypoint if available, else `eval` with `is_eval_once=True`
2. **eval_every mode**: Uses `eval_every` entrypoint if available, else `eval` with `is_eval_every=True`
3. **debug mode**: Requires `debug` entrypoint and `debug_handler` parameter
4. **debug_session mode**: Requires `debug_session` entrypoint and `debug_session` config
5. **sweep mode**: Uses `sweep` entrypoint if available, else `BaseSweepEntrypoint`
6. **train/eval/render**: Uses corresponding entrypoints from bundle

**Entrypoint Instantiation Patterns:**

| Mode | Constructor Signature |
|------|----------------------|
| `train` | `TrainEntrypoint(experiment: ExperimentConfig, checkpoint?: CheckpointConfig)` |
| `eval` | `EvalEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig)` |
| `render` | `RenderEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig)` |
| `debug` | `DebugEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig, handler: BaseDebugHandler)` |
| `debug_session` | `DebugSessionEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig, debug_session_cfg: DebugSessionConfig)` |

**Sources:** [/packages/MMARL/mmarl/framework/core/customized_env.py#L59](/packages/MMARL/mmarl/framework/core/customized_env.py#L59), [/packages/MMARL/mmarl/framework/core/customized_env.py#L222](/packages/MMARL/mmarl/framework/core/customized_env.py#L222), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/__init__.py#L25](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/__init__.py#L25), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26)

---

## Override System and Environment Customization

The override system allows customized environments to inject specialized implementations without modifying core framework code:

```mermaid
graph TB
    subgraph "Entrypoint Initialization"
        EntrypointInit["Entrypoint.__init__()"]
        OverrideCfg["SlopeTerrainOverrideConfig()<br/>MapdnTransientOverrideConfig()"]
        ConfigureCall["override_cfg.configure()"]
    end
    
    subgraph "Override Registration"
        OverrideConfig["OverrideConfig.configure()"]
        
        EnvRegistry["ENV_REGISTRY.register()<br/>env_id → env_class"]
        MetricRegistry["METRIC_REGISTRY.register()<br/>impl_id → metric_class"]
        EventRegistry["EVENT_REGISTRY.register()<br/>impl_id → event_class"]
        PlaybookRegistry["PLAYBOOK_REGISTRY.register()<br/>impl_id → playbook_class"]
    end
    
    subgraph "Runtime Resolution"
        InterfaceFactory["BaseInterfaceFactory<br/>_create_env_instance()"]
        EnvLookup["ENV_REGISTRY.get(env_id)"]
        MetricLookup["METRIC_REGISTRY.create_from_spec()"]
        EventLookup["EVENT_REGISTRY.create_from_spec()"]
    end
    
    EntrypointInit --> OverrideCfg
    OverrideCfg --> ConfigureCall
    ConfigureCall --> OverrideConfig
    
    OverrideConfig --> EnvRegistry
    OverrideConfig --> MetricRegistry
    OverrideConfig --> EventRegistry
    OverrideConfig --> PlaybookRegistry
    
    InterfaceFactory --> EnvLookup
    InterfaceFactory --> MetricLookup
    InterfaceFactory --> EventLookup
```

**Override Timing Requirement:**

Overrides **must** be configured in the entrypoint constructor **before** calling `super().__init__()`:

```python
class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig | None = None):
        # Configure overrides BEFORE super().__init__()
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()
        
        # Now initialize base class (which will use registered overrides)
        super().__init__(experiment, checkpoint)
```

This ensures that when the base entrypoint creates environments, the customized implementations are already registered in the appropriate registries.

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26)

---

## Summary

The MMARL experiment execution system provides:

1. **Unified Command Interface**: All experiments use `uv run python config.py` with Hydra overrides
2. **Mode Flexibility**: Seven execution modes (train, eval, render, eval_once, eval_every, debug, debug_session, sweep) handled through single entry point
3. **Path Consistency**: Automatic path inference ensures reproducible experiment organization
4. **Snapshot Management**: Code and configuration snapshots enable exact reproduction
5. **Batch Orchestration**: Tmux scripts enable parallel experiment execution with monitoring
6. **Override System**: Environment-specific customizations through registry injection

The next sections detail specific experiment types and their configurations.

---

