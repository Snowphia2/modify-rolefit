# Checkpoint Evaluation System

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/early_stop_metric.py](/packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/early_stop_metric.py)
- [packages/MMARL/mmarl/framework/envs/sumo/mmarl/metrics/base_metric.py](/packages/MMARL/mmarl/framework/envs/sumo/mmarl/metrics/base_metric.py)
- [packages/MMARL/mmarl/framework/tools/checkpoint_eval.py](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py)
- [sources/new_arch/eval_runs/260108/terrain_comparison/eval.py](/sources/new_arch/eval_runs/260108/terrain_comparison/eval.py)
- [sources/new_arch/eval_runs/260109/mapdn_baseline/eval.py](/sources/new_arch/eval_runs/260109/mapdn_baseline/eval.py)
- [sources/new_arch/eval_runs/checkpoints.py](/sources/new_arch/eval_runs/checkpoints.py)
- [sources/new_arch/runs/260107/transient_continuous_phase2/eval_single_disturbance_config.py](/sources/new_arch/runs/260107/transient_continuous_phase2/eval_single_disturbance_config.py)
- [sources/new_arch/runs/260112/split_outage_curriculum/run_all.sh](/sources/new_arch/runs/260112/split_outage_curriculum/run_all.sh)
- [sources/new_arch/runs/260112/split_weight_curriculum/config_phase_reward.py](/sources/new_arch/runs/260112/split_weight_curriculum/config_phase_reward.py)
- [sources/new_arch/runs/260113/mapdn_transient_curriculum/config_phase.py](/sources/new_arch/runs/260113/mapdn_transient_curriculum/config_phase.py)
- [sources/new_arch/runs/260113/mapdn_transient_curriculum/phase_sweep.yaml](/sources/new_arch/runs/260113/mapdn_transient_curriculum/phase_sweep.yaml)
- [sources/new_arch/runs/260113/mapdn_transient_curriculum/run_all.sh](/sources/new_arch/runs/260113/mapdn_transient_curriculum/run_all.sh)
- [sources/new_arch/runs/260116/variable_n_curriculum/run.sh](/sources/new_arch/runs/260116/variable_n_curriculum/run.sh)

</details>



## Purpose and Scope

The Checkpoint Evaluation System provides batch evaluation infrastructure for systematically comparing trained model checkpoints across different environments and configurations. It enables:

- **Reproducible evaluation**: Checkpoint and environment definitions stored as code
- **Parallel execution**: Concurrent evaluation of multiple checkpoints to utilize compute resources
- **Flexible comparison matrices**: Test N checkpoints in 1 environment (single-task) or N checkpoints × M environments (cross-product)
- **Automated reporting**: Parse metrics from individual runs and generate summary CSV/Excel files
- **Reproducibility scripts**: Auto-generate shell scripts to re-run evaluations

This page documents the batch evaluation tools (`EvalRunner`, `CrossProductEvalRunner`, `InteractiveSelector`) and the registry system for organizing checkpoints and environments. For information about individual evaluation experiments, see [Evaluation Experiments](#6.2). For details about the metrics system that produces the underlying data, see [Metrics System](#5.1).

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1)

---

## System Architecture

The checkpoint evaluation system consists of registries (definitions), task configurations, execution runners, and results processing.

```mermaid
graph TB
    subgraph "Definition Layer"
        CKPT_REG["ALL_CHECKPOINTS<br/>dict[str, TrainedCheckpointSpec]"]
        ENV_REG["ALL_ENVS<br/>dict[str, EnvSpec]"]
        
        CKPT_SPEC["TrainedCheckpointSpec<br/>name, path, default_overrides"]
        ENV_SPEC["EnvSpec<br/>name, module_path, default_overrides"]
        
        CKPT_REG --> CKPT_SPEC
        ENV_REG --> ENV_SPEC
    end
    
    subgraph "Task Configuration Layer"
        EVAL_TASK["EvalTaskConfig<br/>N checkpoints × 1 env"]
        CROSS_TASK["CrossProductEvalConfig<br/>N checkpoints × M envs"]
        
        EVAL_TASK --> CKPT_SPEC
        CROSS_TASK --> CKPT_SPEC
        CROSS_TASK --> ENV_SPEC
    end
    
    subgraph "Execution Layer"
        EVAL_RUNNER["EvalRunner<br/>._build_command()<br/>._run_parallel()"]
        CROSS_RUNNER["CrossProductEvalRunner<br/>._build_command()<br/>._run_parallel()"]
        INTERACTIVE["InteractiveSelector<br/>.select_checkpoints()<br/>.run_interactive()"]
        
        EVAL_TASK --> EVAL_RUNNER
        CROSS_TASK --> CROSS_RUNNER
        CKPT_REG --> INTERACTIVE
        INTERACTIVE --> EVAL_RUNNER
    end
    
    subgraph "Subprocess Execution"
        CMD_BUILD["Build Commands<br/>uv run -m module_path<br/>+ overrides"]
        SUBPROCESS["subprocess.Popen<br/>Parallel execution"]
        
        EVAL_RUNNER --> CMD_BUILD
        CROSS_RUNNER --> CMD_BUILD
        CMD_BUILD --> SUBPROCESS
    end
    
    subgraph "Results Processing"
        METRICS_JSON["metrics.json<br/>per checkpoint/env"]
        PARSE["._parse_metrics()<br/>Extract statistics"]
        CSV["._generate_csv()<br/>Summary table"]
        EXCEL["._generate_excel()<br/>Multi-sheet workbook"]
        
        SUBPROCESS --> METRICS_JSON
        METRICS_JSON --> PARSE
        PARSE --> CSV
        PARSE --> EXCEL
    end
    
    subgraph "Output Artifacts"
        SUMMARY["summary_{timestamp}.csv<br/>or .xlsx"]
        REPRODUCE["reproduce.sh<br/>Reproducibility script"]
        
        CSV --> SUMMARY
        EXCEL --> SUMMARY
        EVAL_RUNNER --> REPRODUCE
        CROSS_RUNNER --> REPRODUCE
    end
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1)

---

## Core Data Structures

### TrainedCheckpointSpec

Defines a trained checkpoint for evaluation.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Mnemonic identifier (e.g., `"baseline_run_fast"`) |
| `path` | `str` | Absolute path to checkpoint directory containing models |
| `default_overrides` | `list[str]` | Hydra parameters applied when evaluating this checkpoint (e.g., `["eval_env_cfg.baseline_compatible_obs=True"]`) |

**Example**:
```python
BASELINE_RUN_FAST = TrainedCheckpointSpec(
    name="baseline_run_fast",
    path="/root/proj/.../models",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L25](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L25), [/sources/new_arch/eval_runs/checkpoints.py#L20](/sources/new_arch/eval_runs/checkpoints.py#L20)

---

### EnvSpec

Defines an evaluation environment configuration.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Mnemonic identifier (e.g., `"baseline_env"`) |
| `module_path` | `str` | Python module path to run (e.g., `"sources.new_arch.runs.260102.transient_baseline.config"`) |
| `default_overrides` | `list[str]` | Hydra parameters specific to this environment (e.g., `["eval_env_cfg.terrain_roughness=0"]`) |

**Example**:
```python
BASELINE_ENV = EnvSpec(
    name="baseline_env",
    module_path="sources.new_arch.runs.251225.baseline_gamma999.config",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L36](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L36), [/sources/new_arch/eval_runs/envs.py#L14](/sources/new_arch/eval_runs/envs.py#L14)

---

### EvalTaskConfig

Defines a single-environment evaluation task (N checkpoints tested in 1 environment).

| Field | Type | Description |
|-------|------|-------------|
| `task_name` | `str` | Task identifier (e.g., `"terrain_comparison"`) |
| `module_path` | `str` | Python module path to run for all checkpoints |
| `checkpoints` | `list[TrainedCheckpointSpec]` | List of checkpoints to evaluate |
| `extra_overrides` | `list[str]` | Additional Hydra parameters applied to all evaluations |
| `parallel` | `bool` | Whether to execute checkpoints in parallel (default: `True`) |
| `n_threads` | `int` | Number of threads per evaluation (default: 15) |

**Example**:
```python
task = EvalTaskConfig(
    task_name="terrain_comparison",
    module_path="sources.new_arch.runs.260107.transient_continuous_phase2.config",
    checkpoints=[BASELINE_NORMAL, TRANSIENT_REWARD_BEST],
    extra_overrides=["eval_env_cfg.terrain_roughness=0"],
    parallel=True,
)
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L47](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L47), [/sources/new_arch/eval_runs/260108/terrain_comparison.py#L20](/sources/new_arch/eval_runs/260108/terrain_comparison.py#L20)

---

### CrossProductEvalConfig

Defines a cross-product evaluation task (N checkpoints × M environments).

| Field | Type | Description |
|-------|------|-------------|
| `task_name` | `str` | Task identifier (e.g., `"cross_env_comparison"`) |
| `envs` | `list[EnvSpec]` | List of M environments |
| `checkpoints` | `list[TrainedCheckpointSpec]` | List of N checkpoints |
| `extra_overrides` | `list[str]` | Global parameters applied to all evaluations |
| `parallel` | `bool` | Whether to execute in parallel (default: `True`) |
| `n_threads` | `int` | Number of threads per evaluation (default: 10) |

**Example**:
```python
task = CrossProductEvalConfig(
    task_name="cross_env_comparison",
    envs=[BASELINE_ENV, TRANSIENT_CONTINUOUS_ENV],
    checkpoints=[BASELINE_NORMAL, TRANSIENT_REWARD_BEST],
    extra_overrides=["eval_algo_cfg.eval.eval_episodes=100"],
    parallel=True,
)
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L61](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L61), [/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L25](/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L25)

---

## Command Construction

Both `EvalRunner` and `CrossProductEvalRunner` build subprocess commands by merging overrides from multiple sources.

### Override Merge Order (EvalTaskConfig)

```mermaid
graph LR
    BASE["Base Command<br/>uv run -m module_path<br/>mode=EVAL<br/>checkpoint.path=..."]
    CKPT["Checkpoint Defaults<br/>checkpoint.default_overrides"]
    TASK["Task Overrides<br/>extra_overrides"]
    RUN_GROUP["Run Group<br/>+run_group.manual_path=..."]
    FINAL["Final Command"]
    
    BASE --> CKPT
    CKPT --> TASK
    TASK --> RUN_GROUP
    RUN_GROUP --> FINAL
```

**Command template** (single environment):
```bash
uv run -m {module_path} \
  mode=EVAL \
  checkpoint.path="{checkpoint.path}" \
  {checkpoint.default_overrides...} \
  {task.extra_overrides...} \
  +run_group.manual_path="eval_runs/{task_name}/{checkpoint_name}"
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86)

---

### Override Merge Order (CrossProductEvalConfig)

```mermaid
graph LR
    BASE["Base Command<br/>uv run -m env.module_path<br/>mode=EVAL<br/>checkpoint.path=..."]
    ENV["Environment Defaults<br/>env.default_overrides"]
    CKPT["Checkpoint Defaults<br/>checkpoint.default_overrides"]
    TASK["Task Overrides<br/>extra_overrides"]
    RUN_GROUP["Run Group<br/>+run_group.manual_path=..."]
    FINAL["Final Command"]
    
    BASE --> ENV
    ENV --> CKPT
    CKPT --> TASK
    TASK --> RUN_GROUP
    RUN_GROUP --> FINAL
```

**Command template** (cross-product):
```bash
uv run -m {env.module_path} \
  mode=EVAL \
  checkpoint.path="{checkpoint.path}" \
  {env.default_overrides...} \
  {checkpoint.default_overrides...} \
  {task.extra_overrides...} \
  +run_group.manual_path="eval_runs/{task_name}/{env_name}/{checkpoint_name}"
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L566](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L566)

---

## Parallel Execution

Both runners support parallel execution via `subprocess.Popen`.

### Execution Flow

```mermaid
sequenceDiagram
    participant Runner
    participant Popen1
    participant Popen2
    participant PopenN
    
    Runner->>Runner: Build commands list
    
    alt parallel=True
        Runner->>Popen1: subprocess.Popen(cmd1, shell=True)
        Runner->>Popen2: subprocess.Popen(cmd2, shell=True)
        Runner->>PopenN: subprocess.Popen(cmdN, shell=True)
        
        Note over Runner,PopenN: All processes run concurrently
        
        Runner->>Popen1: process.wait()
        Runner->>Popen2: process.wait()
        Runner->>PopenN: process.wait()
        
        Runner->>Runner: Check return codes
    else parallel=False
        Runner->>Runner: os.system(cmd1)
        Runner->>Runner: os.system(cmd2)
        Runner->>Runner: os.system(cmdN)
    end
```

**Key implementation details**:
- Uses `subprocess.Popen` without `stdout=PIPE` to avoid buffer deadlocks
- Output goes directly to terminal
- Waits for all processes to complete before collecting results
- Logs errors for failed processes (non-zero return codes)

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L120](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L120), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L602](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L602)

---

## Results Collection and Parsing

After subprocess execution, runners search for `metrics.json` files and parse statistics.

### Metrics File Discovery

The `_find_metrics_json` method searches for results using the `run_group` path pattern.

**Search pattern** (single environment):
```
eval_runs/{task_name}/{checkpoint_name}
```

**Search pattern** (cross-product):
```
eval_runs/{task_name}/{env_name}/{checkpoint_name}
```

**Algorithm**:
1. Search all `results/metrics.json` files under `sources/new_arch/runs/`
2. Check if file path contains the search pattern
3. Fallback: search non-`results/` `metrics.json` files (legacy compatibility)

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L145](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L145), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L627](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L627)

---

### Metrics Parsing

The `_parse_metrics` method extracts statistics from the `metrics.json` file's `"average"` section.

**Metric key format**: `{metric_name}_{stat_type}`

| Suffix | Stat Type | Example |
|--------|-----------|---------|
| `_cnt` | Count | `package_angle_cnt` |
| `_avg` | Average | `package_angle_avg` |
| `_std` | Standard deviation | `package_angle_std` |
| `_var` | Variance | `package_angle_var` |
| `_sum` | Sum | `package_angle_sum` |
| `_freq_distribute` | Frequency distribution | `phase_freq_distribute` |
| `_freq_larger_than` | Frequency comparison | `delta_angle_freq_larger_than` |
| (no suffix) | Raw value | `episode_reward` |

**Special case**: Metrics containing `" > "` (e.g., `"delta_angle > 0"`) are treated as raw values.

**Output format**:
```python
{
    "metric_name": {
        "stat_type": float_value,
        ...
    },
    ...
}
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L195](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L195), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L680](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L680)

---

## Summary Generation

### CSV Summary (EvalRunner)

The `_generate_csv` method creates a comparison table for single-environment tasks.

**CSV structure**:

| Metric | Type | checkpoint1 | checkpoint2 | ... |
|--------|------|-------------|-------------|-----|
| package_angle | cnt | 100.0000 | 100.0000 | ... |
| package_angle | avg | 0.1234 | 0.2345 | ... |
| package_angle | std | 0.0567 | 0.0678 | ... |
| ... | ... | ... | ... | ... |

**Sorting**:
1. By metric name (alphabetical)
2. By stat type (using predefined order: `cnt`, `avg`, `std`, `var`, `sum`, `freq_distribute`, `freq_larger_than`, `value`)

**Filename**: `summary_{YYMMDD_HHMM}.csv` (timestamped to avoid download conflicts)

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L249](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L249)

---

### Excel Summary (CrossProductEvalRunner)

The `_generate_excel` method creates a multi-sheet workbook for cross-product tasks.

**Workbook structure**:
- One sheet per environment
- Sheet name: Environment name (truncated to 31 characters if needed)
- Same table format as CSV within each sheet

**Table structure per sheet**:

| Metric | Type | checkpoint1 | checkpoint2 | ... |
|--------|------|-------------|-------------|-----|
| package_angle | cnt | 100.0000 | 100.0000 | ... |
| package_angle | avg | 0.1234 | 0.2345 | ... |
| ... | ... | ... | ... | ... |

**Styling**:
- Bold font for header row
- Center-aligned headers
- Auto-adjusted column widths

**Filename**: `summary_{YYMMDD_HHMM}.xlsx` (timestamped)

**Dependencies**: Requires `openpyxl` package

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L731](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L731)

---

## Reproducibility Scripts

Both runners generate `reproduce.sh` scripts to enable exact replication of evaluations.

**Script content**:
```bash
#!/bin/bash
# Reproduce evaluation task: {task_name}
# CSV/Excel result: {summary_path}
#
# Execute all evaluation commands:

uv run -m {module_path} mode=EVAL checkpoint.path="{path1}" {overrides1...}

uv run -m {module_path} mode=EVAL checkpoint.path="{path2}" {overrides2...}

# ... more commands
```

**Script location**: `{output_dir}/reproduce.sh` (executable with 0755 permissions)

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L384](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L384)

---

## Interactive Checkpoint Selection

The `InteractiveSelector` provides a CLI for ad-hoc evaluation without writing task configuration files.

### Interactive Flow

```mermaid
sequenceDiagram
    participant User
    participant Selector
    participant TerminalMenu
    participant EvalRunner
    
    User->>Selector: run_interactive()
    Selector->>TerminalMenu: Show checkpoint list
    TerminalMenu->>User: Multi-select menu
    User->>TerminalMenu: Select checkpoints
    TerminalMenu->>Selector: selected_indices
    
    Selector->>User: Prompt for module_path
    User->>Selector: Input module path
    
    Selector->>User: Prompt for extra_overrides
    User->>Selector: Input overrides (optional)
    
    Selector->>Selector: Generate task_name (timestamp)
    Selector->>Selector: Create EvalTaskConfig
    
    Selector->>EvalRunner: run(task_config)
    EvalRunner->>EvalRunner: Execute evaluations
    EvalRunner->>Selector: Complete
    
    Selector->>User: Display results directory
```

**Usage**:
```python
from sources.new_arch.eval_runs.checkpoints import ALL_CHECKPOINTS, InteractiveSelector

selector = InteractiveSelector(
    all_checkpoints=ALL_CHECKPOINTS,
    logs_base_dir="sources/new_arch/eval_runs/logs",
)
selector.run_interactive()
```

**Or run directly**:
```bash
uv run -m sources.new_arch.eval_runs.checkpoints
```

**Fallback behavior**: If `simple_term_menu` is not installed, falls back to number-based selection via `input()`.

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L416](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L416), [/sources/new_arch/eval_runs/checkpoints.py#L126](/sources/new_arch/eval_runs/checkpoints.py#L126)

---

## Results Directory Structure

### Single-Environment Tasks (EvalRunner)

```
sources/new_arch/eval_runs/logs/
└── {task_name}/
    └── {YYMMDD}/
        └── {HHMM}/
            ├── summary_{YYMMDD_HHMM}.csv
            └── reproduce.sh
```

### Cross-Product Tasks (CrossProductEvalRunner)

```
sources/new_arch/eval_runs/logs/
└── {task_name}/
    └── {YYMMDD}/
        └── {HHMM}/
            ├── summary_{YYMMDD_HHMM}.xlsx
            └── reproduce.sh
```

### Individual Run Outputs

Actual evaluation results are stored in the standard run directory structure:

```
sources/new_arch/runs/
└── {organization_folder}/
    └── {mnemonic}/
        └── logs/
            └── eval_runs/
                └── {task_name}/
                    └── {checkpoint_name}/  (single-env)
                        └── eval/
                            └── results/
                                └── metrics.json
                                
                └── {task_name}/
                    └── {env_name}/  (cross-product)
                        └── {checkpoint_name}/
                            └── eval/
                                └── results/
                                    └── metrics.json
```

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L155](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L155), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L641](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L641)

---

## Registry Organization

### Checkpoint Registry

All checkpoints are defined in [/sources/new_arch/eval_runs/checkpoints.py](/sources/new_arch/eval_runs/checkpoints.py) and exported via `ALL_CHECKPOINTS` dictionary.

**Example entries**:

| Key | Checkpoint | Description |
|-----|------------|-------------|
| `"baseline_run_fast"` | `BASELINE_RUN_FAST` | Best baseline with curriculum learning, exhibits running behavior |
| `"baseline_normal"` | `BASELINE_NORMAL` | Normal forward movement baseline |
| `"transient_reward_best"` | `TRANSIENT_REWARD_BEST` | Best transient-aware checkpoint with full feature set |
| `"phase2_20m"` | `PHASE2_20M` | 20M steps Phase 2 checkpoint |
| `"mapdn_baseline_raw"` | `MAPDN_BASELINE_RAW` | MAPDN power grid baseline |

**Sources**: [/sources/new_arch/eval_runs/checkpoints.py#L15](/sources/new_arch/eval_runs/checkpoints.py#L15)

---

### Environment Registry

All environments are defined in [/sources/new_arch/eval_runs/envs.py](/sources/new_arch/eval_runs/envs.py) and exported via `ALL_ENVS` dictionary.

**Example entries**:

| Key | Environment | Description |
|-----|-------------|-------------|
| `"baseline_env"` | `BASELINE_ENV` | Basic baseline environment (gamma=0.999) |
| `"disturb_env"` | `DISTURB_ENV` | Environment with disturbances enabled |
| `"transient_continuous_env"` | `TRANSIENT_CONTINUOUS_ENV` | Transient-aware continuous environment (no curriculum) |
| `"overcooked_baseline_env"` | `OVERCOOKED_BASELINE_ENV` | Overcooked cooperative task environment |

**Sources**: [/sources/new_arch/eval_runs/envs.py#L9](/sources/new_arch/eval_runs/envs.py#L9)

---

## Usage Examples

### Example 1: Single-Environment Comparison

Evaluate multiple checkpoints in one environment configuration.

```python
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    BASELINE_NORMAL,
    TRANSIENT_REWARD_BEST,
    PHASE2_20M,
)

# Define task
task = EvalTaskConfig(
    task_name="terrain_comparison",
    module_path="sources.new_arch.runs.260107.transient_continuous_phase2.config",
    checkpoints=[BASELINE_NORMAL, TRANSIENT_REWARD_BEST, PHASE2_20M],
    extra_overrides=["eval_algo_cfg.eval.eval_episodes=100"],
    parallel=True,
)

# Run evaluation
runner = EvalRunner(logs_base_dir="sources/new_arch/eval_runs/logs")
runner.run(task)
```

**Output**:
- CSV summary at `logs/terrain_comparison/{YYMMDD}/{HHMM}/summary_{timestamp}.csv`
- Reproducibility script at `logs/terrain_comparison/{YYMMDD}/{HHMM}/reproduce.sh`

**Sources**: [/sources/new_arch/eval_runs/260108/terrain_comparison.py#L1](/sources/new_arch/eval_runs/260108/terrain_comparison.py#L1)

---

### Example 2: Cross-Product Comparison

Evaluate multiple checkpoints across multiple environments (N × M matrix).

```python
from mmarl.framework.tools.checkpoint_eval import (
    CrossProductEvalConfig,
    CrossProductEvalRunner,
)
from sources.new_arch.eval_runs.checkpoints import BASELINE_NORMAL, PHASE2_20M
from sources.new_arch.eval_runs.envs import BASELINE_ENV, TRANSIENT_CONTINUOUS_ENV

# Define task
task = CrossProductEvalConfig(
    task_name="cross_env_comparison",
    envs=[BASELINE_ENV, TRANSIENT_CONTINUOUS_ENV],
    checkpoints=[BASELINE_NORMAL, PHASE2_20M],
    extra_overrides=["eval_algo_cfg.eval.eval_episodes=100"],
    parallel=True,
)

# Run evaluation
runner = CrossProductEvalRunner(logs_base_dir="sources/new_arch/eval_runs/logs")
runner.run(task)
```

**Output**:
- Excel summary at `logs/cross_env_comparison/{YYMMDD}/{HHMM}/summary_{timestamp}.xlsx`
  - Sheet 1: `baseline_env` results
  - Sheet 2: `transient_continuous_env` results
- Reproducibility script at `logs/cross_env_comparison/{YYMMDD}/{HHMM}/reproduce.sh`

**Sources**: [/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L1](/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L1)

---

### Example 3: Interactive Selection

Use the CLI for quick ad-hoc evaluations without writing configuration files.

```bash
# Run interactive selector
uv run -m sources.new_arch.eval_runs.checkpoints
```

**Workflow**:
1. Terminal menu displays all checkpoints from `ALL_CHECKPOINTS`
2. User selects checkpoints (space to toggle, enter to confirm)
3. User enters `module_path` (e.g., `sources.new_arch.runs.260107.transient_continuous_phase2.config`)
4. User enters extra overrides (optional, space-separated)
5. System generates task with timestamp-based name (`interactive_{YYYYMMDD_HHMMSS}`)
6. Evaluations execute in parallel
7. Results saved to `logs/interactive_{timestamp}/{YYMMDD}/{HHMM}/`

**Sources**: [/sources/new_arch/eval_runs/checkpoints.py#L126](/sources/new_arch/eval_runs/checkpoints.py#L126), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L508](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L508)

---

## Integration with Experiment System

The checkpoint evaluation system integrates with the core experiment lifecycle (see [Experiment Lifecycle](#2.1)) by invoking the same configuration and execution mechanisms.

### Relationship to Evaluation Mode

```mermaid
graph TB
    subgraph "Checkpoint Eval System"
        TASK["EvalTaskConfig /<br/>CrossProductEvalConfig"]
        RUNNER["EvalRunner /<br/>CrossProductEvalRunner"]
        CMD["subprocess command:<br/>uv run -m module_path<br/>mode=EVAL"]
    end
    
    subgraph "Core MMARL Framework"
        HYDRA["Hydra Config Loading"]
        CUSTOMENV["BaseCustomizedEnv"]
        ENTRYPOINT["BaseEvalEntrypoint"]
        HARL_RUNNER["OnPolicyBaseRunner.eval()"]
        METRICS["Metrics Collection"]
        JSON["metrics.json output"]
    end
    
    TASK --> RUNNER
    RUNNER --> CMD
    CMD --> HYDRA
    HYDRA --> CUSTOMENV
    CUSTOMENV --> ENTRYPOINT
    ENTRYPOINT --> HARL_RUNNER
    HARL_RUNNER --> METRICS
    METRICS --> JSON
    JSON --> RUNNER
    RUNNER --> RUNNER
```

**Key points**:
- Checkpoint eval spawns regular evaluation runs via `mode=EVAL`
- Each subprocess follows the standard evaluation flow (see [Evaluation Experiments](#6.2))
- `run_group.manual_path` override controls where results are saved
- Runners aggregate individual `metrics.json` files into comparative summaries

**Sources**: [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L323](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L323)

---

