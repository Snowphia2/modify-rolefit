# Checkpoint Evaluation System

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面内容的上下文：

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



## 目的与范围

Checkpoint 评估系统提供批量评估基础设施，用于在不同环境与配置下系统性地比较已训练模型的 Checkpoint。它支持：

- **可复现的评估**：以代码形式存储 Checkpoint 与环境定义
- **并行执行**：并发评估多个 Checkpoint，以利用计算资源
- **灵活的对比矩阵**：在 1 个环境中测试 N 个 Checkpoint（单任务），或 N 个 Checkpoint × M 个环境（笛卡尔积）
- **自动化报告**：从单次运行中解析指标，并生成汇总 CSV/Excel 文件
- **可复现脚本**：自动生成 shell 脚本以重新运行评估

本页面记录批量评估工具（`EvalRunner`、`CrossProductEvalRunner`、`InteractiveSelector`）以及用于组织 Checkpoint 与环境的注册表系统。有关单个评估实验的信息，请参见 [Evaluation Experiments](#6.2)。关于生成底层数据的指标系统详情，请参见 [指标 System](#5.1)。

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1)

---

## 系统架构

Checkpoint 评估系统由注册表（定义）、任务配置、执行运行器以及结果处理组成。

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

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L1)

---

## 核心数据结构

### TrainedCheckpointSpec

定义一个用于评估的已训练 Checkpoint。

| 字段 | 类型 | 描述 |
|-------|------|-------------|
| `name` | `str` | 助记标识符（例如：`"baseline_run_fast"`） |
| `path` | `str` | 指向包含模型的 Checkpoint 目录的绝对路径 |
| `default_overrides` | `list[str]` | 在评估此 Checkpoint 时应用的 Hydra 参数（例如：`["eval_env_cfg.baseline_compatible_obs=True"]`） |

**示例**：
```python
BASELINE_RUN_FAST = TrainedCheckpointSpec(
    name="baseline_run_fast",
    path="/root/proj/.../models",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L25](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L25)、[/sources/new_arch/eval_runs/checkpoints.py#L20](/sources/new_arch/eval_runs/checkpoints.py#L20)

---

### EnvSpec

定义一个评估环境配置。

| 字段 | 类型 | 描述 |
|-------|------|-------------|
| `name` | `str` | 助记标识符（例如：`"baseline_env"`） |
| `module_path` | `str` | 要运行的 Python 模块路径（例如：`"sources.new_arch.runs.260102.transient_baseline.config"`） |
| `default_overrides` | `list[str]` | 此环境特有的 Hydra 参数（例如：`["eval_env_cfg.terrain_roughness=0"]`） |

**示例**：
```python
BASELINE_ENV = EnvSpec(
    name="baseline_env",
    module_path="sources.new_arch.runs.251225.baseline_gamma999.config",
    default_overrides=["eval_env_cfg.baseline_compatible_obs=True"],
)
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L36](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L36)、[/sources/new_arch/eval_runs/envs.py#L14](/sources/new_arch/eval_runs/envs.py#L14)

---

### EvalTaskConfig

定义一个单环境评估任务（在 1 个环境中测试 N 个 Checkpoint）。

| 字段 | 类型 | 描述 |
|-------|------|-------------|
| `task_name` | `str` | 任务标识符（例如：`"terrain_comparison"`） |
| `module_path` | `str` | 对所有 Checkpoint 运行的 Python 模块路径 |
| `checkpoints` | `list[TrainedCheckpointSpec]` | 要评估的 Checkpoint 列表 |
| `extra_overrides` | `list[str]` | 应用于所有评估的附加 Hydra 参数 |
| `parallel` | `bool` | 是否并行执行 Checkpoint（默认：`True`） |
| `n_threads` | `int` | 每次评估的线程数（默认：15） |

**示例**：
```python
task = EvalTaskConfig(
    task_name="terrain_comparison",
    module_path="sources.new_arch.runs.260107.transient_continuous_phase2.config",
    checkpoints=[BASELINE_NORMAL, TRANSIENT_REWARD_BEST],
    extra_overrides=["eval_env_cfg.terrain_roughness=0"],
    parallel=True,
)
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L47](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L47)、[/sources/new_arch/eval_runs/260108/terrain_comparison.py#L20](/sources/new_arch/eval_runs/260108/terrain_comparison.py#L20)

---

### CrossProductEvalConfig

定义一个笛卡尔积评估任务（N 个 Checkpoint × M 个环境）。

| 字段 | 类型 | 描述 |
|-------|------|-------------|
| `task_name` | `str` | 任务标识符（例如：`"cross_env_comparison"`） |
| `envs` | `list[EnvSpec]` | M 个环境的列表 |
| `checkpoints` | `list[TrainedCheckpointSpec]` | N 个 Checkpoint 的列表 |
| `extra_overrides` | `list[str]` | 应用于所有评估的全局参数 || `parallel` | `bool` | 是否并行执行（默认：`True`） |
| `n_threads` | `int` | 每次评估的线程数（默认：10） |

**示例**：
```python
task = CrossProductEvalConfig(
    task_name="cross_env_comparison",
    envs=[BASELINE_ENV, TRANSIENT_CONTINUOUS_ENV],
    checkpoints=[BASELINE_NORMAL, TRANSIENT_REWARD_BEST],
    extra_overrides=["eval_algo_cfg.eval.eval_episodes=100"],
    parallel=True,
)
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L61](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L61), [/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L25](/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L25)

---

## 命令构建

`EvalRunner` 和 `CrossProductEvalRunner` 都通过合并来自多个来源的覆写来构建子进程命令。

### 覆写合并顺序（EvalTaskConfig）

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

**命令模板**（单环境）：
```bash
uv run -m {module_path} \
  mode=EVAL \
  checkpoint.path="{checkpoint.path}" \
  {checkpoint.default_overrides...} \
  {task.extra_overrides...} \
  +run_group.manual_path="eval_runs/{task_name}/{checkpoint_name}"
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86)

---

### 覆写合并顺序（CrossProductEvalConfig）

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

**命令模板**（交叉乘积）：
```bash
uv run -m {env.module_path} \
  mode=EVAL \
  checkpoint.path="{checkpoint.path}" \
  {env.default_overrides...} \
  {checkpoint.default_overrides...} \
  {task.extra_overrides...} \
  +run_group.manual_path="eval_runs/{task_name}/{env_name}/{checkpoint_name}"
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L566](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L566)

---

## 并行执行

两个运行器都通过 `subprocess.Popen` 支持并行执行。

### 执行流程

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

**关键实现细节**：
- 使用 `subprocess.Popen` 且不使用 `stdout=PIPE`，以避免缓冲区死锁
- 输出直接进入终端
- 等待所有进程完成后再收集结果
- 为失败的进程（非零返回码）记录错误日志

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L120](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L120), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L602](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L602)

---

## 结果收集与解析

子进程执行后，运行器会搜索 `metrics.json` 文件并解析统计信息。

### 指标文件发现

`_find_metrics_json` 方法使用 `run_group` 路径模式搜索结果。

**搜索模式**（单环境）：
```
eval_runs/{task_name}/{checkpoint_name}
```

**搜索模式**（交叉乘积）：
```
eval_runs/{task_name}/{env_name}/{checkpoint_name}
```

**算法**：
1. 在 `sources/new_arch/runs/` 下搜索所有 `results/metrics.json` 文件
2. 检查文件路径是否包含搜索模式
3. 回退：搜索非 `results/` 的 `metrics.json` 文件（旧版兼容）

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L145](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L145), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L627](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L627)

---

### 指标解析

`_parse_metrics` 方法从 `metrics.json` 文件的 `"average"` 部分提取统计信息。

**指标键格式**：`{metric_name}_{stat_type}`

| 后缀 | 统计类型 | 示例 |
|--------|-----------|---------|
| `_cnt` | 计数 | `package_angle_cnt` |
| `_avg` | 平均值 | `package_angle_avg` |
| `_std` | 标准差 | `package_angle_std` |
| `_var` | 方差 | `package_angle_var` |
| `_sum` | 总和 | `package_angle_sum` |
| `_freq_distribute` | 频率分布 | `phase_freq_distribute` |
| `_freq_larger_than` | 频率对比 | `delta_angle_freq_larger_than` |
| （无后缀） | 原始值 | `episode_reward` |

**特殊情况**：包含 `" > "` 的指标（例如 `"delta_angle > 0"`）会被视为原始值。

**输出格式**：
```python
{
    "metric_name": {
        "stat_type": float_value,
        ...
    },
    ...
}
```

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L195](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L195), [/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L680](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L680)

---

## 汇总生成

### CSV 汇总（EvalRunner）

`_generate_csv` 方法为单环境任务创建对比表。

**CSV 结构**：

| 指标 | Type | checkpoint1 | checkpoint2 | ... |
|--------|------|-------------|-------------|-----|
| package_angle | cnt | 100.0000 | 100.0000 | ... |
| package_angle | avg | 0.1234 | 0.2345 | ... |
| package_angle | std | 0.0567 | 0.0678 | ... |
| ... | ... | ... | ... | ... |

**排序**：
1. 按指标名称（字母序）
2. 按统计类型（使用预定义顺序：`cnt`、`avg`、`std`、`var`、`sum`、`freq_distribute`、`freq_larger_than`、`value`）

**文件名**：`summary_{YYMMDD_HHMM}.csv`（带时间戳以避免下载冲突）

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L249](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L249)

---

### Excel 汇总（CrossProductEvalRunner）

`_generate_excel` 方法为交叉乘积任务创建多工作表工作簿。

**工作簿结构**：
- 每个环境一个工作表
- 工作表名称：环境名称（如有需要截断到 31 个字符）
- 每个工作表内使用与 CSV 相同的表格格式

**每个工作表的表结构**：

| 指标 | Type | checkpoint1 | checkpoint2 | ... |
|--------|------|-------------|-------------|-----|
| package_angle | cnt | 100.0000 | 100.0000 | ... |
| package_angle | avg | 0.1234 | 0.2345 | ... |
| ... | ... | ... | ... | ... |

**样式**：
- 表头行使用粗体字体
- 表头居中对齐
- 自动调整列宽

**文件名**：`summary_{YYMMDD_HHMM}.xlsx`（带时间戳）

**依赖**：需要 `openpyxl` 包

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L731](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L731)

---

## 可复现脚本

两个运行器都会生成 `reproduce.sh` 脚本，以实现对评估的精确复现。

**脚本内容**：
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

**脚本位置**：`{output_dir}/reproduce.sh`（以 0755 权限可执行）

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L384](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L384)

---

## 交互式 Checkpoint 选择

`InteractiveSelector` 提供一个 CLI，用于无需编写任务配置文件的临时评估。

### 交互流程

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

**用法**：
```python
from sources.new_arch.eval_runs.checkpoints import ALL_CHECKPOINTS, InteractiveSelector

selector = InteractiveSelector(
    all_checkpoints=ALL_CHECKPOINTS,
    logs_base_dir="sources/new_arch/eval_runs/logs",
)
selector.run_interactive()
```

**或直接运行**：
```bash
uv run -m sources.new_arch.eval_runs.checkpoints
```

**回退行为**：如果未安装 `simple_term_menu`，则通过 `input()` 回退到基于数字的选择。

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L416](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L416), [/sources/new_arch/eval_runs/checkpoints.py#L126](/sources/new_arch/eval_runs/checkpoints.py#L126)

---

## 结果目录结构### 单环境任务（EvalRunner）

```
sources/new_arch/eval_runs/logs/
└── {task_name}/
    └── {YYMMDD}/
        └── {HHMM}/
            ├── summary_{YYMMDD_HHMM}.csv
            └── reproduce.sh
```

### 笛卡尔积任务（CrossProductEvalRunner）

```
sources/new_arch/eval_runs/logs/
└── {task_name}/
    └── {YYMMDD}/
        └── {HHMM}/
            ├── summary_{YYMMDD_HHMM}.xlsx
            └── reproduce.sh
```

### 单次运行输出

实际的评估结果会存储在标准的运行目录结构中：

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

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L155](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L155)、[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L641](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L641)

---

## 注册表组织

### Checkpoint 注册表

所有 Checkpoint 都定义在 [/sources/new_arch/eval_runs/checkpoints.py](/sources/new_arch/eval_runs/checkpoints.py) 中，并通过 `ALL_CHECKPOINTS` 字典导出。

**示例条目**：

| 键 | Checkpoint | 描述 |
|-----|------------|-------------|
| `"baseline_run_fast"` | `BASELINE_RUN_FAST` | 带课程学习的最佳基线，表现出跑步行为 |
| `"baseline_normal"` | `BASELINE_NORMAL` | 正常向前移动基线 |
| `"transient_reward_best"` | `TRANSIENT_REWARD_BEST` | 带完整特性集的最佳瞬态感知 Checkpoint |
| `"phase2_20m"` | `PHASE2_20M` | 第 2 阶段 20M 步 Checkpoint |
| `"mapdn_baseline_raw"` | `MAPDN_BASELINE_RAW` | MAPDN 电力网格基线 |

**来源**：[/sources/new_arch/eval_runs/checkpoints.py#L15](/sources/new_arch/eval_runs/checkpoints.py#L15)

---

### 环境注册表

所有环境都定义在 [/sources/new_arch/eval_runs/envs.py](/sources/new_arch/eval_runs/envs.py) 中，并通过 `ALL_ENVS` 字典导出。

**示例条目**：

| 键 | 环境 | 描述 |
|-----|-------------|-------------|
| `"baseline_env"` | `BASELINE_ENV` | 基础基线环境（gamma=0.999） |
| `"disturb_env"` | `DISTURB_ENV` | 启用扰动的环境 |
| `"transient_continuous_env"` | `TRANSIENT_CONTINUOUS_ENV` | 瞬态感知连续环境（无课程） |
| `"overcooked_baseline_env"` | `OVERCOOKED_BASELINE_ENV` | Overcooked 协作任务环境 |

**来源**：[/sources/new_arch/eval_runs/envs.py#L9](/sources/new_arch/eval_runs/envs.py#L9)

---

## 使用示例

### 示例 1：单环境对比

在一个环境配置中评估多个 Checkpoint。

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

**输出**：
- CSV 汇总位于 `logs/terrain_comparison/{YYMMDD}/{HHMM}/summary_{timestamp}.csv`
- 可复现脚本位于 `logs/terrain_comparison/{YYMMDD}/{HHMM}/reproduce.sh`

**来源**：[/sources/new_arch/eval_runs/260108/terrain_comparison.py#L1](/sources/new_arch/eval_runs/260108/terrain_comparison.py#L1)

---

### 示例 2：笛卡尔积对比

跨多个环境评估多个 Checkpoint（N × M 矩阵）。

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

**输出**：
- Excel 汇总位于 `logs/cross_env_comparison/{YYMMDD}/{HHMM}/summary_{timestamp}.xlsx`
  - 表 1：`baseline_env` 结果
  - 表 2：`transient_continuous_env` 结果
- 可复现脚本位于 `logs/cross_env_comparison/{YYMMDD}/{HHMM}/reproduce.sh`

**来源**：[/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L1](/sources/new_arch/eval_runs/260108/cross_env_comparison.py#L1)

---

### 示例 3：交互式选择

使用 CLI 进行快速临时评估，无需编写配置文件。

```bash
# Run interactive selector
uv run -m sources.new_arch.eval_runs.checkpoints
```

**工作流**：
1. 终端菜单显示 `ALL_CHECKPOINTS` 中的所有 Checkpoint
2. 用户选择 Checkpoint（空格切换，回车确认）
3. 用户输入 `module_path`（例如 `sources.new_arch.runs.260107.transient_continuous_phase2.config`）
4. 用户输入额外覆写（可选，以空格分隔）
5. 系统生成基于时间戳命名的任务（`interactive_{YYYYMMDD_HHMMSS}`）
6. 评估并行执行
7. 结果保存到 `logs/interactive_{timestamp}/{YYMMDD}/{HHMM}/`

**来源**：[/sources/new_arch/eval_runs/checkpoints.py#L126](/sources/new_arch/eval_runs/checkpoints.py#L126)、[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L508](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L508)

---

## 与实验系统的集成

Checkpoint 评估系统通过调用相同的配置与执行机制，与核心实验生命周期集成（参见 [实验生命周期](#2.1)）。

### 与评估模式的关系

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

**要点**：
- Checkpoint eval 通过 `mode=EVAL` 启动常规评估运行
- 每个子进程遵循标准评估流程（参见 [评估实验](#6.2)）
- `run_group.manual_path` 覆写控制结果保存位置
- 运行器将单个 `metrics.json` 文件聚合为对比汇总

**来源**：[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L86)、[/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L323](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py#L323)