# 运行实验

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面的上下文：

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



本页提供在 MMARL 框架中启动与管理实验的实用指南。内容涵盖命令行调用、配置结构、执行模式以及批处理模式。 

关于特定实验类型的细节，参见：
- 训练配置与监控：[训练实验](#6.1)
- 评估任务设置与 Checkpoint 测试：[评估实验](#6.2)
- 可视化与渲染选项：[渲染与可视化](#6.3)
- 实验跟踪与指标：[Wandb 集成](#6.4)
- 交互式调试工具：[调试系统](#6.5)

关于 Checkpoint 评估基础设施的信息，参见 [Checkpoint Evaluation System](#7)。

---

## 命令行接口

所有实验都通过 Python 配置文件并使用 `uv` 包管理器执行：

```bash
uv run python sources/new_arch/runs/YYMMDD/experiment_name/config.py
```

该框架使用 **Hydra** 进行配置管理，允许命令行覆写：

```bash
# Override training parameters
uv run python config.py mode=TRAIN algo_cfg.train.n_rollout_threads=16

# Override environment parameters  
uv run python config.py env_cfg.n_walkers=5 eval_env_cfg.n_walkers=5

# Change execution mode
uv run python config.py mode=EVAL checkpoint.path=/path/to/model.pt
```

**来源：** [/packages/MMARL/mmarl/framework/core/customized_env.py#L131](/packages/MMARL/mmarl/framework/core/customized_env.py#L131)

---

## 执行流程

下图展示了命令行调用如何通过框架各层处理：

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

**来源：** [/packages/MMARL/mmarl/framework/core/customized_env.py#L131](/packages/MMARL/mmarl/framework/core/customized_env.py#L131)

---

## 执行模式

该框架支持七种执行模式，通过配置中的 `mode` 参数指定：

| 模式 | 目的 | 必需参数 | 典型用例 |
|------|---------|---------------------|------------------|
| `TRAIN` | 从零开始训练智能体或继续训练 | `env_cfg`、`algo_cfg` | 带周期性评估的主要训练循环 |
| `EVAL` | 评估已训练的 Checkpoint | `checkpoint`、`eval_env_cfg`、`eval_algo_cfg` | 全面的 Checkpoint 测试 |
| `RENDER` | 可视化智能体行为 | `checkpoint`、`render_cfg` | 生成视频或交互式可视化 |
| `EVAL_ONCE` | 单次评估运行 | `checkpoint`、`eval_env_cfg` | 快速 Checkpoint 验证 |
| `EVAL_EVERY` | 线程同步评估 | `checkpoint`、`eval_env_cfg` | 基于网格的系统化测试 |
| `DEBUG` | 交互式调试 | `checkpoint`、`debug_handler` | 使用 TensorBoard 的逐步调试 |
| `DEBUG_SESSION` | 脚本化调试 | `checkpoint`、`debug_session` | 自动化诊断例程 |
| `SWEEP` | 超参数搜索 | `sweep`、`config_file_path` | 多运行参数优化 |

**模式选择逻辑：**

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

**来源：** [/packages/MMARL/mmarl/framework/core/customized_env.py#L161](/packages/MMARL/mmarl/framework/core/customized_env.py#L161)、[/packages/MMARL/mmarl/framework/core/customized_env.py#L212](/packages/MMARL/mmarl/framework/core/customized_env.py#L212)

---

## 配置文件结构

每个实验都由一个遵循以下标准结构的 `config.py` 文件定义：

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

**关键组件：**

1. **RunConfig dataclass**：继承自环境特定的基础配置，定义实验参数
2. **ConfigStore 注册**：启用 Hydra 的结构化配置系统
3. **@hydra.main 装饰器**：激活 Hydra 的配置管理与命令行覆写解析
4. **CustomizedEnv.run()**：统一的入口点，用于编排整个执行流水线

**来源：** [/sources/new_arch/runs/260116/variable_n_curriculum/config_n2_baseline.py#L1](/sources/new_arch/runs/260116/variable_n_curriculum/config_n2_baseline.py#L1)

---

## 路径管理与可复现性

该框架为实验产物维护一致的目录结构：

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

**路径推断逻辑：**

| 路径类型 | 推断方法 | 示例 |
|-----------|------------------|---------|
| `results_dir` | 从 config.py 向上遍历到 `new_arch/`，追加 `results/` | `sources/new_arch/results/` |
| `logs_dir` | config.py 的父目录 + `logs/` | `sources/new_arch/runs/260116/exp_name/logs/` |
| `run_group` | `PathManager.generate_run_group(env_name)` 或手动覆写 | `260116_1430_MultiWalker` |
| `mnemonic` | 从路径中提取：`runs/YYMMDD/{mnemonic}/config.py` | `multiwalker_curriculum` |

**快照创建：**

在执行开始之前，`SnapshotManager` 会捕获：
1. **代码快照**：位于 `results/{run_group}/snapshot/` 的完整源码树
2. **配置快照**：位于 `logs/{run_group}/config_snapshot.yaml` 的已解析 YAML 配置这确保即使代码不断演进，实验也能被复现。

**来源：** [/packages/MMARL/mmarl/framework/core/customized_env.py#L414](/packages/MMARL/mmarl/framework/core/customized_env.py#L414), [/packages/MMARL/mmarl/framework/core/customized_env.py#L175](/packages/MMARL/mmarl/framework/core/customized_env.py#L175)

---

## 命令行覆写模式

Hydra 允许在不编辑配置文件的情况下灵活修改参数：

### 训练覆写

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

### 环境覆写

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

### 模式与 Checkpoint 覆写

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

**来源：** [/packages/MMARL/mmarl/framework/core/customized_env.py#L144](/packages/MMARL/mmarl/framework/core/customized_env.py#L144), [/sources/new_arch/eval_runs/260113/sumo_baseline/eval.py#L52](/sources/new_arch/eval_runs/260113/sumo_baseline/eval.py#L52)

---

## 使用 Tmux 进行批量执行

为并行运行多个实验，该框架提供了 shell 脚本编排模式：

**Tmux 执行模式：**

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

**Tmux 脚本结构：**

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

**常用命令：**

| 命令 | 用途 |
|---------|---------|
| `./run.sh start` | 在独立的 tmux 会话中启动所有实验 |
| `./run.sh status` | 显示正在运行的实验 |
| `./run.sh stop` | 终止所有实验 |
| `tmux ls` | 列出所有 tmux 会话 |
| `tmux attach -t session_name` | 附加到正在运行的会话 |
| `tail -f logs/exp_name.log` | 监控实验输出 |

**Tmux 会话管理：**

- **分离（Detach）**：`Ctrl+B, D` - 让会话在后台继续运行
- **终止（Kill）**：在会话内输入 `Ctrl+C` - 停止实验
- **重新附加（Reattach）**：`tmux attach -t session_name` - 返回到已分离的会话

**来源：** [/sources/new_arch/runs/260118/run.sh#L1](/sources/new_arch/runs/260118/run.sh#L1), [/sources/new_arch/runs/260116/variable_n_curriculum/run_baseline.sh#L1](/sources/new_arch/runs/260116/variable_n_curriculum/run_baseline.sh#L1)

---

## CustomizedEnv 与 入口点解析

`BaseCustomizedEnv` 类作为中央编排器，将各个模式映射到合适的入口点：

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

**入口点选择规则：**

1. **eval_once 模式**：如果可用则使用 `eval_once` 入口点，否则使用 `eval` 并带上 `is_eval_once=True`
2. **eval_every 模式**：如果可用则使用 `eval_every` 入口点，否则使用 `eval` 并带上 `is_eval_every=True`
3. **debug 模式**：需要 `debug` 入口点与 `debug_handler` 参数
4. **debug_session 模式**：需要 `debug_session` 入口点与 `debug_session` 配置
5. **sweep 模式**：如果可用则使用 `sweep` 入口点，否则使用 `BaseSweepEntrypoint`
6. **train/eval/render**：使用 bundle 中对应的入口点

**入口点实例化模式：**

| 模式 | 构造函数签名 |
|------|----------------------|
| `train` | `TrainEntrypoint(experiment: ExperimentConfig, checkpoint?: CheckpointConfig)` |
| `eval` | `EvalEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig)` |
| `render` | `RenderEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig)` |
| `debug` | `DebugEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig, handler: BaseDebugHandler)` |
| `debug_session` | `DebugSessionEntrypoint(experiment: ExperimentConfig, checkpoint: CheckpointConfig, debug_session_cfg: DebugSessionConfig)` |

**来源：** [/packages/MMARL/mmarl/framework/core/customized_env.py#L59](/packages/MMARL/mmarl/framework/core/customized_env.py#L59), [/packages/MMARL/mmarl/framework/core/customized_env.py#L222](/packages/MMARL/mmarl/framework/core/customized_env.py#L222), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/__init__.py#L25](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/__init__.py#L25), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26)

---

## 覆写系统与环境定制

覆写系统允许定制环境注入专用实现，而无需修改核心框架代码：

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

**覆写时机要求：**

覆写**必须**在入口点构造函数中、调用 `super().__init__()` 之前完成配置：

```python
class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig | None = None):
        # Configure overrides BEFORE super().__init__()
        override_cfg = SlopeTerrainOverrideConfig()
        override_cfg.configure()
        
        # Now initialize base class (which will use registered overrides)
        super().__init__(experiment, checkpoint)
```

这确保当基础入口点创建环境时，定制实现已经在相应的注册表中完成注册。

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/entrypoint.py#L26)

---

## 总结

MMARL 实验执行系统提供：

1. **统一命令接口**：所有实验使用 `uv run python config.py` 并通过 Hydra 覆写
2. **模式灵活性**：七种执行模式（train、eval、render、eval_once、eval_every、debug、debug_session、sweep）通过单一入口点处理
3. **路径一致性**：自动路径推断确保可复现的实验组织方式
4. **快照管理**：代码与配置快照支持精确复现
5. **批量编排**：Tmux 脚本支持并行执行实验并进行监控
6. **覆写系统**：通过注册表注入实现特定环境的定制

下一节将详细说明具体实验类型及其配置。

---