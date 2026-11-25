# 概述

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面时的上下文：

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



MMARL 是一个多智能体强化学习研究平台，位于 [https://github.com/iTechs-MARL/2512-mmarl](https://github.com/iTechs-MARL/2512-mmarl)。该框架在 HARL（Heterogeneous-Agent Reinforcement Learning）基础上扩展了三项专用能力：

1. **基于 Hook 的环境扩展** - `EnhancedMMARLEnv` [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31) 将可组合的 hooks（`BaseEvent`、`BasePlaybook`、`BaseMetric`）注入到环境生命周期中，而无需修改基础环境代码

2. **阶段自适应训练** - `TransientDetector` 使用高阶导数识别系统阶段（Steady/瞬态/Collapse），使 `PhaseAdaptiveRewardShaper` 能根据检测到的阶段调整奖励权重

3. **批量评估基础设施** - `CheckpointEvalRunner` 和 `CrossProductEvalRunner` [/packages/MMARL/mmarl/framework/core/eval_runner.py](/packages/MMARL/mmarl/framework/core/eval_runner.py) 通过并行子进程执行与结构化输出，运行 N×M 的 Checkpoint-环境矩阵

该框架实现了四层架构：
- **第 1 层：实验编排** - `BaseCustomizedEnv` [/packages/MMARL/mmarl/framework/core/customized_env.py#L50](/packages/MMARL/mmarl/framework/core/customized_env.py#L50)、`BaseEntrypoint` [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29)
- **第 2 层：环境抽象** - `EnhancedMMARLEnv`、`BaseInterfaceFactory` [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)
- **第 3 层：算法执行** - `OnPolicyBaseRunner`、`OffPolicyBaseRunner` [/packages/HARL/harl/runners/](/packages/HARL/harl/runners/)
- **第 4 层：环境实现** - `MultiWalkerEnvInterface`、`MapdnEnvInterface`、`SumoEnvInterface`、`OvercookedEnvInterface`

**Wiki 导航：**
- **架构概述**（第 1.1 节）- 系统架构与各层职责
- **包结构**（第 1.2 节）- 单体仓库组织与工作区依赖
- **实验生命周期**（第 2.1 节）- 从配置到结果的完整执行流程
- **配置系统**（第 2.3 节）- Hydra 集成与配置转换
- **环境接口**（第 2.5 节）- 环境创建与注册
- **扩展机制**（第 5 节）- hooks、剧本、事件与指标
- **Checkpoint 评估**（第 7 节）- 批量评估基础设施
- **瞬态检测**（第 8 节）- 阶段自适应奖励塑形

来源：[/packages/MMARL/mmarl/framework/core/customized_env.py#L1](/packages/MMARL/mmarl/framework/core/customized_env.py#L1)、[/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1)、[/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L1](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L1)

---

## 框架能力

### 可脚本化场景能力

该框架使用基于 hook 的扩展系统，使得可以通过配置而非修改代码来定义复杂场景：

- **事件** - 在特定步触发的动态环境变化（例如，负载波动、组件故障）
- **剧本** - 表示完整场景的协同事件序列（例如，课程训练阶段）
- **指标** - 可插拔的数据采集器，在 episode 期间提取领域特定统计信息

这三类扩展均通过 `@registry.register()` 装饰器注册，通过 dataclasses（`EventSpec`、`PlaybookSpec`、`MetricSpec`）进行配置，并由 `EnhancedMMARLEnv` 管理，而无需修改基础环境代码。

来源：[/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31)、[/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1)、[/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1)、[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1)

#### 阶段自适应训练

瞬态框架使用高阶导数扩展 MDP 观测，以支持阶段感知训练：

**阶段检测（`TransientDetector`）：**
- 维护状态历史 `x[t-W:t]` 的滑动窗口，并带有可配置的 `window_size`
- 通过有限差分计算速度 $\bar{x}'$ 和加速度 $\bar{x}''$
- 使用收敛方向约束 $\overline{x' \cdot x''}_W \leq 0$ 对阶段进行分类：
  - **STEADY**：$|\bar{x}'| \leq \delta_{steady}$ 且 速度-加速度对齐指示正在收敛
  - **TRANSIENT**：系统正在恢复但尚未稳定
  - **COLLAPSE**：$x$ 超出边界 或 $|\bar{x}'| > \delta_{collapse}$

**自适应奖励（`PhaseAdaptiveRewardShaper`）：**
- 将奖励分解为 $R = w_1 R_{target} + w_2 R_{constraint} + w_3 R_{stage}$
- 按阶段调整权重：Steady 强调 $R_{target}$ 精度，瞬态 提高 $R_{stage}$ 权重，以容忍恢复期间的临时偏差
- $R_{stage}$ 在 TRANSIENT 中惩罚加速度方差（鼓励平滑收敛），在 STEADY 中惩罚状态方差（维持稳定性）在 MultiWalker（打包角度 $\theta$）和 MAPDN（母线电压 $V$）上完成验证。迁移框架定义于 [/sources/new_arch/docs/transient_migration_plan.md](/sources/new_arch/docs/transient_migration_plan.md)。

来源：[/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/transient_detector.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/transient_detector.py#L1)、[/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/phase_adaptive_reward.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/phase_adaptive_reward.py#L1)、[/sources/new_arch/docs/transient_migration_plan.md#L1](/sources/new_arch/docs/transient_migration_plan.md#L1)

#### 批量评估基础设施

Checkpoint 评估系统提供系统化的模型对比：

**Checkpoint 解析（`CheckpointConfig.resolve_path()`）：**
- `path`：模型目录的绝对路径
- `run`：WandB run 名称格式（`MMDD-HHmm-ss-mmm-env[-mnemonic]`），在本地解析或从云端下载
- `from_experiment`：在实验目录中搜索 `results/` 以获取最新的 checkpoint
- `relative_path`：相对于实验的 `results/` 目录的路径

**并行评估：**
- `CheckpointEvalRunner`：通过子进程执行进行顺序 checkpoint 测试
- `CrossProductEvalRunner`：N 个 checkpoints × M 个环境，带参数网格扩展
- 每次评估都会生成 `uv run -m config mode=eval checkpoint.run=...` 子进程
- 从分布式结果目录收集 `metrics.json`

**输出：**
- `InteractiveSelector`：带方向键导航的终端 UI，用于临时测试
- Excel 报告：按环境分 sheet、按线程分行，并生成复现命令

来源：[/packages/MMARL/mmarl/framework/core/configs.py#L68](/packages/MMARL/mmarl/framework/core/configs.py#L68)、[/packages/MMARL/mmarl/framework/core/eval_runner.py#L1](/packages/MMARL/mmarl/framework/core/eval_runner.py#L1)、[/packages/MMARL/mmarl/framework/core/interactive_selector.py#L1](/packages/MMARL/mmarl/framework/core/interactive_selector.py#L1)

---

## 分层架构

该仓库遵循四层设计，将实验编排（第 1 层）、环境抽象（第 2 层）、算法执行（第 3 层）与环境实现（第 4 层）分离。

### 架构层与信息流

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

**各层职责：**

| 层 | 关键类 | 文件位置 | 主要职责 |
|-------|-------------|----------------|------------------------|
| **编排** | `BaseCustomizedEnv`、`BaseEntrypoint`、`HydraRunConfig` | [/mmarl/framework/core/](/mmarl/framework/core/) | 加载 Hydra 配置，创建快照目录，分发到运行器，收集指标 |
| **抽象** | `EnhancedMMARLEnv`、`BaseInterfaceFactory` | [/mmarl/framework/core/env/](/mmarl/framework/core/env/) | 在生命周期点注入 hooks，用 VecEnv 包装环境，提供统一的 MMARLEnv 接口 |
| **执行** | `OnPolicyBaseRunner`、`OffPolicyBaseRunner` | [/harl/runners/](/harl/runners/) | 通过 `run()`/`eval()` 执行训练/评估循环，管理回放缓冲区，调用 `compute()`/`train()` |
| **实现** | `*EnvInterface` 类 | [/mmarl/framework/envs/](/mmarl/framework/envs/) | 封装第三方库（PettingZoo、MAPDN、SUMO），实现 `step()`/`reset()`/`render()` |

来源：[/packages/MMARL/mmarl/framework/core/customized_env.py#L50](/packages/MMARL/mmarl/framework/core/customized_env.py#L50)、[/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29)、[/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L31)、[/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

---

## 核心组件

### 组件交互图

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

**跨层数据流：**

1. `HydraRunConfig.to_experiment()` 使用 `env_cfg` 和 `algo_cfg` 创建 `ExperimentConfig`
2. `BaseEntrypoint._to_harl_config()` 将其转换为 HARL dict 格式，并将 `_mmarl_*` 键注入到 `env_args` 中
3. `BaseInterfaceFactory.make_train_env()` 提取 `_mmarl_env_cfg` 并创建 `EnhancedMMARLEnv` 实例
4. `ShareSubprocVecEnv` 包装 N 个环境实例以进行并行执行
5. `EnhancedMMARLEnv` 在生命周期点编排 hooks（`on_reset`、`before_step`、`after_step`）

来源：[/packages/MMARL/mmarl/framework/core/configs.py#L372](/packages/MMARL/mmarl/framework/core/configs.py#L372)、[/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101)、[/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L284](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L284)、[/packages/HARL/harl/envs/env_wrappers.py#L238](/packages/HARL/harl/envs/env_wrappers.py#L238)

### 关键类职责

| 类 | 文件位置 | 关键方法 | 主要职责 |
|-------|---------------|-------------|------------------------|
| `BaseCustomizedEnv` | [/customized_env.py#L50](/customized_env.py#L50) | `run()`、`_infer_directories()`、`generate_run_group()` | 编排实验生命周期：加载 Hydra 配置、创建快照目录、分发到入口点 |
| `HydraRunConfig` | [/hydra_config.py#L72](/hydra_config.py#L72) | `to_experiment()` | 声明式配置容器，具备按模式转换为 `ExperimentConfig` 的能力 |
| `BaseEntrypoint` | [/entrypoint_base.py#L29](/entrypoint_base.py#L29) | `_to_harl_config()`、`_build_runner()`、`_init_wandb()` | 将结构化配置转换为 HARL dict 格式，通过 `algo_id.runner_cls` 构建运行器，并管理 Wandb 集成 |
| `ExperimentConfig` | [/configs.py#L447](/configs.py#L447) | `to_harl_env_args()`、`to_harl_algo_args()` | 结合 `env_id`、`env_cfg`、`algo_id`、`algo_cfg` 的类型安全实验规格 |
| `EnvId` | [/env_id.py#L369](/env_id.py#L369) | `interface_factory` property | 将环境标识符映射到 `BaseInterfaceFactory` 实例的 Enum 注册表 |
| `BaseInterfaceFactory` | [/interface_factory.py#L25](/interface_factory.py#L25) | `make_train_env()`、`make_eval_env()`、`_create_env_instance()` | 创建带 VecEnv 包装（ShareSubprocVecEnv 或 ShareDummyVecEnv）的环境实例 |
| `EnhancedMMARLEnv` | [/enhanced_env.py#L31](/enhanced_env.py#L31) | `step()`、`reset()`、`get_metrics_results()` | 在不修改基类的情况下，将 hooks（`_events`、`_playbooks`、`_metrics`）注入到环境生命周期中 || `OnPolicyBaseRunner` | [/on_policy_base_runner.py#L27](/on_policy_base_runner.py#L27) | `run()`, `collect()`, `compute()`, `train()` | HARL 基于 on-policy 的 PPO 系列算法训练/评估循环执行器 |
| `OffPolicyBaseRunner` | [/off_policy_base_runner.py#L27](/off_policy_base_runner.py#L27) | `run()`, `insert()`, `train()` | HARL 基于 off-policy 的 SAC/DDPG 系列算法训练/评估循环执行器 |

来源：[/packages/MMARL/mmarl/framework/core/__init__.py#L1](/packages/MMARL/mmarl/framework/core/__init__.py#L1), [/packages/MMARL/mmarl/framework/core/env/__init__.py#L1](/packages/MMARL/mmarl/framework/core/env/__init__.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L29)

---

## 实验执行流程

该框架遵循流水线模式，其中每个阶段对数据进行变换并将其传递到下一阶段。

### 执行流水线图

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

来源：[/packages/MMARL/mmarl/framework/core/customized_env.py#L122](/packages/MMARL/mmarl/framework/core/customized_env.py#L122), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L366](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L366), [/packages/HARL/harl/runners/on_policy_base_runner.py#L235](/packages/HARL/harl/runners/on_policy_base_runner.py#L235)

### 执行阶段

1. **配置加载**（[/customized_env.py#L122](/customized_env.py#L122)）
   - Hydra 将 YAML 配置加载到 `HydraRunConfig` 数据类中
   - `to_experiment()` 转换为强类型的 `ExperimentConfig`
   - `SnapshotManager` 创建带时间戳路径的结果目录

2. **入口点初始化**（[/entrypoint_base.py#L42](/entrypoint_base.py#L42)）
   - 从 `overrides/` 目录加载覆写配置
   - 通过 `_to_harl_config()` 将 `ExperimentConfig` 转换为 HARL 兼容格式
   - 将 MMARL 特定参数注入到 `env_args` 中

3. **运行器构建**（[/entrypoint_base.py#L366](/entrypoint_base.py#L366)）
   - 从 `algo_id.runner_cls` 获取运行器类
   - 运行器通过工厂模式创建训练/评估环境
   - 初始化 actor/critic 网络与回放缓冲区

4. **训练循环**（[/on_policy_base_runner.py#L235](/on_policy_base_runner.py#L235)）
   - 从向量化环境中收集 rollouts
   - 计算优势并通过 PPO/HAPPO 更新策略
   - 定期评估并记录指标

5. **结果收集**（[/entrypoint_base.py#L601](/entrypoint_base.py#L601)）
   - 从 `EnhancedMMARLEnv` 实例收集指标
   - 记录到 Wandb 并保存到 JSON 文件
   - 将模型 Checkpoint 保存到带时间戳的目录中

来源：[/packages/MMARL/mmarl/framework/core/customized_env.py#L1](/packages/MMARL/mmarl/framework/core/customized_env.py#L1), [/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L1), [/packages/HARL/harl/runners/on_policy_base_runner.py#L1](/packages/HARL/harl/runners/on_policy_base_runner.py#L1)

---

## 环境注册表与工厂模式

该框架使用注册表-工厂模式来支持多个环境，而无需硬编码。

### 环境工厂系统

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

来源：[/packages/MMARL/mmarl/framework/core/env/env_id.py#L1](/packages/MMARL/mmarl/framework/core/env/env_id.py#L1), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

### 添加新环境

要集成一个新环境（例如 `MyEnv`），请实现以下组件：

1. **环境接口**（[/base_mmarl_env_interface.py#L52](/base_mmarl_env_interface.py#L52)）
   - 用 `step()`、`reset()`、`render()` 实现 `MMARLEnv` 协议
   - 通过 `get_*_space()` 方法定义观测/动作空间

2. **接口工厂**（[/interface_factory.py#L25](/interface_factory.py#L25)）
   - 扩展 `BaseInterfaceFactory`
   - 实现 `_get_base_interface_cls()`、`_get_mmarl_env_cls()`、`_get_env_config_cls()`

3. **增强环境**（[/enhanced_env.py#L31](/enhanced_env.py#L31)）
   - 多重继承：`class MMARLMyEnv(MyEnvInterface, EnhancedMMARLEnv)`
   - 自动获得对指标、事件、剧本的 hook 支持

4. **环境配置**（[/configs.py#L372](/configs.py#L372)）
   - 使用环境特定参数扩展 `BaseEnvConfig`
   - 定义 `metric_cfgs`、`playbook_specs` 字段

5. **注册表条目**（[/env_id.py#L369](/env_id.py#L369)）
   - 向 `EnvId` 添加枚举成员，并带有 `interface_factory` 字段

来源：[/packages/MMARL/mmarl/framework/core/env/env_id.py#L20](/packages/MMARL/mmarl/framework/core/env/env_id.py#L20), [/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

---

## 扩展机制

该框架提供三个可组合的扩展点，用于在不修改核心代码的情况下自定义环境行为。

### 扩展架构

| 扩展类型 | 注册 | 生命周期 Hooks | 配置 |
|----------------|-------------|-----------------|---------------|
| **指标** | `METRIC_REGISTRY` dict | `reset()`、`step()`、`on_episode_end()`、`result()` | `MetricSpec(impl_id, params)` |
| **事件** | `EVENT_REGISTRY` dict | `on_reset()`、`before_step()`、`after_step()` | `EventSpec(impl_id, params)` |
| **剧本** | `PLAYBOOK_REGISTRY` dict | `get_events()`、`apply_config_override()`、`on_reset()` | `PlaybookSpec(impl_id, params)` |

来源：[/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1](/packages/MMARL/mmarl/framework/core/env/metrics/base_metric.py#L1), [/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1](/packages/MMARL/mmarl/framework/core/env/events/base_event.py#L1), [/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py#L1)

### EnhancedMMARLEnv 中的 Hook 执行顺序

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

**Hook 执行保证：**

1. 在 `on_reset()` 与生命周期 hooks 中，**事件在剧本之前执行**
2. **剧本通过 `get_events()` 方法协调多个事件**
3. **指标只观察但从不修改**环境状态
4. **所有 hooks 都在核心逻辑之前/之后执行**——绝不会在 `super().step()` 期间执行

来源：[/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L107](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L107), [/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L218](/packages/MMARL/mmarl/framework/core/env/enhanced_env.py#L218)

---

## 配置系统该框架使用 Hydra 进行声明式配置，并采用两阶段转换管线：(1) 用户友好的 `HydraRunConfig` → 结构化 `ExperimentConfig`，(2) 结构化配置 → HARL 的遗留字典格式。

### 配置转换管线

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

**关键转换方法：**

| 方法 | 位置 | 输入 | 输出 | 目的 |
|--------|----------|-------|--------|---------|
| `to_experiment()` | [/hydra_config.py#L116](/hydra_config.py#L116) | `HydraRunConfig` | `ExperimentConfig` | 按 `RunMode` 选择 env/algo 配置，验证类型 |
| `_to_harl_config()` | [/entrypoint_base.py#L101](/entrypoint_base.py#L101) | `ExperimentConfig` | `{args, algo_args, env_args}` | 展平为 HARL 格式，注入 `_mmarl_*` 键 |
| `apply_config_override()` | [/base_playbook.py#L120](/base_playbook.py#L120) | `BaseEnvConfig` | `BaseEnvConfig` | 剧本在转换前修改配置 |

**MMARL 特定注入：**

该转换通过 `env_args` 中的特殊 `_mmarl_*` 键注入框架参数：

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

此设计允许 MMARL 在不修改 HARL 内部实现的情况下，通过 HARL 传递自定义配置。

来源：[/packages/MMARL/mmarl/framework/core/hydra_config.py#L72](/packages/MMARL/mmarl/framework/core/hydra_config.py#L72)、[/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L101)、[/packages/MMARL/mmarl/framework/core/configs.py#L372](/packages/MMARL/mmarl/framework/core/configs.py#L372)

---

## Checkpoint 与评估系统

该框架提供批量评估工具，用于跨环境进行系统化模型对比。

### Checkpoint 解析方法

| 方法 | 配置字段 | 示例 | 使用场景 |
|--------|-------------|---------|----------|
| 显式路径 | `checkpoint.path` | `/path/to/models` | 手动指定 |
| Wandb Run | `checkpoint.run` | `1217-1530-42-158-pettingzoo_mw` | 从云端下载 |
| 实验名称 | `checkpoint.from_experiment` | `251216_baseline99` | 自动查找最新 |
| 相对路径 | `checkpoint.relative_path` | `251216/train/models` | 相对 results |

来源：[/packages/MMARL/mmarl/framework/core/configs.py#L68](/packages/MMARL/mmarl/framework/core/configs.py#L68)

### 评估模式

该框架支持三种评估模式：

1. **单次评估**（[/eval_entrypoint.py#L190](/eval_entrypoint.py#L190)）
   - 加载一个 Checkpoint，在一个环境中评估
   - 跨多个 rollout 线程收集指标
   - 输出 `metrics.json` 和丰富的表格摘要

2. **笛卡尔积评估**（参见 [Checkpoint 评估系统](#7)）
   - 并行评估 N 个 Checkpoint × M 个环境
   - 生成 Excel 文件，每个环境一个 sheet
   - 用于系统化模型对比

3. **Eval-Once 模式**（[/eval_entrypoint.py#L54](/eval_entrypoint.py#L54)）
   - 仅收集每个线程的首个 episode
   - 减少评估时间以便快速检查
   - 通过 `is_eval_once=True` 参数激活

来源：[/packages/MMARL/mmarl/framework/core/eval_entrypoint.py#L1](/packages/MMARL/mmarl/framework/core/eval_entrypoint.py#L1)、[/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L705](/packages/MMARL/mmarl/framework/core/entrypoint_base.py#L705)

---

## 包组织结构

该仓库采用 monorepo 结构，并在逻辑上分离关注点。

### 目录结构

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

来源：[/packages/MMARL/mmarl/framework/core/__init__.py#L1](/packages/MMARL/mmarl/framework/core/__init__.py#L1)、[/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/entrypoint.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/entrypoint.py#L1)

---

## 设计原则

该代码库遵循多种架构模式，以实现可扩展性与可维护性：

1. **关注点分离**：MMARL（实验管理）位于 HARL（RL 算法）之上且不对其进行修改
2. **基于协议的接口**：`MMARLEnv` 协议支持鸭子类型的环境集成
3. **注册表模式**：枚举（`EnvId`、`AlgoId`）将标识符映射到工厂实例
4. **工厂模式**：`BaseInterfaceFactory` 封装环境实例化逻辑
5. **组合优于继承**：`EnhancedMMARLEnv` 使用多重继承来组合接口与 hooks
6. **声明式配置**：Hydra dataclass 与 `to_experiment()` 转换管线
7. **零侵入扩展**：在不修改基类的情况下添加指标、事件和剧本

来源：[/packages/MMARL/mmarl/framework/core/customized_env.py#L1](/packages/MMARL/mmarl/framework/core/customized_env.py#L1)、[/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L52](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py#L52)、[/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25](/packages/MMARL/mmarl/framework/core/env/interface_factory.py#L25)

---