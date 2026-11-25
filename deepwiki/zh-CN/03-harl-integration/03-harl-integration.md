# HARL 集成

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面时的上下文：

- [packages/HARL/harl/common/base_logger.py](/packages/HARL/harl/common/base_logger.py)
- [packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py](/packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py)
- [packages/HARL/harl/envs/pettingzoo_mw_llm/pettingzoo_mw_llm_logger.py](/packages/HARL/harl/envs/pettingzoo_mw_llm/pettingzoo_mw_llm_logger.py)
- [packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py](/packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py)
- [packages/HARL/harl/runners/off_policy_base_runner.py](/packages/HARL/harl/runners/off_policy_base_runner.py)
- [packages/HARL/harl/runners/on_policy_base_runner.py](/packages/HARL/harl/runners/on_policy_base_runner.py)

</details>



HARL（Heterogeneous-Agent Reinforcement Learning）是底层 RL 库，提供算法实现、训练循环和环境管理。MMARL 作为编排层，提供实验管理、配置处理和可扩展性特性。本页记录了 MMARL 与 HARL 之间的集成点。

关于 MMARL 框架编排，参见第 2.1 页。关于环境抽象，参见第 2.5 页。关于运行器实现细节，参见第 3.1 页。关于算法选择，参见第 3.2 页。关于日志实现，参见第 3.3 页。

## 集成架构

MMARL 与 HARL 的集成遵循一种“干净交接”模式：MMARL 负责配置管理与实验设置，然后将算法执行委托给 HARL 的运行器系统。

```mermaid
graph TB
    subgraph "MMARL Layer"
        ENTRYPOINT["BaseEntrypoint<br/>(Train/Eval/Render)"]
        EXPCONFIG["ExperimentConfig"]
        CUSTOMENV["BaseCustomizedEnv"]
    end
    
    subgraph "Configuration Conversion"
        TO_HARL["_to_harl_config()"]
        ARGS["args: dict"]
        ALGO_ARGS["algo_args: dict"]
        ENV_ARGS["env_args: dict"]
    end
    
    subgraph "HARL Layer"
        RUNNER["OnPolicyBaseRunner /<br/>OffPolicyBaseRunner"]
        ENVTOOLS["Environment Tools<br/>make_train_env()<br/>make_eval_env()"]
        VECENV["VecEnv<br/>ShareSubprocVecEnv /<br/>ShareDummyVecEnv"]
        LOGGER["BaseLogger<br/>Environment-specific"]
    end
    
    subgraph "Execution"
        TRAIN["run() training loop"]
        EVAL["eval() evaluation"]
        RENDER["render()"]
    end
    
    CUSTOMENV -->|"run()"| ENTRYPOINT
    ENTRYPOINT -->|"to_experiment()"| EXPCONFIG
    ENTRYPOINT -->|"converts"| TO_HARL
    TO_HARL --> ARGS
    TO_HARL --> ALGO_ARGS
    TO_HARL --> ENV_ARGS
    
    ENTRYPOINT -->|"_build_runner()"| RUNNER
    ARGS --> RUNNER
    ALGO_ARGS --> RUNNER
    ENV_ARGS --> RUNNER
    
    RUNNER -->|"calls"| ENVTOOLS
    ENVTOOLS -->|"creates"| VECENV
    RUNNER -->|"initializes"| LOGGER
    
    RUNNER --> TRAIN
    RUNNER --> EVAL
    RUNNER --> RENDER
    
    style ENTRYPOINT fill:#e1f5ff
    style TO_HARL fill:#ffe1e1
    style RUNNER fill:#e1ffe1
    style VECENV fill:#fff5e1
```

**集成流程概览**

来源：[/packages/MMARL/mmarl/framework/core/customized_env.py](/packages/MMARL/mmarl/framework/core/customized_env.py), [/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py)

### 关键集成点

| MMARL 组件 | HARL 组件 | 交接机制 |
|-----------------|----------------|-------------------|
| `ExperimentConfig` | `args`, `algo_args`, `env_args` | `_to_harl_config()` 转换 |
| `BaseEntrypoint` | `OnPolicyBaseRunner` / `OffPolicyBaseRunner` | `_build_runner()` 工厂方法 |
| `EnvId.interface_factory` | `make_train_env()` / `make_eval_env()` | 通过 `env_args["_use_mmarl_env"]` 注入 |
| `MetricSpec` | `BaseLogger` 子类 | 通过 `env_args["_mmarl_metric_cfgs"]` 传递 |
| `run_group` | 目录结构 | `init_dir()` 中的 `logger_args` |

来源：[/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py), [/packages/HARL/harl/runners/off_policy_base_runner.py#L29](/packages/HARL/harl/runners/off_policy_base_runner.py#L29)

## 配置转换流水线

MMARL 基于 Hydra 的配置必须转换为 HARL 期望的格式。该转换发生在每个入口点的 `_to_harl_config()` 方法中。

```mermaid
graph LR
    subgraph "MMARL Configuration"
        HYDRA["HydraRunConfig"]
        EXP["ExperimentConfig"]
        ENV_CFG["env_config: BaseEnvConfig"]
        ALGO_CFG["algo_config: BaseAlgoConfig"]
        WANDB_CFG["wandb_config: WandbConfig"]
    end
    
    subgraph "Conversion Process"
        TO_HARL["_to_harl_config()"]
        INJECT["Inject MMARL runtime fields"]
    end
    
    subgraph "HARL Format"
        ARGS["args<br/>{'env': str, 'algo': str, 'exp_name': str}"]
        ALGO_ARGS["algo_args<br/>{'train': {...}, 'eval': {...}, 'model': {...}}"]
        ENV_ARGS["env_args<br/>Environment-specific + MMARL fields"]
    end
    
    HYDRA -->|"to_experiment()"| EXP
    EXP --> ENV_CFG
    EXP --> ALGO_CFG
    EXP --> WANDB_CFG
    
    EXP --> TO_HARL
    TO_HARL --> ARGS
    TO_HARL --> ALGO_ARGS
    TO_HARL --> ENV_ARGS
    
    TO_HARL --> INJECT
    INJECT -->|"_use_mmarl_env"| ENV_ARGS
    INJECT -->|"_mmarl_env_id"| ENV_ARGS
    INJECT -->|"_mmarl_metric_cfgs"| ENV_ARGS
    INJECT -->|"_mmarl_playbook_specs"| ENV_ARGS
```

**配置转换过程**

来源：[/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py)

### 注入的 MMARL 运行时字段

MMARL 会向 `env_args` 注入若干特殊字段，用于控制 HARL 中的行为：

| 字段 | 类型 | 目的 |
|-------|------|---------|
| `_use_mmarl_env` | `bool` | 使用 MMARL 环境创建路径的标志 |
| `_mmarl_env_id` | `EnvId` | 用于工厂查找的环境标识符 |
| `_mmarl_env_cfg` | `BaseEnvConfig` | 原始环境配置 |
| `_mmarl_playbook_specs` | `list[PlaybookSpec]` | 用于钩子的剧本配置 |
| `_mmarl_metric_cfgs` | `list[MetricSpec]` | 用于数据采集的指标配置 |
| `_mmarl_summary_specs` | `list[SummarySpec]` | 用于报告的摘要配置 |

这些字段会被 HARL 的环境创建工具与日志系统消费，而无需 HARL 理解 MMARL 的抽象。

来源：[/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py), [/packages/HARL/harl/utils/envs_tools.py#L67](/packages/HARL/harl/utils/envs_tools.py#L67)

### 目录结构初始化

HARL 的 `init_dir()` 函数会创建结果目录结构。当 `logger_args` 包含 `run_group` 时，它会使用 MMARL 的组织化结构：

```
{experiment_dir}/
└── {run_group}/
    ├── train/
    │   └── result/
    │       ├── logs/
    │       ├── models/
    │       ├── config.json
    │       └── progress.txt
    ├── eval/
    │   └── result/
    │       └── metrics.json
    └── render/
        └── result/
            └── videos/
```

否则，它会回退到 HARL 的旧式结构以保持向后兼容性。

来源：[/packages/HARL/harl/utils/configs_tools.py#L92](/packages/HARL/harl/utils/configs_tools.py#L92)

## 环境创建流程

HARL 提供了三个环境创建函数供 MMARL 挂接：`make_train_env()`、`make_eval_env()` 和 `make_render_env()`。该集成使用基于优先级的分发机制。

```mermaid
graph TB
    subgraph "Entry Points"
        MAKE_TRAIN["make_train_env(env_name, seed, n_threads, env_args)"]
        MAKE_EVAL["make_eval_env(env_name, seed, n_threads, env_args)"]
        MAKE_RENDER["make_render_env(env_name, seed, env_args, n_threads)"]
    end
    
    subgraph "Dispatch Logic"
        CHECK_MMARL{"env_args['_use_mmarl_env']<br/>== True?"}
        GET_ENV_ID["mmarl_env_id = env_args['_mmarl_env_id']"]
        MMARL_FACTORY["mmarl_env_id.interface_factory"]
        
        CHECK_DEXHANDS{"env_name == 'dexhands'?"}
        DEXHANDS["DexHandsEnv(...)"]
        
        GET_FACTORY["factory = ENV_FACTORY_REGISTRY[env_name]"]
    end
    
    subgraph "Environment Creation"
        MMARL_TRAIN["interface_factory.make_train_env()"]
        MMARL_EVAL["interface_factory.make_eval_env()"]
        MMARL_RENDER["interface_factory.make_render_env()"]
        
        HARL_TRAIN["factory.make_train_env()"]
        HARL_EVAL["factory.make_eval_env()"]
        HARL_RENDER["factory.make_render_env()"]
    end
    
    subgraph "VecEnv Wrapping"
        VECENV["ShareSubprocVecEnv /<br/>ShareDummyVecEnv"]
    end
    
    MAKE_TRAIN --> CHECK_MMARL
    MAKE_EVAL --> CHECK_MMARL
    MAKE_RENDER --> CHECK_MMARL
    
    CHECK_MMARL -->|"Yes"| GET_ENV_ID
    GET_ENV_ID --> MMARL_FACTORY
    MMARL_FACTORY --> MMARL_TRAIN
    MMARL_FACTORY --> MMARL_EVAL
    MMARL_FACTORY --> MMARL_RENDER
    
    CHECK_MMARL -->|"No"| CHECK_DEXHANDS
    CHECK_DEXHANDS -->|"Yes"| DEXHANDS
    CHECK_DEXHANDS -->|"No"| GET_FACTORY
    GET_FACTORY --> HARL_TRAIN
    GET_FACTORY --> HARL_EVAL
    GET_FACTORY --> HARL_RENDER
    
    MMARL_TRAIN --> VECENV
    MMARL_EVAL --> VECENV
    HARL_TRAIN --> VECENV
    HARL_EVAL --> VECENV
```

**环境创建分发机制**

来源：[/packages/HARL/harl/utils/envs_tools.py#L54](/packages/HARL/harl/utils/envs_tools.py#L54)

### MMARL 优先路径

当 `env_args["_use_mmarl_env"]` 为 `True` 时，HARL 会将环境创建委托给 MMARL 的接口工厂：

```python
# packages/HARL/harl/utils/envs_tools.py:67-69
if env_args.get("_use_mmarl_env", False):
    mmarl_env_id = env_args.get("_mmarl_env_id")
    return mmarl_env_id.interface_factory.make_train_env(seed, n_threads, env_args)
```

这使 MMARL 能够控制整个环境实例化过程，包括：
- 使用自定义配置创建基础环境
- 用 `EnhancedMMARLEnv` 进行包装以支持钩子
- 应用剧本、指标和事件
- 转换为 VecEnv 格式

来源：[/packages/HARL/harl/utils/envs_tools.py#L67](/packages/HARL/harl/utils/envs_tools.py#L67), [/packages/MMARL/mmarl/framework/env/interface_factories/base.py](/packages/MMARL/mmarl/framework/env/interface_factories/base.py)

### HARL 旧式路径

对于非 MMARL 环境，HARL 使用其工厂注册表：

```python
# packages/HARL/harl/utils/envs_tools.py:82-87
factory = ENV_FACTORY_REGISTRY.get(env_name)
if factory is None:
    print("Can not support the " + env_name + "environment.")
    raise NotImplementedError

return factory.make_train_env(seed, n_threads, env_args)
```

此路径用于 HARL 的原生环境（SMAC、MAMuJoCo 等），并提供向后兼容性。

来源：[/packages/HARL/harl/utils/envs_tools.py#L82](/packages/HARL/harl/utils/envs_tools.py#L82), [/packages/HARL/harl/utils/env_factories/base.py#L67](/packages/HARL/harl/utils/env_factories/base.py#L67)

### VecEnv 包装

两条路径最终都会创建一个 `VecEnv` 包装器，用于管理多个并行环境实例：

| VecEnv 类型 | 使用场景 | 机制 |
|-------------|-----------|-----------|
| `ShareDummyVecEnv` | `n_threads == 1` | 在主进程中顺序执行 |
| `ShareSubprocVecEnv` | `n_threads > 1` | 通过子进程并行执行 |

每个环境实例都会被唯一地设置随机种子：
- 训练：`seed + rank * 1000`
- 评估：`seed * 50000 + rank * 10000`
- 渲染：`seed * 60000 + rank * 1000`

来源：[/packages/HARL/harl/utils/env_factories/base.py#L67](/packages/HARL/harl/utils/env_factories/base.py#L67)

## 运行器系统集成HARL 的运行器类（`OnPolicyBaseRunner`、`OffPolicyBaseRunner`）管理训练与评估循环。MMARL 通过入口点中的 `_build_runner()` 工厂方法创建运行器。

```mermaid
graph TB
    subgraph "Runner Initialization"
        BUILD["_build_runner(args, algo_args, env_args)"]
        RUNNER_INIT["Runner.__init__(args, algo_args, env_args)"]
        INIT_DIR["init_dir() creates directories"]
        SAVE_CONFIG["save_config() writes config.json"]
        MAKE_ENVS["make_train_env() & make_eval_env()"]
        INIT_LOGGER["Initialize BaseLogger subclass"]
    end
    
    subgraph "Training Loop"
        RUN["run()"]
        WARMUP["warmup() fills replay buffer"]
        STEP["envs.step(actions)"]
        INSERT["buffer.insert(data)"]
        TRAIN["train() updates policy"]
        EVAL_CHECK{"eval_interval?"}
        EVAL["eval() evaluation"]
        SAVE["save() checkpoint"]
    end
    
    subgraph "Evaluation Loop"
        EVAL_INIT["eval_init()"]
        EVAL_RESET["eval_envs.reset()"]
        EVAL_STEP["eval_envs.step(actions)"]
        EVAL_LOG["logger.eval_per_step()"]
        EVAL_DONE{"all episodes done?"}
        EVAL_FINAL["logger.eval_log()"]
    end
    
    BUILD --> RUNNER_INIT
    RUNNER_INIT --> INIT_DIR
    RUNNER_INIT --> SAVE_CONFIG
    RUNNER_INIT --> MAKE_ENVS
    RUNNER_INIT --> INIT_LOGGER
    
    RUNNER_INIT --> RUN
    RUN --> WARMUP
    WARMUP --> STEP
    STEP --> INSERT
    INSERT --> TRAIN
    TRAIN --> EVAL_CHECK
    EVAL_CHECK -->|"Yes"| EVAL
    EVAL_CHECK -->|"No"| STEP
    EVAL --> SAVE
    SAVE --> STEP
    
    EVAL --> EVAL_INIT
    EVAL_INIT --> EVAL_RESET
    EVAL_RESET --> EVAL_STEP
    EVAL_STEP --> EVAL_LOG
    EVAL_LOG --> EVAL_DONE
    EVAL_DONE -->|"No"| EVAL_STEP
    EVAL_DONE -->|"Yes"| EVAL_FINAL
```

**运行器生命周期与集成点**

来源：[/packages/HARL/harl/runners/off_policy_base_runner.py#L29](/packages/HARL/harl/runners/off_policy_base_runner.py#L29)

### 运行器构建

`OnPolicyBaseRunner` 和 `OffPolicyBaseRunner` 都遵循类似的初始化模式。构造函数执行大量设置：

| Step | Location (Off-Policy) | Location (On-Policy) | Purpose |
|------|----------------------|---------------------|---------|
| Logger 设置 | [/off_policy_base_runner.py#L37](/off_policy_base_runner.py#L37) | [/on_policy_base_runner.py#L39](/on_policy_base_runner.py#L39) | 初始化 `common_logger` 用于结构化日志记录 |
| Seed 设置 | [/off_policy_base_runner.py#L70](/off_policy_base_runner.py#L70) | [/on_policy_base_runner.py#L69](/on_policy_base_runner.py#L69) | 设置全局随机种子 |
| 设备初始化 | [/off_policy_base_runner.py#L71](/off_policy_base_runner.py#L71) | [/on_policy_base_runner.py#L71](/on_policy_base_runner.py#L71) | 配置 GPU/CPU 设备 |
| 目录创建 | [/off_policy_base_runner.py#L85](/off_policy_base_runner.py#L85) | [/on_policy_base_runner.py#L84](/on_policy_base_runner.py#L84) | 创建目录结构，传递带有 `run_group` 的 `logger_args` |
| 配置保存 | [/off_policy_base_runner.py#L101](/off_policy_base_runner.py#L101) | [/on_policy_base_runner.py#L100](/on_policy_base_runner.py#L100) | 写入包含实验参数的 `config.json` |
| 环境创建 | [/off_policy_base_runner.py#L134](/off_policy_base_runner.py#L134) | [/on_policy_base_runner.py#L133](/on_policy_base_runner.py#L133) | 调用 `make_train_env()` 和 `make_eval_env()` |
| Actor 设置 | [/off_policy_base_runner.py#L172](/off_policy_base_runner.py#L172) | [/on_policy_base_runner.py#L159](/on_policy_base_runner.py#L159) | 初始化策略网络（共享或异构） |
| Critic 设置 | [/off_policy_base_runner.py#L203](/off_policy_base_runner.py#L203) | [/on_policy_base_runner.py#L201](/on_policy_base_runner.py#L201) | 初始化价值网络 |
| Buffer 创建 | [/off_policy_base_runner.py#L212](/off_policy_base_runner.py#L212) | [/on_policy_base_runner.py#L191](/on_policy_base_runner.py#L191) | 创建经验缓冲区（回放或 on-policy） |
| Logger 创建 | [/off_policy_base_runner.py#L154](/off_policy_base_runner.py#L154) | [/on_policy_base_runner.py#L229](/on_policy_base_runner.py#L229) | 从 `LOGGER_REGISTRY` 实例化环境特定的 logger |

关键差异在于，off-policy 运行器通过 `OffPolicyBufferEP` 和 `OffPolicyBufferFP` 同时支持 EP（环境提供）与 FP（特征裁剪）状态类型，而 on-policy 运行器使用 `OnPolicyCriticBufferEP` 和 `OnPolicyCriticBufferFP`。

来源：[/packages/HARL/harl/runners/off_policy_base_runner.py#L30](/packages/HARL/harl/runners/off_policy_base_runner.py#L30)、[/packages/HARL/harl/runners/on_policy_base_runner.py#L32](/packages/HARL/harl/runners/on_policy_base_runner.py#L32)

### 训练循环集成

`run()` 方法实现主要训练循环：

```python
# packages/HARL/harl/runners/off_policy_base_runner.py:293-374
for step in range(1, steps + 1):
    actions = self.get_actions(obs, available_actions=available_actions, add_random=True)
    (new_obs, new_share_obs, rewards, dones, infos, new_available_actions) = self.envs.step(actions)
    
    data = (share_obs, obs.transpose(1, 0, 2), actions.transpose(1, 0, 2), ...)
    self.insert(data)
    
    if step % self.algo_args["train"]["train_interval"] == 0:
        for _ in range(update_num):
            self.train()
    
    if step % self.algo_args["train"]["eval_interval"] == 0:
        if self.algo_args["eval"]["use_eval"]:
            self.eval(cur_step)
            if eval_result > self.best_eval:
                self.save()
                self.best_eval = eval_result
```

关键集成点：
- **环境交互**：使用由 MMARL 工厂创建的 `VecEnv.step()`
- **数据收集**：用 transition 数据调用 `buffer.insert()`
- **策略更新**：按配置间隔调用 `train()`
- **Checkpointing**：当评估结果提升时保存模型

来源：[/packages/HARL/harl/runners/off_policy_base_runner.py#L268](/packages/HARL/harl/runners/off_policy_base_runner.py#L268)

### 评估集成

HARL 通过运行器的 `eval()` 方法支持两种评估模式：

#### 标准评估模式

`eval()` 方法在所有线程上累积 episode，直到达到 `eval_episodes`：

```python
# packages/HARL/harl/runners/on_policy_base_runner.py:582-680
def eval(self):
    self.logger.eval_init()
    eval_episode = 0
    eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()
    
    while True:
        eval_actions = [self.actor[agent_id].act(..., deterministic=True) ...]
        (eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions) = self.eval_envs.step(eval_actions)
        
        self.logger.eval_per_step(eval_data)
        
        for eval_i in range(n_eval_rollout_threads):
            if eval_dones_env[eval_i]:
                eval_episode += 1
                self.logger.eval_thread_done(eval_i)
        
        if eval_episode >= self.algo_args["eval"]["eval_episodes"]:
            self.logger.eval_log(eval_episode)
            break
```

#### Eval Once 模式

`eval_once()` 方法每个线程恰好运行一个 episode，适用于网格评估：

```python
# packages/HARL/harl/runners/on_policy_base_runner.py:683-783
def eval_once(self):
    thread_done_flags = [False] * n_eval_rollout_threads
    
    while not all(thread_done_flags):
        eval_actions = [self.actor[agent_id].act(..., deterministic=True) ...]
        (eval_obs, ..., eval_dones, ...) = self.eval_envs.step(eval_actions)
        
        for eval_i in range(n_eval_rollout_threads):
            if eval_dones_env[eval_i] and not thread_done_flags[eval_i]:
                thread_done_flags[eval_i] = True
                self.logger.eval_thread_done(eval_i)
    
    self.logger.eval_log(len(thread_done_flags))
```

当 `is_eval_once=True` 时，此模式会通过入口点激活，从而防止线程运行多个 episode。

评估指标会记录到：
- **TensorBoard**：通过 `writter.add_scalars()`
- **Wandb**：通过 `wandb.log()`
- **Progress file**：通过 `log_file.write()`
- **Rich Console**：通过 `eval_log()` 中的格式化表格

来源：[/packages/HARL/harl/runners/on_policy_base_runner.py#L582](/packages/HARL/harl/runners/on_policy_base_runner.py#L582)、[/packages/HARL/harl/runners/off_policy_base_runner.py#L594](/packages/HARL/harl/runners/off_policy_base_runner.py#L594)

## 算法注册表与配置

HARL 提供两个注册表用于算法选择：用于 actor 实现的 `ALGO_REGISTRY`，以及用于 critic 实现的 `CRITIC_REGISTRY`。MMARL 入口点通过 `algo_config.algo_id` 字段选择算法。

### 算法注册表结构

| Registry | Module | Purpose |
|----------|--------|---------|
| `ALGO_REGISTRY` | `harl.algorithms.actors` | 将算法 ID 映射到 actor 类（策略网络） |
| `CRITIC_REGISTRY` | `harl.algorithms.critics` | 将算法 ID 映射到 critic 类（价值网络） |

**支持的算法**

On-Policy 算法：
- `happo` - 异构智能体近端策略优化
- `hatrpo` - 异构智能体信赖域策略优化  
- `haa2c` - 异构智能体优势 Actor-Critic
- `haddpg` - 异构智能体深度确定性策略梯度
- `hatd3` - 异构智能体 Twin Delayed DDPG
- `hasac` - 异构智能体 Soft Actor-Critic
- `had3qn` - 异构智能体 Dueling Double DQN
- `maddpg` - 多智能体深度确定性策略梯度
- `matd3` - 多智能体 Twin Delayed DDPG
- `mappo` - 多智能体近端策略优化

Off-Policy 算法：
- `hasac` - 异构智能体 Soft Actor-Critic
- `had3qn` - 异构智能体 Dueling Double DQN
- `maddpg` - 多智能体深度确定性策略梯度
- `matd3` - 多智能体 Twin Delayed DDPG

### Actor 初始化

在运行器构造函数中，基于 `share_param` 配置实例化 actors：

```python
# Shared parameters (homogeneous agents)
# packages/HARL/harl/runners/on_policy_base_runner.py:159-178
if self.share_param:
    self.actor = []
    agent = ALGO_REGISTRY[args["algo"]](
        {**algo_args["model"], **algo_args["algo"]},
        self.envs.observation_space[0],
        self.envs.action_space[0],
        device=self.device,
    )
    self.actor.append(agent)
    for agent_id in range(1, self.num_agents):
        self.actor.append(self.actor[0])  # Share same instance

# Independent parameters (heterogeneous agents)
# packages/HARL/harl/runners/on_policy_base_runner.py:179-188
else:
    self.actor = []
    for agent_id in range(self.num_agents):
        agent = ALGO_REGISTRY[args["algo"]](
            {**algo_args["model"], **algo_args["algo"]},
            self.envs.observation_space[agent_id],
            self.envs.action_space[agent_id],
            device=self.device,
        )
        self.actor.append(agent)
```

### Critic 初始化

Critic 在 on-policy 与 off-policy 运行器之间有所不同：

**On-Policy**：跨智能体共享的单个 `VCritic` 实例  
```python
# packages/HARL/harl/runners/on_policy_base_runner.py:201-205
self.critic = VCritic(
    {**algo_args["model"], **algo_args["algo"]},
    share_observation_space,
    device=self.device,
)
```**Off-Policy**：根据算法从 `CRITIC_REGISTRY` 中选择 Critic  
```python
# packages/HARL/harl/runners/off_policy_base_runner.py:203-211
self.critic = CRITIC_REGISTRY[args["algo"]](
    {**algo_args["train"], **algo_args["model"], **algo_args["algo"]},
    self.envs.share_observation_space[0],
    self.envs.action_space,
    self.num_agents,
    self.state_type,
    device=self.device,
)
```

### 多算法评估

MMARL 支持通过 `MultiAlgoEvalConfig` 使用多个算法评估相同的环境配置。入口点的 `_to_harl_config()` 方法负责处理特定于算法的配置选择：

```python
# packages/MMARL/mmarl/framework/core/entrypoint.py
if hasattr(self.exp_config, "multi_algo_eval"):
    algo_config = self.exp_config.multi_algo_eval.get_by_algo(algo_id)
```

这允许在一致的环境设置下系统性地比较算法性能。

来源：[/packages/HARL/harl/runners/on_policy_base_runner.py#L159](/packages/HARL/harl/runners/on_policy_base_runner.py#L159)、[/packages/HARL/harl/runners/off_policy_base_runner.py#L172](/packages/HARL/harl/runners/off_policy_base_runner.py#L172)、[/packages/HARL/harl/algorithms/actors/__init__.py](/packages/HARL/harl/algorithms/actors/__init__.py)、[/packages/HARL/harl/algorithms/critics/__init__.py](/packages/HARL/harl/algorithms/critics/__init__.py)

## 日志系统集成

HARL 的日志系统使用基于协议的设计，其中每个环境都可以提供自定义的 logger 实现。MMARL 通过 Summary 系统扩展了这一点，用于结构化报告。

```mermaid
graph TB
    subgraph "Logger Protocol"
        BASE["BaseLogger<br/>Base class with standard interface"]
        
        INIT["init(episodes)"]
        EPISODE_INIT["episode_init(episode)"]
        PER_STEP["per_step(data)"]
        EPISODE_LOG["episode_log(train_infos)"]
        
        EVAL_INIT["eval_init()"]
        EVAL_STEP["eval_per_step(eval_data)"]
        EVAL_DONE["eval_thread_done(tid)"]
        EVAL_LOG["eval_log(eval_episode)"]
    end
    
    subgraph "Environment-Specific Loggers"
        MW_LOGGER["PettingZooMWLogger"]
        MAPDN_LOGGER["MAPDNLogger"]
        SUMO_LOGGER["PettingZooSumoLogger"]
        OVERCOOKED_LOGGER["OvercookedLogger"]
    end
    
    subgraph "Output Channels"
        TENSORBOARD["TensorBoard<br/>self.writter.add_scalars()"]
        WANDB["Wandb<br/>wandb.log()"]
        FILE["Progress File<br/>progress.txt"]
        STDOUT["Rich Console<br/>Formatted tables"]
    end
    
    subgraph "MMARL Extensions"
        SUMMARY_SPECS["Summary Specs<br/>env_args['_mmarl_summary_specs']"]
        SUMMARY_INST["BaseSummary instances"]
        SUMMARY_GEN["summary.generate(logger, ctx)"]
    end
    
    BASE --> INIT
    BASE --> EPISODE_INIT
    BASE --> PER_STEP
    BASE --> EPISODE_LOG
    BASE --> EVAL_INIT
    BASE --> EVAL_STEP
    BASE --> EVAL_DONE
    BASE --> EVAL_LOG
    
    BASE -->|"subclass"| MW_LOGGER
    BASE -->|"subclass"| MAPDN_LOGGER
    BASE -->|"subclass"| SUMO_LOGGER
    BASE -->|"subclass"| OVERCOOKED_LOGGER
    
    EVAL_LOG --> TENSORBOARD
    EVAL_LOG --> WANDB
    EVAL_LOG --> FILE
    EVAL_LOG --> STDOUT
    
    SUMMARY_SPECS -->|"build()"| SUMMARY_INST
    EVAL_LOG --> SUMMARY_GEN
    SUMMARY_INST --> SUMMARY_GEN
    SUMMARY_GEN --> STDOUT
```

**Logger 系统架构**

来源：[/packages/HARL/harl/common/base_logger.py#L23](/packages/HARL/harl/common/base_logger.py#L23)

### BaseLogger 协议

`BaseLogger` 类定义了所有环境 logger 的标准接口：

| 方法 | 调用方 | 目的 |
|--------|-----------|---------|
| `init(episodes)` | `OnPolicyBaseRunner` | 初始化训练回合跟踪 |
| `episode_init(episode)` | Training loop | 开始新回合日志记录 |
| `per_step(data)` | Training loop | 记录每步信息 |
| `episode_log(train_infos)` | Training loop | 记录回合摘要和指标 |
| `eval_init()` | `eval()` method | 初始化评估跟踪 |
| `eval_per_step(eval_data, active_mask)` | Evaluation loop | 用于步数据收集的模板方法 |
| `_eval_per_step_hook(...)` | `eval_per_step()` | 面向环境特定指标的钩子 |
| `eval_thread_done(tid)` | Evaluation loop | 标记评估线程完成 |
| `eval_log(eval_episode)` | `eval()` method | 生成评估报告 |

`eval_per_step()` 方法使用模板模式，将核心奖励收集与环境特定逻辑分离：

```python
# packages/HARL/harl/common/base_logger.py:160-194
def eval_per_step(self, eval_data, active_mask: list[bool] | None = None):
    """Template method: handles common reward collection, then calls hook."""
    (eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions) = eval_data
    
    # Collect rewards for active threads only
    for eval_i in range(n_eval_rollout_threads):
        if active_mask is None or active_mask[eval_i]:
            self.one_episode_rewards[eval_i].append(eval_rewards[eval_i])
    
    # Call subclass hook for environment-specific metrics
    self._eval_per_step_hook(eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions, active_mask=active_mask)
```

`active_mask` 参数通过过滤掉已经完成其回合的线程来支持 eval_once 模式，从而防止重复的指标收集。

来源：[/packages/HARL/harl/common/base_logger.py#L23](/packages/HARL/harl/common/base_logger.py#L23)

### 环境特定的 Loggers

每个环境都提供一个自定义 logger，通过实现 `_eval_per_step_hook()` 来提供领域特定指标：

**PettingZooMWLogger**（[/pettingzoo_mw_logger.py#L20](/pettingzoo_mw_logger.py#L20)）：
```python
# packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py:50-116
def _eval_per_step_hook(self, eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions, active_mask=None):
    for i in range(n_threads):
        if active_mask is not None and not active_mask[i]:
            continue  # Skip inactive threads
        
        if not eval_dones[i][0]:
            self.test_data["angle_data"][i].append(eval_infos[i][0]["package_angle"])
            self.test_data["max_angle_data"][i] = max(...)
        
        if eval_dones[i][0]:
            self.test_data["terminate_at"].append(eval_infos[i][0]["curr_step"])
            self.test_data["package_x"].append(eval_infos[i][0]["package_x"])
```  
跟踪的指标：package angle、delta angle、termination step、terrain parameters、velocity deviation。

**PettingZooSumoLogger**（[/pettingzoo_sumo_logger.py#L16](/pettingzoo_sumo_logger.py#L16)）：
```python
# packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py:52-82
def _eval_per_step_hook(self, ..., active_mask=None):
    for i in range(len(eval_infos)):
        if active_mask is not None and not active_mask[i]:
            continue
        
        if not eval_dones[i][0]:
            self.test_data["system_total_waiting_time"].append(eval_infos[i][0]["system_total_waiting_time"])
```  
跟踪的指标：system total waiting time、traffic congestion indicators、queue lengths。

**MAPDNLogger**：  
跟踪的指标：电压控制（失控百分比、偏差）、线损、Q 损耗、可控性比率、电网稳定性。

**Registry 查询**：  
运行器通过 `LOGGER_REGISTRY[env_name]` 选择合适的 logger：

```python
# packages/HARL/harl/envs/__init__.py:21-37
LOGGER_REGISTRY = {
    "smac": SMACLogger,
    "pettingzoo_mw": PettingZooMWLogger,
    "sumo": PettingZooSumoLogger,
    "mapdn": MAPDNLogger,
    "overcooked": OvercookedLogger,
    ...
}
```

来源：[/packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py#L20](/packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py#L20)、[/packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py#L16](/packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py#L16)、[/packages/HARL/harl/envs/__init__.py#L21](/packages/HARL/harl/envs/__init__.py#L21)

### MMARL Summary 集成

MMARL 使用 Summary 系统扩展了 HARL 的日志，用于结构化报告。Summary 规范在配置转换期间通过 `env_args` 注入，并在 `BaseLogger.__init__()` 中实例化：

```python
# packages/HARL/harl/common/base_logger.py:54-61
self._summaries = []
if "_mmarl_summary_specs" in env_args:
    from mmarl.framework.core.env.summaries import SummarySpec
    
    for spec in env_args["_mmarl_summary_specs"]:
        if isinstance(spec, SummarySpec):
            self._summaries.append(spec.build())
```

在评估日志期间，summaries 会在 `eval_log()` 中执行：

```python
# packages/HARL/harl/common/base_logger.py:278-291
ctx = {
    "eval_episode": eval_episode,
    "total_num_steps": self.total_num_steps,
}

for summary in self._summaries:
    try:
        report = summary.generate(self, ctx)
        if report:
            print(report)  # Output to console
    except Exception as e:
        logger.warning("Summary '%s' failed: %s", summary.name, e)
```

Summary 系统可以通过 `self` 引用访问 logger 的完整数据，包括：
- `self.test_data`：评估期间收集的环境特定指标
- `self.eval_episode_rewards`：回合奖励历史
- `self.eval_infos`：最近的 step info 字典

这使 MMARL 能够注入自定义报告逻辑（terrain analysis、phase classification、convergence metrics 等），而无需修改 HARL 的 logger 实现。

来源：[/packages/HARL/harl/common/base_logger.py#L54](/packages/HARL/harl/common/base_logger.py#L54)、[/packages/HARL/harl/common/base_logger.py#L278](/packages/HARL/harl/common/base_logger.py#L278)

### 输出通道

HARL loggers 会写入多个输出通道：

| 通道 | 实现 | 目的 |
|---------|----------------|---------|
| **TensorBoard** | `self.writter.add_scalars()` | 实时训练指标可视化 |
| **Wandb** | `wandb.log()` | 基于云的实验跟踪 |
| **Progress File** | `self.log_file.write()` | 用于后处理的 CSV 格式 |
| **Rich Console** | `rich.console.Console().print()` | 终端中的格式化表格 |

`BaseLogger` 提供标准日志方法（`debug()`、`info()`、`warning()`、`error()`），这些方法会委托给 `common_logger` 进行结构化日志记录。

来源：[/packages/HARL/harl/common/base_logger.py#L274](/packages/HARL/harl/common/base_logger.py#L274)

## 配置序列化

HARL 的配置系统处理将实验参数序列化到 `config.json`。MMARL 注入的运行时字段会在序列化期间被过滤掉：

```python
# packages/HARL/harl/utils/configs_tools.py:209-230
def save_config(args, algo_args, env_args, run_dir):
    env_args_copy = env_args.copy()
    # Remove MMARL runtime fields (contain non-serializable objects)
    env_args_copy.pop("_use_mmarl_env", None)
    env_args_copy.pop("_mmarl_env_id", None)
    env_args_copy.pop("_mmarl_env_cfg", None)
    env_args_copy.pop("_mmarl_playbook_specs", None)
    env_args_copy.pop("_mmarl_metric_cfgs", None)
    
    config = {"main_args": args, "algo_args": algo_args, "env_args": env_args_copy}
    config_json = convert_json(config)
    output = json.dumps(config_json, separators=(",", ":\t"), indent=4, sort_keys=True, default=str)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as out:
        out.write(output)
```

`convert_json()` 函数会递归处理不可序列化对象：
- Dataclasses → `asdict(obj)`
- 带有 `__dict__` 的对象 → 字典表示
- 其他所有内容 → `str(obj)`

这确保配置文件具有人类可读性并且可复现。

来源：[/packages/HARL/harl/utils/configs_tools.py#L158](/packages/HARL/harl/utils/configs_tools.py#L158)

---