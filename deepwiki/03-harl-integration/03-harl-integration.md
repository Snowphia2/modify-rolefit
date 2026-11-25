# HARL Integration

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

- [packages/HARL/harl/common/base_logger.py](/packages/HARL/harl/common/base_logger.py)
- [packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py](/packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py)
- [packages/HARL/harl/envs/pettingzoo_mw_llm/pettingzoo_mw_llm_logger.py](/packages/HARL/harl/envs/pettingzoo_mw_llm/pettingzoo_mw_llm_logger.py)
- [packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py](/packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py)
- [packages/HARL/harl/runners/off_policy_base_runner.py](/packages/HARL/harl/runners/off_policy_base_runner.py)
- [packages/HARL/harl/runners/on_policy_base_runner.py](/packages/HARL/harl/runners/on_policy_base_runner.py)

</details>



HARL (Heterogeneous-Agent Reinforcement Learning) is the underlying RL library that provides algorithm implementations, training loops, and environment management. MMARL acts as an orchestration layer, providing experiment management, configuration handling, and extensibility features. This page documents the integration points between MMARL and HARL.

For MMARL framework orchestration, see page 2.1. For environment abstractions, see page 2.5. For runner implementation details, see page 3.1. For algorithm selection, see page 3.2. For logging implementation, see page 3.3.

## Integration Architecture

The integration between MMARL and HARL follows a clean handoff pattern where MMARL handles configuration management and experiment setup, then delegates algorithm execution to HARL's runner system.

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

**Integration Flow Overview**

Sources: [/packages/MMARL/mmarl/framework/core/customized_env.py](/packages/MMARL/mmarl/framework/core/customized_env.py), [/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py)

### Key Integration Points

| MMARL Component | HARL Component | Handoff Mechanism |
|-----------------|----------------|-------------------|
| `ExperimentConfig` | `args`, `algo_args`, `env_args` | `_to_harl_config()` conversion |
| `BaseEntrypoint` | `OnPolicyBaseRunner` / `OffPolicyBaseRunner` | `_build_runner()` factory method |
| `EnvId.interface_factory` | `make_train_env()` / `make_eval_env()` | Injected via `env_args["_use_mmarl_env"]` |
| `MetricSpec` | `BaseLogger` subclasses | Passed via `env_args["_mmarl_metric_cfgs"]` |
| `run_group` | Directory structure | `logger_args` in `init_dir()` |

Sources: [/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py), [/packages/HARL/harl/runners/off_policy_base_runner.py#L29](/packages/HARL/harl/runners/off_policy_base_runner.py#L29)

## Configuration Conversion Pipeline

MMARL's Hydra-based configuration must be converted to HARL's expected format. This conversion happens in the `_to_harl_config()` method of each entrypoint.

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

**Configuration Conversion Process**

Sources: [/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py)

### Injected MMARL Runtime Fields

MMARL injects several special fields into `env_args` that control behavior in HARL:

| Field | Type | Purpose |
|-------|------|---------|
| `_use_mmarl_env` | `bool` | Flag to use MMARL environment creation path |
| `_mmarl_env_id` | `EnvId` | Environment identifier for factory lookup |
| `_mmarl_env_cfg` | `BaseEnvConfig` | Original environment configuration |
| `_mmarl_playbook_specs` | `list[PlaybookSpec]` | Playbook configurations for hooks |
| `_mmarl_metric_cfgs` | `list[MetricSpec]` | Metric configurations for data collection |
| `_mmarl_summary_specs` | `list[SummarySpec]` | Summary configurations for reporting |

These fields are consumed by HARL's environment creation utilities and logging system without HARL needing to understand MMARL's abstractions.

Sources: [/packages/MMARL/mmarl/framework/core/entrypoint.py](/packages/MMARL/mmarl/framework/core/entrypoint.py), [/packages/HARL/harl/utils/envs_tools.py#L67](/packages/HARL/harl/utils/envs_tools.py#L67)

### Directory Structure Initialization

HARL's `init_dir()` function creates the results directory structure. When `logger_args` contains a `run_group`, it uses MMARL's organized structure:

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

Otherwise, it falls back to HARL's legacy structure for backward compatibility.

Sources: [/packages/HARL/harl/utils/configs_tools.py#L92](/packages/HARL/harl/utils/configs_tools.py#L92)

## Environment Creation Flow

HARL provides three environment creation functions that MMARL hooks into: `make_train_env()`, `make_eval_env()`, and `make_render_env()`. The integration uses a priority-based dispatch mechanism.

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

**Environment Creation Dispatch Mechanism**

Sources: [/packages/HARL/harl/utils/envs_tools.py#L54](/packages/HARL/harl/utils/envs_tools.py#L54)

### MMARL Priority Path

When `env_args["_use_mmarl_env"]` is `True`, HARL delegates environment creation to MMARL's interface factory:

```python
# packages/HARL/harl/utils/envs_tools.py:67-69
if env_args.get("_use_mmarl_env", False):
    mmarl_env_id = env_args.get("_mmarl_env_id")
    return mmarl_env_id.interface_factory.make_train_env(seed, n_threads, env_args)
```

This allows MMARL to control the entire environment instantiation process, including:
- Creating the base environment with custom configuration
- Wrapping it with `EnhancedMMARLEnv` for hooks
- Applying playbooks, metrics, and events
- Converting to VecEnv format

Sources: [/packages/HARL/harl/utils/envs_tools.py#L67](/packages/HARL/harl/utils/envs_tools.py#L67), [/packages/MMARL/mmarl/framework/env/interface_factories/base.py](/packages/MMARL/mmarl/framework/env/interface_factories/base.py)

### HARL Legacy Path

For non-MMARL environments, HARL uses its factory registry:

```python
# packages/HARL/harl/utils/envs_tools.py:82-87
factory = ENV_FACTORY_REGISTRY.get(env_name)
if factory is None:
    print("Can not support the " + env_name + "environment.")
    raise NotImplementedError

return factory.make_train_env(seed, n_threads, env_args)
```

This path is used for HARL's native environments (SMAC, MAMuJoCo, etc.) and provides backward compatibility.

Sources: [/packages/HARL/harl/utils/envs_tools.py#L82](/packages/HARL/harl/utils/envs_tools.py#L82), [/packages/HARL/harl/utils/env_factories/base.py#L67](/packages/HARL/harl/utils/env_factories/base.py#L67)

### VecEnv Wrapping

Both paths ultimately create a `VecEnv` wrapper that manages multiple parallel environment instances:

| VecEnv Type | Used When | Mechanism |
|-------------|-----------|-----------|
| `ShareDummyVecEnv` | `n_threads == 1` | Sequential execution in main process |
| `ShareSubprocVecEnv` | `n_threads > 1` | Parallel execution via subprocesses |

Each environment instance is seeded uniquely:
- Training: `seed + rank * 1000`
- Evaluation: `seed * 50000 + rank * 10000`
- Rendering: `seed * 60000 + rank * 1000`

Sources: [/packages/HARL/harl/utils/env_factories/base.py#L67](/packages/HARL/harl/utils/env_factories/base.py#L67)

## Runner System Integration

HARL's runner classes (`OnPolicyBaseRunner`, `OffPolicyBaseRunner`) manage the training and evaluation loops. MMARL creates runners via the `_build_runner()` factory method in the entrypoint.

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

**Runner Lifecycle and Integration Points**

Sources: [/packages/HARL/harl/runners/off_policy_base_runner.py#L29](/packages/HARL/harl/runners/off_policy_base_runner.py#L29)

### Runner Construction

Both `OnPolicyBaseRunner` and `OffPolicyBaseRunner` follow similar initialization patterns. The constructor performs extensive setup:

| Step | Location (Off-Policy) | Location (On-Policy) | Purpose |
|------|----------------------|---------------------|---------|
| Logger setup | [/off_policy_base_runner.py#L37](/off_policy_base_runner.py#L37) | [/on_policy_base_runner.py#L39](/on_policy_base_runner.py#L39) | Initialize `common_logger` for structured logging |
| Seed setting | [/off_policy_base_runner.py#L70](/off_policy_base_runner.py#L70) | [/on_policy_base_runner.py#L69](/on_policy_base_runner.py#L69) | Set global random seeds |
| Device initialization | [/off_policy_base_runner.py#L71](/off_policy_base_runner.py#L71) | [/on_policy_base_runner.py#L71](/on_policy_base_runner.py#L71) | Configure GPU/CPU device |
| Directory creation | [/off_policy_base_runner.py#L85](/off_policy_base_runner.py#L85) | [/on_policy_base_runner.py#L84](/on_policy_base_runner.py#L84) | Create directory structure, pass `logger_args` with `run_group` |
| Config saving | [/off_policy_base_runner.py#L101](/off_policy_base_runner.py#L101) | [/on_policy_base_runner.py#L100](/on_policy_base_runner.py#L100) | Write `config.json` with experiment parameters |
| Environment creation | [/off_policy_base_runner.py#L134](/off_policy_base_runner.py#L134) | [/on_policy_base_runner.py#L133](/on_policy_base_runner.py#L133) | Call `make_train_env()` and `make_eval_env()` |
| Actor setup | [/off_policy_base_runner.py#L172](/off_policy_base_runner.py#L172) | [/on_policy_base_runner.py#L159](/on_policy_base_runner.py#L159) | Initialize policy networks (shared or heterogeneous) |
| Critic setup | [/off_policy_base_runner.py#L203](/off_policy_base_runner.py#L203) | [/on_policy_base_runner.py#L201](/on_policy_base_runner.py#L201) | Initialize value network(s) |
| Buffer creation | [/off_policy_base_runner.py#L212](/off_policy_base_runner.py#L212) | [/on_policy_base_runner.py#L191](/on_policy_base_runner.py#L191) | Create experience buffer (replay or on-policy) |
| Logger creation | [/off_policy_base_runner.py#L154](/off_policy_base_runner.py#L154) | [/on_policy_base_runner.py#L229](/on_policy_base_runner.py#L229) | Instantiate environment-specific logger from `LOGGER_REGISTRY` |

The key difference is that off-policy runners support both EP (Environment Provided) and FP (Feature Pruned) state types via `OffPolicyBufferEP` and `OffPolicyBufferFP`, while on-policy runners use `OnPolicyCriticBufferEP` and `OnPolicyCriticBufferFP`.

Sources: [/packages/HARL/harl/runners/off_policy_base_runner.py#L30](/packages/HARL/harl/runners/off_policy_base_runner.py#L30), [/packages/HARL/harl/runners/on_policy_base_runner.py#L32](/packages/HARL/harl/runners/on_policy_base_runner.py#L32)

### Training Loop Integration

The `run()` method implements the main training loop:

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

Key integration points:
- **Environment interaction**: Uses `VecEnv.step()` created by MMARL's factory
- **Data collection**: Calls `buffer.insert()` with transition data
- **Policy updates**: Calls `train()` at configured intervals
- **Checkpointing**: Saves models when evaluation improves

Sources: [/packages/HARL/harl/runners/off_policy_base_runner.py#L268](/packages/HARL/harl/runners/off_policy_base_runner.py#L268)

### Evaluation Integration

HARL supports two evaluation modes via the runner's `eval()` method:

#### Standard Evaluation Mode

The `eval()` method accumulates episodes across all threads until reaching `eval_episodes`:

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

#### Eval Once Mode

The `eval_once()` method runs exactly one episode per thread, useful for grid evaluations:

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

This mode is activated via the entrypoint when `is_eval_once=True`, preventing threads from running multiple episodes.

Evaluation metrics are logged to:
- **TensorBoard**: Via `writter.add_scalars()`
- **Wandb**: Via `wandb.log()`
- **Progress file**: Via `log_file.write()`
- **Rich Console**: Via formatted tables in `eval_log()`

Sources: [/packages/HARL/harl/runners/on_policy_base_runner.py#L582](/packages/HARL/harl/runners/on_policy_base_runner.py#L582), [/packages/HARL/harl/runners/off_policy_base_runner.py#L594](/packages/HARL/harl/runners/off_policy_base_runner.py#L594)

## Algorithm Registry and Configuration

HARL provides two registries for algorithm selection: `ALGO_REGISTRY` for actor implementations and `CRITIC_REGISTRY` for critic implementations. The MMARL entrypoint selects algorithms via the `algo_config.algo_id` field.

### Algorithm Registry Structure

| Registry | Module | Purpose |
|----------|--------|---------|
| `ALGO_REGISTRY` | `harl.algorithms.actors` | Maps algorithm IDs to actor classes (policy networks) |
| `CRITIC_REGISTRY` | `harl.algorithms.critics` | Maps algorithm IDs to critic classes (value networks) |

**Supported Algorithms**

On-Policy Algorithms:
- `happo` - Heterogeneous-Agent Proximal Policy Optimization
- `hatrpo` - Heterogeneous-Agent Trust Region Policy Optimization  
- `haa2c` - Heterogeneous-Agent Advantage Actor-Critic
- `haddpg` - Heterogeneous-Agent Deep Deterministic Policy Gradient
- `hatd3` - Heterogeneous-Agent Twin Delayed DDPG
- `hasac` - Heterogeneous-Agent Soft Actor-Critic
- `had3qn` - Heterogeneous-Agent Dueling Double DQN
- `maddpg` - Multi-Agent Deep Deterministic Policy Gradient
- `matd3` - Multi-Agent Twin Delayed DDPG
- `mappo` - Multi-Agent Proximal Policy Optimization

Off-Policy Algorithms:
- `hasac` - Heterogeneous-Agent Soft Actor-Critic
- `had3qn` - Heterogeneous-Agent Dueling Double DQN
- `maddpg` - Multi-Agent Deep Deterministic Policy Gradient
- `matd3` - Multi-Agent Twin Delayed DDPG

### Actor Initialization

Actors are instantiated in the runner constructor based on the `share_param` configuration:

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

### Critic Initialization

Critics differ between on-policy and off-policy runners:

**On-Policy**: Single `VCritic` instance shared across agents
```python
# packages/HARL/harl/runners/on_policy_base_runner.py:201-205
self.critic = VCritic(
    {**algo_args["model"], **algo_args["algo"]},
    share_observation_space,
    device=self.device,
)
```

**Off-Policy**: Critic selected from `CRITIC_REGISTRY` based on algorithm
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

### Multi-Algorithm Evaluation

MMARL supports evaluating the same environment configuration with multiple algorithms via `MultiAlgoEvalConfig`. The entrypoint's `_to_harl_config()` method handles algorithm-specific configuration selection:

```python
# packages/MMARL/mmarl/framework/core/entrypoint.py
if hasattr(self.exp_config, "multi_algo_eval"):
    algo_config = self.exp_config.multi_algo_eval.get_by_algo(algo_id)
```

This allows systematic comparison of algorithm performance across consistent environment settings.

Sources: [/packages/HARL/harl/runners/on_policy_base_runner.py#L159](/packages/HARL/harl/runners/on_policy_base_runner.py#L159), [/packages/HARL/harl/runners/off_policy_base_runner.py#L172](/packages/HARL/harl/runners/off_policy_base_runner.py#L172), [/packages/HARL/harl/algorithms/actors/__init__.py](/packages/HARL/harl/algorithms/actors/__init__.py), [/packages/HARL/harl/algorithms/critics/__init__.py](/packages/HARL/harl/algorithms/critics/__init__.py)

## Logging System Integration

HARL's logging system uses a protocol-based design where each environment can provide a custom logger implementation. MMARL extends this with the Summary system for structured reporting.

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

**Logger System Architecture**

Sources: [/packages/HARL/harl/common/base_logger.py#L23](/packages/HARL/harl/common/base_logger.py#L23)

### BaseLogger Protocol

The `BaseLogger` class defines the standard interface for all environment loggers:

| Method | Called By | Purpose |
|--------|-----------|---------|
| `init(episodes)` | `OnPolicyBaseRunner` | Initialize training episode tracking |
| `episode_init(episode)` | Training loop | Start new episode logging |
| `per_step(data)` | Training loop | Log per-step information |
| `episode_log(train_infos)` | Training loop | Log episode summary and metrics |
| `eval_init()` | `eval()` method | Initialize evaluation tracking |
| `eval_per_step(eval_data, active_mask)` | Evaluation loop | Template method for step data collection |
| `_eval_per_step_hook(...)` | `eval_per_step()` | Hook for environment-specific metrics |
| `eval_thread_done(tid)` | Evaluation loop | Mark evaluation thread completion |
| `eval_log(eval_episode)` | `eval()` method | Generate evaluation report |

The `eval_per_step()` method uses a template pattern to separate core reward collection from environment-specific logic:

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

The `active_mask` parameter supports eval_once mode by filtering out threads that have already completed their episode, preventing duplicate metric collection.

Sources: [/packages/HARL/harl/common/base_logger.py#L23](/packages/HARL/harl/common/base_logger.py#L23)

### Environment-Specific Loggers

Each environment provides a custom logger that implements `_eval_per_step_hook()` for domain-specific metrics:

**PettingZooMWLogger** ([/pettingzoo_mw_logger.py#L20](/pettingzoo_mw_logger.py#L20)):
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
Metrics tracked: package angle, delta angle, termination step, terrain parameters, velocity deviation.

**PettingZooSumoLogger** ([/pettingzoo_sumo_logger.py#L16](/pettingzoo_sumo_logger.py#L16)):
```python
# packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py:52-82
def _eval_per_step_hook(self, ..., active_mask=None):
    for i in range(len(eval_infos)):
        if active_mask is not None and not active_mask[i]:
            continue
        
        if not eval_dones[i][0]:
            self.test_data["system_total_waiting_time"].append(eval_infos[i][0]["system_total_waiting_time"])
```
Metrics tracked: system total waiting time, traffic congestion indicators, queue lengths.

**MAPDNLogger**:
Metrics tracked: voltage control (out-of-control percentage, deviation), line loss, Q loss, controllability ratios, power grid stability.

**Registry Lookup**:
The runner selects the appropriate logger via `LOGGER_REGISTRY[env_name]`:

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

Sources: [/packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py#L20](/packages/HARL/harl/envs/pettingzoo_mw/pettingzoo_mw_logger.py#L20), [/packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py#L16](/packages/HARL/harl/envs/sumo/pettingzoo_sumo_logger.py#L16), [/packages/HARL/harl/envs/__init__.py#L21](/packages/HARL/harl/envs/__init__.py#L21)

### MMARL Summary Integration

MMARL extends HARL's logging with the Summary system for structured reporting. Summary specifications are injected via `env_args` during configuration conversion and instantiated in `BaseLogger.__init__()`:

```python
# packages/HARL/harl/common/base_logger.py:54-61
self._summaries = []
if "_mmarl_summary_specs" in env_args:
    from mmarl.framework.core.env.summaries import SummarySpec
    
    for spec in env_args["_mmarl_summary_specs"]:
        if isinstance(spec, SummarySpec):
            self._summaries.append(spec.build())
```

During evaluation logging, summaries are executed in `eval_log()`:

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

The summary system has access to the logger's complete data via the `self` reference, including:
- `self.test_data`: Environment-specific metrics collected during evaluation
- `self.eval_episode_rewards`: Episode reward history
- `self.eval_infos`: Most recent step info dictionaries

This allows MMARL to inject custom reporting logic (terrain analysis, phase classification, convergence metrics, etc.) without modifying HARL's logger implementations.

Sources: [/packages/HARL/harl/common/base_logger.py#L54](/packages/HARL/harl/common/base_logger.py#L54), [/packages/HARL/harl/common/base_logger.py#L278](/packages/HARL/harl/common/base_logger.py#L278)

### Output Channels

HARL loggers write to multiple output channels:

| Channel | Implementation | Purpose |
|---------|----------------|---------|
| **TensorBoard** | `self.writter.add_scalars()` | Real-time training metrics visualization |
| **Wandb** | `wandb.log()` | Cloud-based experiment tracking |
| **Progress File** | `self.log_file.write()` | CSV format for post-processing |
| **Rich Console** | `rich.console.Console().print()` | Formatted tables in terminal |

The `BaseLogger` provides standard logging methods (`debug()`, `info()`, `warning()`, `error()`) that delegate to `common_logger` for structured logging.

Sources: [/packages/HARL/harl/common/base_logger.py#L274](/packages/HARL/harl/common/base_logger.py#L274)

## Configuration Serialization

HARL's configuration system handles serialization of experiment parameters to `config.json`. MMARL's injected runtime fields are filtered out during serialization:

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

The `convert_json()` function recursively handles non-serializable objects:
- Dataclasses → `asdict(obj)`
- Objects with `__dict__` → dictionary representation
- Everything else → `str(obj)`

This ensures that configuration files are human-readable and reproducible.

Sources: [/packages/HARL/harl/utils/configs_tools.py#L158](/packages/HARL/harl/utils/configs_tools.py#L158)

---

