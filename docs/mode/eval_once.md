# Eval Once 模式使用指南

## 📋 概述

`eval_once` 是一个特殊的评估模式，用于解决 `eval` 和 `render` 模式下 `episode_termination` 指标不一致的问题。

### 问题背景

在标准的 `eval` 模式中：

- 使用 `while True` 循环，累计所有 thread 的 episode 数达到 `eval_episodes` 才停止
- 每个 thread 的 episode 结束后会 reset 并继续执行下一个 episode
- 这导致短 episode（如 300 步失败）的 thread 会执行多个 episode，拉低平均值

在 `render` 模式中：

- 使用 `for` 循环遍历固定数量的 episode，每个 episode 完整执行后就结束
- 记录的是每个独立 episode 的真实长度

因此，`eval` 模式下的 `episode_termination` 平均值（~422）与 `render` 模式下的平均值（~1300）存在显著差异。

### 解决方案

`eval_once` 模式的特点：

- **每个 thread 只执行一个 episode**：使用 `thread_done_flags` 跟踪每个 thread 是否已完成第一个 episode
- **等待所有 thread 完成**：当所有 thread 都完成第一个 episode 后才停止
- **环境层面控制**：在 `MMARLEnvInterfaceBaseInterfaceBaseInterfaceWithPluginsBase` 层面自动控制，第一个 episode 结束后停止收集 metrics 数据
- **数据保留**：所有 metrics 默认 `preserve_on_reset=True`，reset 时保留数据，确保第一个 episode 的数据不丢失

## 🚀 使用方法

### 基础用法

```bash
# 使用 eval_once 模式
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=EVAL_ONCE \
    checkpoint.from_experiment=baseline_gamma999

# 命令行覆盖其他参数
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=EVAL_ONCE \
    env_cfg.max_cycles=2000 \
    checkpoint.path=/path/to/models
```

### 与 eval 模式的对比

| 特性 | eval | eval_once |
|------|------|-----------|
| Episode 执行策略 | 累计所有 thread 的 episode 数达到目标值 | 每个 thread 只执行一个 episode |
| 停止条件 | `eval_episode >= eval_episodes` | 所有 thread 都完成第一个 episode |
| Metric 统计 | 统计所有 episode 的数据 | 只统计每个 thread 的第一个 episode |
| Wandb job_type | `eval` | `eval_once` |

## 🏗️ 架构设计

### 核心组件

#### 1. RunMode 枚举

**文件**：`packages/MMARL/mmarl/framework/core/hydra_config.py`

```python
class RunMode(str, Enum):
    TRAIN = "train"
    EVAL = "eval"
    RENDER = "render"
    EVAL_ONCE = "eval_once"  # 新增
    SWEEP = "sweep"
```

#### 2. Runner 层实现

**文件**：

- `packages/HARL/harl/runners/on_policy_base_runner.py`
- `packages/HARL/harl/runners/off_policy_base_runner.py`

**关键方法**：`eval_once()`

```python
@torch.no_grad()
def eval_once(self):
    """
    Eval Once 模式：每个 thread 只执行一个 episode
    
    与 eval() 的区别：
    - eval(): 累计所有 thread 的 episode 数达到 eval_episodes 才停止
    - eval_once(): 每个 thread 完成第一个 episode 后就停止
    """
    # 跟踪每个 thread 是否已完成第一个 episode
    thread_done_flags = [False] * n_eval_rollout_threads
    
    while not all(thread_done_flags):
        # ... step 逻辑 ...
        
        for eval_i in range(n_eval_rollout_threads):
            if eval_dones_env[eval_i] and not thread_done_flags[eval_i]:
                # 第一次完成，标记为 done
                thread_done_flags[eval_i] = True
                self.logger.eval_thread_done(eval_i)
        
        # 所有 thread 都完成第一个 episode 后退出
        if all(thread_done_flags):
            break
```

#### 3. MMARLEnvInterfaceBaseInterfaceBaseInterfaceWithPluginsBase 层控制

**文件**：`packages/MMARL/mmarl/framework/core/env/interface_with_plugins_base.py`

**核心机制**：在环境层面控制 metrics 数据收集，第一个 episode 结束后自动停止收集。

**关键实现**：

```python
class MMARLEnvInterfaceBaseInterfaceBaseInterfaceWithPluginsBase(MMARLEnvInterfaceBaseInterfaceBase):
    def __init__(self, ...):
        # eval_once 模式标志
        self._eval_once_mode: bool = False
        self._first_episode_done: bool = False
    
    def set_eval_once_mode(self, enabled: bool = True) -> None:
        """设置 eval_once 模式"""
        self._eval_once_mode = enabled
        self._first_episode_done = False
    
    def step(self, actions):
        # 只在第一个 episode 时收集 metrics
        if not (self._eval_once_mode and self._first_episode_done):
            for metric in self._metrics:
                metric.step(transition)
        
        # Episode 结束时
        if any(dones):
            # 只在第一个 episode 时调用 on_episode_end
            if not (self._eval_once_mode and self._first_episode_done):
                for metric in self._metrics:
                    metric.on_episode_end(episode_stats)
            
            # 标记第一个 episode 已完成
            if self._eval_once_mode:
                self._first_episode_done = True
```

**设计优势**：

- **统一控制**：所有逻辑集中在 `MMARLEnvInterfaceBaseInterfaceBaseInterfaceWithPluginsBase`，metrics 层无需特殊处理
- **自动生效**：所有 metrics（step-level 和 episode-level）自动支持
- **数据保留**：默认 `preserve_on_reset=True`，reset 时保留数据

#### 4. VecEnv 包装器支持

**文件**：`packages/HARL/harl/envs/env_wrappers.py`

**关键方法**：`set_eval_once_mode()`

```python
class ShareSubprocVecEnv(ShareVecEnv):
    def set_eval_once_mode(self, enabled: bool = True) -> None:
        """设置所有子进程环境的 eval_once 模式"""
        for remote in self.remotes:
            remote.send(("set_eval_once_mode", enabled))
        for remote in self.remotes:
            remote.recv()  # 等待确认

class ShareDummyVecEnv(ShareVecEnv):
    def set_eval_once_mode(self, enabled: bool = True) -> None:
        """设置所有环境的 eval_once 模式"""
        for env in self.envs:
            if hasattr(env, "set_eval_once_mode"):
                env.set_eval_once_mode(enabled)
```

#### 5. Entrypoint 层扩展

**文件**：`packages/MMARL/mmarl/framework/core/runtime/entrypoints/eval.py`

**关键方法**：

- `__init__(experiment, checkpoint, is_eval_once=False)` - 添加 `is_eval_once` 参数
- `_build_runner_with_checkpoint()` - 创建 runner 后自动设置 eval_once 模式
- `_collect_eval_metrics_per_thread()` - 收集每个 thread 的 metrics（已自动只包含第一个 episode）
- `_log_eval_metrics_first_episode_only()` - 只统计第一个 episode 的 metrics
- `_output_eval_metrics_first_episode_only()` - 输出格式与 `eval` 一致

**关键代码**：

```python
def _build_runner_with_checkpoint(self, ...):
    # 实例化 runner
    self._runner = runner_cls(**harl_cfg)
    
    # 如果是 eval_once 模式，设置环境标志
    if self.is_eval_once and hasattr(self._runner, "eval_envs"):
        eval_envs = self._runner.eval_envs
        if hasattr(eval_envs, "set_eval_once_mode"):
            eval_envs.set_eval_once_mode(True)
```

#### 6. CustomizedEnv 集成

**文件**：`packages/MMARL/mmarl/framework/core/runtime/customized_env.py`

**关键修改**：

```python
@dataclass
class EntrypointBundle:
    train: Type["BaseTrainEntrypoint"]
    eval: Type["BaseEvalEntrypoint"]
    render: Type["BaseRenderEntrypoint"]
    sweep: Type["BaseSweepEntrypoint"] | None = None
    eval_once: Type["BaseEvalEntrypoint"] | None = None  # 新增

# 在 run() 方法中处理 eval_once 模式
if mode == "eval_once":
    entrypoints = cls.get_entrypoints()
    if entrypoints.eval_once is not None:
        entrypoint_cls = entrypoints.eval_once
    else:
        entrypoint_cls = entrypoints.eval
        # 使用 inspect 检查是否支持 is_eval_once 参数
        import inspect
        sig = inspect.signature(entrypoint_cls.__init__)
        if "is_eval_once" in sig.parameters:
            entrypoint = entrypoint_cls(experiment, checkpoint, is_eval_once=True)
        else:
            entrypoint = entrypoint_cls(experiment, checkpoint)
            entrypoint.is_eval_once = True
```

#### 7. Hydra 配置支持

**文件**：`packages/MMARL/mmarl/framework/core/hydra_config.py`

```python
def to_experiment(self) -> "ExperimentConfig":
    # eval_once 使用 eval 配置
    if self.mode == RunMode.TRAIN:
        algo_cfg = self.train_algo_cfg
    elif self.mode in [RunMode.EVAL, RunMode.EVAL_ONCE]:
        algo_cfg = self.eval_algo_cfg
    else:
        algo_cfg = self.eval_algo_cfg
```

## 📊 输出格式

`eval_once` 模式的输出格式包含两个表格：

### 1. Per Thread 表格（每个 thread 的详细数据）

```
Eval Once Metrics - Per Thread (First Episode Only)
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━┳━━━━━━━━━┳━━━━━━━━━┓
┃ Metric              ┃ Type ┃       0 ┃       1 ┃       2 ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━╇━━━━━━━━━╇━━━━━━━━━┩
│ delta_angle         │ avg  │    0.11 │    0.11 │    0.10 │
│                     │ cnt  │ 1999.00 │ 1999.00 │  966.00 │
├─────────────────────┼──────┼─────────┼─────────┼─────────┤
│ episode_termination │ cnt  │    1.00 │    1.00 │    1.00 │
│                     │ avg  │ 2000.00 │ 2000.00 │  967.00 │
├─────────────────────┼──────┼─────────┼─────────┼─────────┤
│ package_angle       │ cnt  │ 2000.00 │ 2000.00 │  967.00 │
│                     │ avg  │    1.91 │    1.57 │    2.00 │
└─────────────────────┴──────┴─────────┴─────────┴─────────┘
```

### 2. Average 表格（所有 thread 的平均值）

```
Eval Once Metrics - Average (First Episode Only)
┏━━━━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━┓
┃ Metric              ┃ Type ┃     Value ┃
┡━━━━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━┩
│ episode_termination │ cnt  │    1.0000 │
│                     │ avg  │ 1281.2000 │
└─────────────────────┴──────┴───────────┘
```

**关键特点**：

- 所有 metrics 的 `cnt` 都等于第一个 episode 的步数（或步数-1，如 `delta_angle`）
- `episode_termination.cnt` 始终为 1（每个 thread 只有一个 episode）
- 数据完全来自第一个 episode，不包含后续 episode 的数据

## 🔧 自定义 Entrypoint

如果需要在自定义的 `EvalEntrypoint` 中支持 `eval_once`，需要更新 `__init__` 方法：

```python
class EvalEntrypoint(BaseEvalEntrypoint):
    def __init__(
        self,
        experiment: ExperimentConfig,
        checkpoint: CheckpointConfig,
        is_eval_once: bool = False,  # 添加此参数
    ) -> None:
        # ... 其他初始化逻辑 ...
        super().__init__(experiment, checkpoint, is_eval_once=is_eval_once)
```

如果不更新，框架会自动通过 `inspect.signature` 检查并设置属性，但推荐显式支持。

## 📝 关键代码位置总结

| 组件 | 文件路径 | 关键方法/类 |
|------|---------|------------|
| RunMode 枚举 | `packages/MMARL/mmarl/framework/core/hydra_config.py` | `RunMode.EVAL_ONCE` |
| OnPolicy Runner | `packages/HARL/harl/runners/on_policy_base_runner.py` | `eval_once()` |
| OffPolicy Runner | `packages/HARL/harl/runners/off_policy_base_runner.py` | `eval_once(step)` |
| MMARLEnvInterfaceBaseInterfaceBaseInterfaceWithPluginsBase | `packages/MMARL/mmarl/framework/core/env/interface_with_plugins_base.py` | `set_eval_once_mode()`, `_eval_once_mode` |
| VecEnv 包装器 | `packages/HARL/harl/envs/env_wrappers.py` | `ShareSubprocVecEnv.set_eval_once_mode()`, `ShareDummyVecEnv.set_eval_once_mode()` |
| Entrypoint 基类 | `packages/MMARL/mmarl/framework/core/runtime/entrypoints/eval.py` | `BaseEvalEntrypoint`, `_build_runner_with_checkpoint()` |
| CustomizedEnv | `packages/MMARL/mmarl/framework/core/runtime/customized_env.py` | `EntrypointBundle.eval_once` |
| Metric 基类 | `packages/MMARL/mmarl/framework/core/env/plugins/metrics/base_metric.py` | `preserve_on_reset=True`（默认） |

## 🎯 使用场景

`eval_once` 模式适用于以下场景：

1. **需要与 render 模式一致的指标**：当需要确保评估指标与渲染结果一致时
2. **单次 episode 评估**：只需要评估每个 thread 的第一个 episode 的表现
3. **调试和分析**：当需要分析每个 thread 的独立表现，而不受多次 episode 的影响

## ⚠️ 注意事项

1. **环境层面控制**：eval_once 模式在 `MMARLEnvInterfaceBaseInterfaceBaseInterfaceWithPluginsBase` 层面自动控制，第一个 episode 结束后停止收集 metrics，确保数据只来自第一个 episode
2. **数据保留机制**：所有 metrics 默认 `preserve_on_reset=True`，reset 时保留数据，避免第一个 episode 的数据被清空
3. **性能考虑**：`eval_once` 模式会等待所有 thread 完成，如果某个 thread 的 episode 很长，可能会影响整体执行时间
4. **兼容性**：自定义的 `EvalEntrypoint` 如果不支持 `is_eval_once` 参数，框架会自动处理，但推荐显式支持
5. **Metric 实现**：所有 metrics（step-level 和 episode-level）自动支持 eval_once 模式，无需特殊处理

## 🔗 相关文档

- [MMARL 使用指南](@mmarl-usage) - CustomizedEnv 使用指南
- [MMARL 组件详解](@mmarl-components) - Event/Playbook/Metric 组件详解
- [MMARL 设计模式](@mmarl-patterns) - 好品味 vs 坏品味设计对比
