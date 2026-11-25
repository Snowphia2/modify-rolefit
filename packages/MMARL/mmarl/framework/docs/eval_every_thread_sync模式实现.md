# eval_every_thread_sync 模式实现文档

## 概述

`eval_every_thread_sync` 是 HARL 框架中新增的评估模式，用于解决多线程并行评估时各线程 episode 数量不一致的问题。该模式通过同步分轮运行机制，确保每个线程运行相同数量的 episode。

## 问题背景

### 原有 `eval()` 模式的问题

在原有的 `eval()` 模式中：
- 所有 thread 并行运行
- 累计所有 thread 的 episode 数达到 `eval_episodes` 才停止
- **问题**：如果某个 env 提前 terminate，会被 reset 然后立刻再次启动
- **结果**：不同 thread 运行的 episode 数量可能不一致

例如，假设有 4 个 threads，`eval_episodes=12`：
- Thread 0 可能运行了 4 个 episode
- Thread 1 可能运行了 3 个 episode
- Thread 2 可能运行了 3 个 episode
- Thread 3 可能运行了 2 个 episode

这种不一致性在某些场景下（如需要公平对比、统计分析）是不期望的。

### 现有 `eval_once()` 模式

`eval_once()` 模式解决了部分问题：
- 每个 thread 只执行一个 episode
- 所有 thread 完成第一个 episode 后停止
- **限制**：只能运行一轮，无法运行多轮

## 设计思路

### 核心思想

`eval_every_thread_sync` 模式采用**同步分轮运行**机制：

1. **分轮执行**：将评估过程分为多轮，每轮所有 thread 必须同步完成
2. **等待机制**：如果某个 thread 先完成当前轮，它会"逻辑等待"其他 thread
3. **统一进入下一轮**：只有当所有 thread 都完成当前轮后，才统一进入下一轮
4. **保证一致性**：通过这种机制，保证每个 thread 运行相同数量的 episode

### 工作流程

```
轮次 1: [Thread 0: done(step 50)] 等待 → [Thread 1: done(step 80)] 等待 → 
        [Thread 2: done(step 60)] 等待 → [Thread 3: done(step 100)] ✓
        → 所有 thread 完成，进入轮次 2

轮次 2: [Thread 0: done] 等待 → [Thread 1: done] 等待 → 
        [Thread 2: done] 等待 → [Thread 3: done] ✓
        → 所有 thread 完成，进入轮次 3

轮次 3: [Thread 0: done] 等待 → [Thread 1: done] 等待 → 
        [Thread 2: done] 等待 → [Thread 3: done] ✓
        → 达到目标 episode 数，结束
```

### 配置语义

- `eval_episodes`：表示**每个 thread** 运行的 episode 数
- `n_eval_rollout_threads`：并行线程数
- 总 episode 数 = `eval_episodes × n_eval_rollout_threads`

例如：
- `eval_episodes=3`，`n_eval_rollout_threads=4`
- 每个 thread 运行 3 个 episode
- 总共运行 12 个 episode

## 实现细节

### 1. RunMode 枚举扩展

**文件**：`packages/MMARL/mmarl/framework/core/hydra_config.py`

```python
class RunMode(str, Enum):
    TRAIN = "train"
    EVAL = "eval"
    RENDER = "render"
    EVAL_ONCE = "eval_once"
    EVAL_EVERY = "eval_every"  # 新增
    SWEEP = "sweep"
```

### 2. OnPolicyBaseRunner 实现

**文件**：`packages/HARL/harl/runners/on_policy_base_runner.py`

**核心方法**：`eval_every_thread_sync()`

**关键数据结构**：
- `round_done_flags`: 跟踪当前轮每个 thread 是否已完成
- `episode_counts`: 跟踪每个 thread 已完成的 episode 数

**核心逻辑**：
```python
@torch.no_grad()
def eval_every_thread_sync(self):
    """
    Eval Every Thread Sync 模式：同步分轮运行
    
    所有 thread 同步完成一轮后才进入下一轮，保证每个 thread 运行相同数量的 episode。
    eval_episodes 配置表示【每个thread】运行的episode数。
    """
    n_threads = self.algo_args["eval"]["n_eval_rollout_threads"]
    eval_episodes_per_thread = self.algo_args["eval"]["eval_episodes"]
    
    # 跟踪当前轮每个 thread 是否已完成
    round_done_flags = [False] * n_threads
    # 跟踪每个 thread 已完成的 episode 数
    episode_counts = [0] * n_threads
    
    # ... 初始化代码 ...
    
    while True:
        # ... 执行 action 并 step ...
        
        eval_dones_env = np.all(eval_dones, axis=1)
        
        # 记录当前轮【首次】完成的 thread（忽略等待期间的重复done）
        for eval_i in range(n_threads):
            if eval_dones_env[eval_i] and not round_done_flags[eval_i]:
                round_done_flags[eval_i] = True
        
        # 检查当前轮是否所有 thread 都完成
        if all(round_done_flags):
            # 当前轮结束，批量调用 logger callback
            for eval_i in range(n_threads):
                episode_counts[eval_i] += 1
                self.logger.eval_thread_done(eval_i)
            
            # 检查是否达到目标 episode 数
            if all(count >= eval_episodes_per_thread for count in episode_counts):
                break
            
            # 重置当前轮标志，进入下一轮
            round_done_flags = [False] * n_threads
```

### 3. Entrypoint 层支持

**文件**：`packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py`

```python
def _run_mode(self, mode: Literal["train", "eval", "eval_every", "render"]) -> None:
    # ...
    elif mode == "eval_every":
        if hasattr(self._runner, "eval_every_thread_sync"):
            self._runner.eval_every_thread_sync()
        else:
            self._runner.eval_every_thread_sync(step=0)
        self._log_eval_metrics()
```

**文件**：`packages/MMARL/mmarl/framework/core/runtime/entrypoints/eval.py`

```python
def __init__(
    self,
    experiment: ExperimentConfig,
    checkpoint: CheckpointConfig,
    is_eval_once: bool = False,
    is_eval_every: bool = False,  # 新增
):
    # ...
    self.is_eval_every = is_eval_every
```

### 4. CustomizedEnv 层支持

**文件**：`packages/MMARL/mmarl/framework/core/runtime/customized_env.py`

```python
@dataclass
class EntrypointBundle:
    train: Type["BaseTrainEntrypoint"]
    eval: Type["BaseEvalEntrypoint"]
    render: Type["BaseRenderEntrypoint"]
    sweep: Type["BaseSweepEntrypoint"] | None = None
    eval_once: Type["BaseEvalEntrypoint"] | None = None
    eval_every: Type["BaseEvalEntrypoint"] | None = None  # 新增
```

## 使用方法

### 方法 1：通过 CustomizedEnv.run()

```python
from mmarl.framework.core.configs.hydra_config import RunMode
from your_env.exp_config import YourConfig

cfg = YourConfig()
cfg.mode = RunMode.EVAL_EVERY

YourCustomizedEnv.run(cfg)
```

### 方法 2：通过 Entrypoint

```python
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.configs.configs import ExperimentConfig, CheckpointConfig

experiment = YourConfig().to_experiment()
checkpoint = CheckpointConfig(from_experiment="your_train_exp")

entrypoint = BaseEvalEntrypoint(
    experiment=experiment,
    checkpoint=checkpoint,
    is_eval_every=True  # 启用 eval_every 模式
)
entrypoint.run()
```

### 方法 3：直接调用 Runner 方法

```python
# 在训练循环中
if step % eval_interval == 0:
    runner.eval_every_thread_sync()
```

## 模式对比

| 特性 | `eval()` | `eval_once()` | `eval_every_thread_sync()` |
|------|----------|---------------|----------------------------|
| 运行方式 | 并行，累计计数 | 并行，一轮后停止 | 同步分轮运行 |
| Episode 数 | 累计所有 thread | 每个 thread 1 个 | 每个 thread N 个（可配置） |
| 一致性保证 | ❌ 不一致 | ✅ 一致（但只有1轮） | ✅ 一致（多轮） |
| 配置语义 | `eval_episodes` = 总 episode 数 | 固定 1 轮 | `eval_episodes` = 每个 thread 的 episode 数 |
| 适用场景 | 快速评估 | 单轮评估 | 需要公平对比的多轮评估 |

## 注意事项

### 1. 等待期间的额外数据

当某个 thread 先完成当前轮时，在等待其他 thread 期间：
- Env 会 auto-reset 并可能执行额外的 step
- 这些 step 的数据会被 `eval_per_step` 记录
- **不影响** episode 级别的统计（因为只统计首次 done）

### 2. Metrics 收集

如果使用 `EnhancedEnv` 的 metrics 系统：
- `eval_every` 模式会收集所有轮次的数据
- 如果需要只收集第一轮数据，建议使用 `eval_once` 模式
- 或在 metrics 层面做额外过滤

### 3. 性能考虑

- 同步等待可能导致总运行时间略长（取决于最慢的 thread）
- 但保证了数据的一致性和可比性
- 适合需要公平对比的场景

## 示例场景

### 场景 1：公平对比不同算法

```python
# 需要确保每个算法在相同条件下运行相同数量的 episode
# 使用 eval_every_thread_sync 保证一致性

for algo in [algo1, algo2, algo3]:
    runner = create_runner(algo)
    runner.eval_every_thread_sync()  # 每个 thread 运行 10 个 episode
```

### 场景 2：统计分析

```python
# 需要统计每个 thread 的表现
# 使用 eval_every_thread_sync 确保数据完整性

runner.eval_every_thread_sync()  # 每个 thread 运行 5 个 episode
# 可以分析每个 thread 的 5 个 episode 的表现
```

## 相关文件

### 核心实现
- `packages/HARL/harl/runners/on_policy_base_runner.py` - OnPolicyBaseRunner.eval_every_thread_sync()
- `packages/HARL/harl/runners/off_policy_base_runner.py` - OffPolicyBaseRunner.eval_every_thread_sync()

### 配置与入口
- `packages/MMARL/mmarl/framework/core/hydra_config.py` - RunMode.EVAL_EVERY
- `packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py` - _run_mode() 支持
- `packages/MMARL/mmarl/framework/core/runtime/entrypoints/eval.py` - is_eval_every 参数
- `packages/MMARL/mmarl/framework/core/runtime/customized_env.py` - EntrypointBundle.eval_every

## 未来改进方向

1. **性能优化**：考虑在等待期间暂停已完成 thread 的执行（需要修改 env wrapper）
2. **Metrics 过滤**：提供选项只收集第一轮或最后一轮的数据
3. **可视化**：在 wandb 中显示每轮的同步状态

## 总结

`eval_every_thread_sync` 模式通过同步分轮运行机制，解决了多线程评估时 episode 数量不一致的问题。它保证了每个 thread 运行相同数量的 episode，适合需要公平对比和统计分析的场景。虽然可能略微增加运行时间，但提供了更好的数据一致性和可比性。
