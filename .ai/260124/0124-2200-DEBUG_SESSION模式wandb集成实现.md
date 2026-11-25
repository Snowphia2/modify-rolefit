# DEBUG_SESSION 模式 wandb 集成实现

## 📋 概述

为 `DEBUG_SESSION` 模式添加 wandb 支持，实现 TensorBoard 日志的自动同步功能。运行 `slope_debug` 配置时，会自动初始化 wandb 并同步 TensorBoard 日志到 wandb 平台。

## 🎯 需求背景

当前 `DEBUG_SESSION` 模式通过 `DebugSession` 类创建 TensorBoard 日志，但缺少 wandb 集成。用户希望在调试会话中也能使用 wandb 进行实验跟踪和可视化。

## 🔍 设计分析

### 关键时序要求

wandb 的 `sync_tensorboard` 功能需要在 `SummaryWriter` 创建之前调用 `wandb.tensorboard.patch()`，否则无法正确同步日志。

```mermaid
sequenceDiagram
    participant E as DebugSessionEntrypoint
    participant W as wandb
    participant S as DebugSession
    participant TB as SummaryWriter
    
    E->>E: _resolve_tensorboard_dir()
    E->>W: wandb.tensorboard.patch(logdir)
    E->>W: wandb.init(sync_tensorboard=True)
    E->>S: DebugSession.create()
    S->>TB: SummaryWriter(logdir)
    Note over TB: 此时 wandb 已 patch TB
    S->>E: session.run_episode()
    E->>W: wandb.finish()
```

### 配置复用设计

- **无需修改 config.py**：`SlopeTerrainRunConfig` 已包含 `wandb` 字段（默认 `enabled=True`）
- **配置继承**：通过 `self.experiment.wandb` 获取配置，与现有 train/eval 模式保持一致
- **命令行覆盖**：支持通过 Hydra 命令行参数覆盖 wandb 配置

### 与现有模式的一致性

参考 `BaseEntrypoint._init_wandb_before_runner()` 的实现模式：

1. **时序控制**：在 Runner（即 SummaryWriter）创建之前初始化 wandb
2. **配置生成**：复用父类的 `_generate_run_group()` 和 `_generate_run_name()` 方法
3. **标签管理**：自动添加环境、算法、模式相关标签
4. **资源清理**：在流程结束时调用 `wandb.finish()`

## 🛠️ 实现细节

### 1. 新增方法：`_init_wandb_for_debug_session()`

**位置**：`packages/MMARL/mmarl/framework/core/debug_session_entrypoint.py`

**职责**：
- 检查 wandb 是否启用
- 在 SummaryWriter 创建前调用 `wandb.tensorboard.patch()`
- 初始化 wandb，传入项目配置、group、name、tags
- 添加 debug_session 和 rank 相关标签

**关键实现**：

```python
def _init_wandb_for_debug_session(self, tensorboard_dir: str | None) -> None:
    """在 DebugSession 创建之前初始化 wandb"""
    if self.experiment.wandb is None or not self.experiment.wandb.enabled:
        return
    
    import wandb
    wandb_cfg = self.experiment.wandb
    
    # 关键：在 SummaryWriter 创建前 patch
    if wandb_cfg.sync_tensorboard and tensorboard_dir:
        wandb.tensorboard.patch(root_logdir=tensorboard_dir)
    
    # 生成 run_group 和 run_name（复用父类方法）
    run_group = wandb_cfg.group if wandb_cfg.group != "default" else \
                 self._generate_run_group("debug_session")
    run_name = wandb_cfg.name if wandb_cfg.name else \
               self._generate_run_name(f"debug_rank{self.debug_session_cfg.rank}")
    
    # 准备 tags（包含 debug_session 和 rank 信息）
    tags = [*wandb_cfg.tags, self.experiment.env_id.harl_name,
            self.experiment.algo_id.harl_name, "debug_session",
            f"rank_{self.debug_session_cfg.rank}"]
    
    # 初始化 wandb
    wandb.init(
        project=wandb_cfg.project,
        config={"rank": self.debug_session_cfg.rank, ...},
        sync_tensorboard=wandb_cfg.sync_tensorboard,
        group=run_group,
        job_type="debug_session",
        name=run_name,
        tags=tags,
    )
```

### 2. 修改 `run()` 方法流程

**修改点**：

1. **步骤 3.5**：在解析 TensorBoard 路径之后、创建 DebugSession 之前，调用 `_init_wandb_for_debug_session()`
2. **步骤 7.5**：在清理资源之后，调用 `wandb.finish()`

**流程对比**：

```python
# 修改前
def run(self):
    # 1. 解析 checkpoint
    # 2. 设置 results 目录
    # 3. 解析 TensorBoard 路径
    # 4. 创建 DebugSession  ← SummaryWriter 在这里创建
    # 5. 运行 episode
    # 6. 输出结果
    # 7. 清理资源
    # 8. 输出 TensorBoard 命令

# 修改后
def run(self):
    # 1. 解析 checkpoint
    # 2. 设置 results 目录
    # 3. 解析 TensorBoard 路径
    # 3.5. 初始化 wandb ← 新增：在 DebugSession 创建前
    # 4. 创建 DebugSession  ← SummaryWriter 在这里创建（已 patch）
    # 5. 运行 episode
    # 6. 输出结果
    # 7. 清理资源
    # 7.5. 完成 wandb ← 新增：清理 wandb 资源
    # 8. 输出 TensorBoard 命令
```

## 📊 设计模式

### 1. 时序控制模式

**问题**：wandb 的 tensorboard 同步需要在 SummaryWriter 创建之前完成 patch。

**解决方案**：在 `run()` 方法中明确控制初始化顺序，确保 `wandb.tensorboard.patch()` 在 `DebugSession.create()` 之前调用。

**设计原则**：
- **显式优于隐式**：通过方法调用顺序明确表达依赖关系
- **单一职责**：`_init_wandb_for_debug_session()` 只负责 wandb 初始化

### 2. 配置复用模式

**问题**：避免在 config.py 中重复配置 wandb。

**解决方案**：复用 `ExperimentConfig.wandb` 配置，与 train/eval 模式保持一致。

**设计原则**：
- **DRY 原则**：不重复定义配置
- **一致性**：所有模式使用相同的 wandb 配置结构

### 3. 方法复用模式

**问题**：避免重复实现 run_group 和 run_name 生成逻辑。

**解决方案**：复用父类 `BaseEvalEntrypoint` 的 `_generate_run_group()` 和 `_generate_run_name()` 方法。

**设计原则**：
- **继承复用**：通过继承获得父类能力
- **可扩展性**：子类可以覆写方法实现自定义逻辑

### 4. 资源管理模式

**问题**：确保 wandb 资源正确清理。

**解决方案**：在 `run()` 方法结束时调用 `wandb.finish()`，并使用条件检查确保只在已初始化时调用。

**设计原则**：
- **RAII 模式**：资源获取即初始化，结束时清理
- **防御性编程**：检查条件后再执行清理操作

## 🎨 代码风格

### 注释风格

使用 ASC2 风格的分块注释，与框架其他部分保持一致：

```python
# ════════════════════════════════════════════════════════════════
# 关键：在 SummaryWriter 创建前 patch tensorboard
# ════════════════════════════════════════════════════════════════
```

### 日志风格

使用统一的日志格式，包含关键步骤的确认信息：

```python
logger.info("✓ wandb.tensorboard.patch() 已调用: %s", tensorboard_dir)
logger.info("✓ wandb 已初始化: project=%s, group=%s, name=%s", ...)
logger.info("✓ wandb 已完成")
```

## ✅ 验证要点

### 1. 时序验证

- ✅ `wandb.tensorboard.patch()` 在 `DebugSession.create()` 之前调用
- ✅ `wandb.init()` 在 `SummaryWriter` 创建之前调用
- ✅ `wandb.finish()` 在 `session.close()` 之后调用

### 2. 配置验证

- ✅ 复用 `self.experiment.wandb` 配置
- ✅ 支持 `wandb.enabled=False` 禁用
- ✅ 支持命令行参数覆盖（`wandb.project=xxx`）

### 3. 功能验证

- ✅ TensorBoard 日志正确同步到 wandb
- ✅ wandb run 包含正确的 tags（debug_session, rank_X）
- ✅ wandb config 包含 rank 和 max_steps 信息

## 📝 使用示例

### 基础使用

```bash
# 自动初始化 wandb 并同步 tensorboard
uv run -m sources.new_arch.runs.260124.slope_debug.config
```

### 命令行覆盖

```bash
# 禁用 wandb
uv run -m sources.new_arch.runs.260124.slope_debug.config wandb.enabled=False

# 修改项目名称
uv run -m sources.new_arch.runs.260124.slope_debug.config wandb.project=my_debug_project

# 修改 group
uv run -m sources.new_arch.runs.260124.slope_debug.config wandb.group=debug_experiments

# 禁用 tensorboard 同步（但仍初始化 wandb）
uv run -m sources.new_arch.runs.260124.slope_debug.config wandb.sync_tensorboard=False
```

## 🔄 与现有模式的对比

| 特性 | Train/Eval 模式 | DebugSession 模式 |
|------|----------------|-------------------|
| wandb 初始化时机 | Runner 创建前 | DebugSession 创建前 |
| 初始化方法 | `_init_wandb_before_runner()` | `_init_wandb_for_debug_session()` |
| job_type | "train"/"eval" | "debug_session" |
| 特殊标签 | 无 | "debug_session", "rank_X" |
| config 内容 | 完整算法/环境配置 | rank, max_steps, env_id, algo_id |

## 🎯 设计亮点

1. **时序控制**：明确的方法调用顺序，确保 wandb patch 在 SummaryWriter 创建之前
2. **配置复用**：无需修改 config.py，自动使用现有 wandb 配置
3. **方法复用**：复用父类的 run_group 和 run_name 生成逻辑
4. **资源管理**：在流程结束时正确清理 wandb 资源
5. **一致性**：与 train/eval 模式的实现风格保持一致

## 📚 相关文件

- **实现文件**：`packages/MMARL/mmarl/framework/core/debug_session_entrypoint.py`
- **参考实现**：`packages/MMARL/mmarl/framework/core/entrypoint_base.py`（`_init_wandb_before_runner()`）
- **配置示例**：`packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_slope_terrain/exp_config.py`
- **运行配置**：`sources/new_arch/runs/260124/slope_debug/config.py`

## 🚀 后续优化建议

1. **指标定义**：可以考虑添加 debug_session 特定的 wandb 指标定义（当前未实现，因为 DebugSession 不涉及训练指标）
2. **错误处理**：可以添加 wandb 初始化失败的错误处理（当前依赖 wandb 库自身的错误处理）
3. **日志增强**：可以添加 wandb run URL 的输出（需要 wandb 初始化后获取）

## ✨ 总结

本次实现为 `DEBUG_SESSION` 模式添加了完整的 wandb 支持，实现了 TensorBoard 日志的自动同步功能。实现遵循了框架的设计原则，与现有模式保持一致，无需修改配置文件即可使用。
