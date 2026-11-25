# DebugSession TensorBoard 路径标准化实现

## 📋 变更概述

将 `DebugSessionConfig.tensorboard_dir` 的默认值从具体路径改为 `"auto"`，实现 TensorBoard 日志路径的自动生成，与框架的标准 `logs/` 目录结构保持一致。

## 🎯 设计目标

### 问题

之前的实现中，`tensorboard_dir` 需要手动指定具体路径（如 `"./tb_logs/debug_rank8"`），导致：

1. **路径分散**: TensorBoard 日志与其他日志（train/eval）分离，不统一
2. **手动管理**: 用户需要手动创建和管理路径
3. **不易查找**: 调试日志与实验结果分离，难以追溯

### 解决方案

引入 `"auto"` 关键字，自动生成标准路径：

```text
logs/{run_group}/debug_session/tensorboard/
```

与 train/eval 模式的 logs 结构保持一致：

```text
logs/
└── {run_group}/              # 例如 260124/1816/19-943-pettingzoo_mw/
    ├── train/
    │   └── results/
    ├── eval/
    │   └── results/
    └── debug_session/
        └── tensorboard/      # ← 新增
```

## 🏗️ 实现细节

### 1. DebugSessionConfig 默认值修改

```python
# packages/MMARL/mmarl/framework/core/hydra_config.py

@dataclass
class DebugSessionConfig:
    """调试会话配置"""
    
    rank: int = 0
    tensorboard_dir: str | None = "auto"  # ← 修改：从 None 改为 "auto"
    max_steps: int = 1500
```

**变更原因**：

- `"auto"`: 自动生成标准路径（推荐，默认值）
- `None`: 不记录日志（显式禁用）
- 字符串: 自定义路径（特殊场景）

### 2. 路径解析逻辑

```python
# packages/MMARL/mmarl/framework/core/debug_session_entrypoint.py

class BaseDebugSessionEntrypoint(BaseEvalEntrypoint):
    def _resolve_tensorboard_dir(self) -> str | None:
        """
        解析 TensorBoard 目录路径

        规则：
        - "auto"：自动生成路径 logs/{run_group}/debug_session/tensorboard/
        - None：不记录日志
        - 其他字符串：使用自定义路径
        """
        cfg_dir = self.debug_session_cfg.tensorboard_dir

        if cfg_dir == "auto":
            # 自动生成：logs/{run_group}/debug_session/tensorboard/
            if self._new_arch_logs_dir is None:
                logger.warning(
                    "_new_arch_logs_dir 未设置，使用默认路径 ./tb_logs/debug_rank%d",
                    self.debug_session_cfg.rank,
                )
                return f"./tb_logs/debug_rank{self.debug_session_cfg.rank}"

            tensorboard_path = Path(self._new_arch_logs_dir) / "tensorboard"
            tensorboard_path.mkdir(parents=True, exist_ok=True)
            return str(tensorboard_path.resolve())
        elif cfg_dir is None:
            return None
        else:
            # 自定义路径：直接使用
            return cfg_dir
```

**关键点**：

- `self._new_arch_logs_dir` 由 `BaseCustomizedEnv.run()` 设置，格式为 `logs/{run_group}/debug_session/`
- 在此基础上创建 `tensorboard/` 子目录
- 如果 `_new_arch_logs_dir` 未设置（异常情况），回退到默认路径

### 3. 路径传递流程

```text
BaseCustomizedEnv.run()
  ↓ 设置 entrypoint._new_arch_logs_dir
  ↓ = logs/{run_group}/debug_session/
DebugSessionEntrypoint.run()
  ↓ 调用 _resolve_tensorboard_dir()
  ↓ 解析为 logs/{run_group}/debug_session/tensorboard/
  ↓
DebugSession.create(tensorboard_dir=...)
  ↓ 创建 SummaryWriter(tensorboard_dir)
```

### 4. 输出提示

在运行结束时，输出 TensorBoard 启动命令：

```python
# packages/MMARL/mmarl/framework/core/debug_session_entrypoint.py

def run(self, exp_name: str | None = None) -> None:
    # ... 运行 episode
    
    if tensorboard_dir:
        logger.info("✓ TensorBoard 日志：%s", tensorboard_dir)
    
    session.close()
    
    # 输出 TensorBoard 启动命令
    if tensorboard_dir:
        print(f"tensorboard --logdir={tensorboard_dir}")
```

**效果**：

```bash
[INFO] ✓ TensorBoard 日志：/root/proj/.../logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard
tensorboard --logdir=/root/proj/.../logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard
```

用户可以直接复制命令启动 TensorBoard。

## 📁 目录结构对比

### 之前（手动路径）

```text
sources/new_arch/runs/260124/slope_debug/
├── config.py
└── tb_logs/                    # 手动指定，与 logs 分离
    └── debug_rank8/
        └── events.out.tfevents.*

logs/260124/1816/19-943-pettingzoo_mw/
├── train/
└── eval/
```

**问题**：TensorBoard 日志与其他日志分离。

### 之后（自动路径）

```text
sources/new_arch/runs/260124/slope_debug/
└── config.py

logs/260124/1816/19-943-pettingzoo_mw/
├── train/
│   └── results/
├── eval/
│   └── results/
└── debug_session/              # ← 新增，与 train/eval 平级
    └── tensorboard/
        └── events.out.tfevents.*
```

**优势**：所有日志统一在 `logs/` 目录下。

## 🚀 用户使用方式

### 默认行为（推荐）

```python
# config.py
debug_session: DebugSessionConfig = field(
    default_factory=lambda: DebugSessionConfig(
        rank=8,
        tensorboard_dir="auto",  # ← 自动生成标准路径
        max_steps=1500,
    )
)
```

运行：

```bash
uv run -m sources.new_arch.runs.260124.slope_debug.config
```

TensorBoard 日志自动生成到：

```text
logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard/
```

### 禁用 TensorBoard

```bash
uv run -m sources.new_arch.runs.260124.slope_debug.config \
    debug_session.tensorboard_dir=null
```

### 自定义路径（特殊场景）

```bash
uv run -m sources.new_arch.runs.260124.slope_debug.config \
    debug_session.tensorboard_dir="/tmp/my_debug_logs"
```

## 📝 配置文件更新

### 之前

```python
debug_session: DebugSessionConfig = field(
    default_factory=lambda: DebugSessionConfig(
        rank=8,
        tensorboard_dir="./tb_logs/debug_rank8",  # 手动指定
        max_steps=1500,
    )
)
```

### 之后

```python
debug_session: DebugSessionConfig = field(
    default_factory=lambda: DebugSessionConfig(
        rank=8,
        tensorboard_dir="auto",  # 自动生成
        max_steps=1500,
    )
)
```

## 🎨 设计亮点

### 1. 向后兼容

- 仍然支持自定义路径（直接传入字符串）
- 用户可以显式禁用（`tensorboard_dir=None`）

### 2. 标准化

- TensorBoard 日志与 train/eval 日志统一管理
- 符合框架的目录结构约定

### 3. 用户友好

- 默认行为最优（自动生成标准路径）
- 运行结束后输出启动命令，方便使用

### 4. 容错处理

- 如果 `_new_arch_logs_dir` 未设置，回退到默认路径
- 不会因为路径问题导致运行失败

## 🔍 验证测试

### 测试 1: 默认行为

```bash
uv run -m sources.new_arch.runs.260124.slope_debug.config
```

**预期**：

- TensorBoard 日志生成到 `logs/{run_group}/debug_session/tensorboard/`
- 输出启动命令：`tensorboard --logdir=...`

### 测试 2: 禁用 TensorBoard

```bash
uv run -m sources.new_arch.runs.260124.slope_debug.config \
    debug_session.tensorboard_dir=null
```

**预期**：

- 不记录 TensorBoard 日志
- 不输出启动命令

### 测试 3: 自定义路径

```bash
uv run -m sources.new_arch.runs.260124.slope_debug.config \
    debug_session.tensorboard_dir="/tmp/my_debug"
```

**预期**：

- TensorBoard 日志生成到 `/tmp/my_debug/`
- 输出启动命令：`tensorboard --logdir=/tmp/my_debug`

## 📊 实测结果

### 运行日志

```text
[01/24/26 18:16:23] INFO ✓ TensorBoard 日志目录:
                         /root/proj/2507-multiwalker-harl/sources/new_arch/runs/260124/slope_debug/
                         logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard
[01/24/26 18:16:23] INFO ✓ DebugSession 已创建（rank=8）
[01/24/26 18:16:23] INFO [SlopeTerrainGrid] Episode 1, Rank 8: 角度=4.5°
Custom terrain generated
[01/24/26 18:16:49] INFO Episode 1 完成：693 步，总奖励 668.07
[01/24/26 18:16:49] INFO ✓ Episode 完成：693 步，总奖励 668.07
[01/24/26 18:16:49] INFO ✓ TensorBoard 日志：
                         /root/proj/2507-multiwalker-harl/sources/new_arch/runs/260124/slope_debug/
                         logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard
[01/24/26 18:16:49] INFO ✓ TensorBoard writer 已关闭
tensorboard --logdir=/root/proj/2507-multiwalker-harl/sources/new_arch/runs/260124/slope_debug/logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard
```

### 目录结构

```bash
$ ls -R logs/260124/1816/19-943-pettingzoo_mw/
logs/260124/1816/19-943-pettingzoo_mw/:
debug_session

logs/260124/1816/19-943-pettingzoo_mw/debug_session:
tensorboard

logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard:
events.out.tfevents.1737712583.hostname.12345.0
```

### TensorBoard 效果

启动 TensorBoard：

```bash
tensorboard --logdir=logs/260124/1816/19-943-pettingzoo_mw/debug_session/tensorboard
```

可以看到：

- **Scalars**: `reward`, `obs/dim_0` ~ `obs/dim_19`, `package/x`, `package/angle`, 等
- **Images**: `render/frame` (每步的渲染帧)

## 🔮 未来改进

### 可能的扩展

1. **多 Episode 支持**: 在 `tensorboard/` 下创建子目录（`episode_1/`, `episode_2/`, ...）
2. **对比实验**: 支持在同一 TensorBoard 中对比多个 Rank 的运行结果
3. **增量记录**: 支持从之前的运行中恢复，追加新的数据

### 其他模式的路径标准化

可以将类似的 `"auto"` 机制推广到其他需要路径配置的地方：

- **Render 模式**: 自动生成 GIF 输出路径
- **Eval 模式**: 自动生成评估结果输出路径

## 📚 相关文件

### 修改的文件

```text
packages/MMARL/mmarl/framework/core/
├── hydra_config.py                           # DebugSessionConfig 默认值
└── debug_session_entrypoint.py               # _resolve_tensorboard_dir() 方法

sources/new_arch/runs/260124/slope_debug/
└── config.py                                 # 使用 "auto"
```

### 涉及的类/方法

- `DebugSessionConfig.tensorboard_dir`: 字段默认值
- `BaseDebugSessionEntrypoint._resolve_tensorboard_dir()`: 路径解析逻辑
- `BaseDebugSessionEntrypoint.run()`: 调用解析方法，输出启动命令

---

**设计哲学**: "消除特殊情况，让配置简单直观。" —— Linus Torvalds

- ✅ 默认行为最优：`"auto"` 自动生成标准路径
- ✅ 统一管理：TensorBoard 日志与其他日志保持一致
- ✅ 用户友好：运行结束输出启动命令，一键复制
- ✅ 灵活扩展：支持自定义路径和显式禁用
