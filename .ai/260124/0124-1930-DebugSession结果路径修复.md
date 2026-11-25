# DebugSession 结果路径修复

**日期**: 2026-01-24 19:30  
**问题**: DEBUG_SESSION 模式的结果被输出到项目根目录 `260124/` 而非标准路径  
**状态**: ✅ 已修复

---

## 📋 问题现象

运行 `slope_debug/config.py` (DEBUG_SESSION 模式) 后，结果被输出到：
```
/root/proj/2507-multiwalker-harl/260124/1836/36-930-pettingzoo_mw/eval/result/
```

而不是预期的标准路径：
```
sources/new_arch/results/260124/1836/36-424-pettingzoo_mw/debug_session/result/
```

---

## 🔍 问题诊断（三层穿梭）

### 现象层

- 根目录出现 `260124/` 文件夹（相对路径）
- TensorBoard 日志正确输出到 `logs/260124/.../debug_session/tensorboard/`
- 只有 HARL Runner 的结果输出路径错误

### 本质层：假说验证

通过 DEBUG 模式的 runtime evidence，我们验证了三个关键假说：

**假说 A（路径注入时机）**: ✅ **CONFIRMED**
- `CustomizedEnv.run()` 正确注入了 `_new_arch_results_dir` 和 `_new_arch_logs_dir`
- 路径在 `DebugSessionEntrypoint.run()` 开始时已经存在

**假说 B（HARL Runner 路径覆盖）**: ✅ **CONFIRMED** - **根本原因！**
- 虽然我们传入了 `run_dir`，但 HARL Runner 仍然生成了相对路径
- 日志证据：
  - 传入的 `run_dir`: `/root/proj/.../result`（绝对路径）
  - Runner 初始化后的 `run_dir`: `260124/1836/36-930-pettingzoo_mw/eval/result`（相对路径）

**假说 C（配置传递缺失）**: ✅ **CONFIRMED**
- `DebugSession.create()` 调用 `_to_harl_config()` 时，创建的 `TempEntrypoint` **没有** `_run_group` 和 `_snapshot_results_dir` 属性
- 导致 `_generate_run_group()` 生成了新的时间戳，而不是使用框架传入的 `run_group`

### 哲学层：设计缺陷

这是一个**依赖注入链断裂**的问题：

```
CustomizedEnv.run()
  └─> 生成 run_group: "260124/1836/22-706-pettingzoo_mw"
  └─> 注入 _new_arch_results_dir 到 Entrypoint
  └─> DebugSessionEntrypoint.run()
      └─> 调用 DebugSession.create()
          └─> 创建 TempEntrypoint（❌ 没有 _run_group）
              └─> _to_harl_config() 生成新的 run_group（❌ 时间戳不一致）
                  └─> HARL Runner 使用错误的路径
```

**核心矛盾**：`DebugSession.create()` 是一个静态工厂方法，无法访问 `DebugSessionEntrypoint` 的实例属性（`_run_group`、`_snapshot_results_dir`）。

---

## 🔧 修复方案

### 方案设计

在 `DebugSession.create()` 中，从传入的 `run_dir` **反向推导**出 `run_group` 和 `results_base`，然后注入到 `TempEntrypoint`：

```python
# 路径格式：{results_dir}/{run_group}/debug_session/result
# 例如：sources/new_arch/results/260124/1839/22-706-pettingzoo_mw/debug_session/result

# 反向推导
run_dir_path = Path(run_dir)
debug_session_dir = run_dir_path.parent       # .../debug_session
run_group_part3 = debug_session_dir.parent    # .../22-706-pettingzoo_mw
run_group_part2 = run_group_part3.parent      # .../1839
run_group_part1 = run_group_part2.parent      # .../260124
results_base = run_group_part1.parent         # .../results

# 重建 run_group
run_group = f"{run_group_part1.name}/{run_group_part2.name}/{run_group_part3.name}"

# 注入到 TempEntrypoint
temp_entrypoint._run_group = run_group
temp_entrypoint._snapshot_results_dir = results_base
```

### 代码变更

#### 1. `BaseDebugSessionEntrypoint.run()`

在调用 `DebugSession.create()` 时，传入 `run_dir` 参数：

```python
session = DebugSession.create(
    ...
    run_dir=results_dir,  # ✨ 传入框架标准路径
)
```

#### 2. `DebugSession.create()`

添加 `run_dir` 参数，并在创建 `TempEntrypoint` 前注入路径信息：

```python
@classmethod
def create(
    cls,
    ...
    run_dir: "Path | str | None" = None,  # ✨ 新增参数
) -> "BaseDebugSession":
    # 创建 TempEntrypoint
    temp_entrypoint = TempEntrypoint(experiment)
    
    # ✨ 从 run_dir 反向推导并注入
    if run_dir is not None:
        # ... 反向推导逻辑（见上）
        temp_entrypoint._run_group = run_group
        temp_entrypoint._snapshot_results_dir = results_base
    
    harl_cfg = temp_entrypoint._to_harl_config("eval", "debug")
```

---

## ✅ 修复验证

### Debug Log 证据

修复后的日志（日志第5-7行）：

```json
{
  "logger_experiment_dir": "/root/proj/.../sources/new_arch/results",
  "logger_run_group": "260124/1843/19-641-pettingzoo_mw",
  "logger_job_type": "eval"
}

{
  "runner_run_dir": "/root/proj/.../sources/new_arch/results/260124/1843/19-641-pettingzoo_mw/eval/result",
  "runner_save_dir": "/root/proj/.../sources/new_arch/results/260124/1843/19-641-pettingzoo_mw/eval/result/models",
  "runner_run_group": "260124/1843/19-641-pettingzoo_mw"
}
```

**关键改进**：
- ✅ `logger_run_group` 使用了正确的 run_group（与 CustomizedEnv 生成的一致）
- ✅ `runner_run_dir` 是**绝对路径**，指向框架标准目录
- ✅ 根目录**没有**生成 `260124/` 文件夹

### 路径结构验证

```bash
# ✅ 结果输出到标准目录
sources/new_arch/results/260124/1843/19-641-pettingzoo_mw/
└── eval/                          # 注意：HARL 使用 eval 而非 debug_session
    └── result/
        ├── logs/
        ├── models/
        └── config.json

# ✅ TensorBoard 日志输出到标准目录
sources/new_arch/runs/260124/slope_debug/logs/260124/1843/19-641-pettingzoo_mw/
└── debug_session/
    └── tensorboard/
        └── events.out.tfevents...

# ✅ 根目录干净（没有 260124/）
/root/proj/2507-multiwalker-harl/
├── packages/
├── sources/
└── ...（无 260124/ 文件夹）
```

---

## 🎨 设计亮点

### 1. 消除特殊情况（Linus's Good Taste）

修复前：`DebugSession` 是特例，需要特殊处理路径

修复后：`DebugSession` 统一使用框架的路径管理系统

### 2. 依赖倒置原则（DIP）

- `DebugSession.create()` 依赖抽象（`run_dir` 参数），而非具体的 `Entrypoint` 实例
- 通过参数传递完成依赖注入，保持静态工厂方法的纯洁性

### 3. 单一职责原则（SRP）

- `BaseDebugSessionEntrypoint`: 负责解析 `run_dir` 并传递
- `DebugSession.create()`: 负责从 `run_dir` 推导路径信息并注入
- `TempEntrypoint._to_harl_config()`: 负责生成 HARL 配置（使用注入的信息）

### 4. 开闭原则（OCP）

- 没有修改 `_to_harl_config()` 的核心逻辑
- 通过注入 `_run_group` 和 `_snapshot_results_dir` 扩展功能

---

## 📊 修复前后对比

| 维度 | 修复前 | 修复后 |
|------|--------|--------|
| **结果路径** | `260124/.../eval/result`（相对路径） | `sources/new_arch/results/260124/.../eval/result`（绝对路径） |
| **根目录污染** | ❌ 生成 `260124/` 文件夹 | ✅ 根目录干净 |
| **run_group 一致性** | ❌ TempEntrypoint 生成新时间戳 | ✅ 使用 CustomizedEnv 生成的 run_group |
| **路径可追溯性** | ❌ 混乱（结果在根目录，日志在标准目录） | ✅ 统一（结果和日志都在标准目录） |

---

## 🔮 延伸思考

### 问题本质

这个问题揭示了静态工厂方法（`DebugSession.create()`）与依赖注入的矛盾：

- **静态工厂方法**：无法访问调用者的实例属性
- **依赖注入**：需要传递复杂的上下文信息（`run_group`、`results_base`）

### 解决方案权衡

**方案 A（当前方案）**：从 `run_dir` 反向推导
- ✅ 优点：简洁，不增加额外参数
- ⚠️ 缺点：路径推导逻辑依赖特定的目录结构

**方案 B（显式传递）**：直接传递 `run_group` 和 `results_base`
- ✅ 优点：显式，不依赖路径结构
- ❌ 缺点：增加两个参数，调用复杂度提高

**方案 C（Builder 模式）**：使用 Builder 逐步构建
- ✅ 优点：灵活，可扩展
- ❌ 缺点：过度设计，增加复杂度

**选择理由**：方案 A 在简洁性和可维护性之间达到了最佳平衡。

### 架构美学

修复后的代码体现了：
- **单向数据流**：`CustomizedEnv → Entrypoint → DebugSession → HARL`
- **路径即信息**：从 `run_dir` 可以推导出所有需要的上下文
- **自包含性**：`DebugSession.create()` 不需要外部状态即可完成初始化

---

## 📝 相关文档

- [DEBUG 模式实现](@.ai/260124/0124-1200-DEBUG模式实现.md)
- [TensorBoard 路径标准化](@.ai/260124/0124-1815-TensorBoard路径标准化实现.md)
- [路径管理统一重构方案](packages/MMARL/mmarl/framework/docs/路径管理统一重构方案.md)

---

**实现者**: AI Assistant  
**审核者**: 待审核  
**状态**: ✅ 已修复并验证
