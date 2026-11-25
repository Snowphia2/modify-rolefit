# 负载变化事件重构执行总结

## 📅 执行时间
2026-01-09 16:57

## 🎯 任务描述
将原有的负载变化事件从**乘法**改为**加法**，或者创建两个独立的 event 类来分别支持加法和乘法操作。

## 🔍 技术调研

### 原有实现
- 文件：`load_change_event.py:61`
- 操作：使用乘法 `root_env.powergrid.load["q_mvar"] * p.multiplier`
- 参数：`LoadChangeParams` 包含 `multiplier` 字段
- 注册键：`mapdn.load_change`

### 设计方案对比

#### ❌ 方案 A：修改现有类（坏品味）
```python
# 引入 if/else 判断，违反好品味原则
if p.mode == "add":
    root_env.powergrid.load["q_mvar"] += p.value
else:
    root_env.powergrid.load["q_mvar"] *= p.value
```

#### ✅ 方案 B：创建两个独立类（好品味）
```python
# LoadAddEvent
root_env.powergrid.load["q_mvar"] += p.add_value

# LoadMultiplyEvent  
root_env.powergrid.load["q_mvar"] *= p.multiplier
```

**选择理由**：
- 符合好品味原则：消除特殊情况，每个类职责单一
- 符合开闭原则：通过扩展而非修改
- 符合单一职责原则：每个 Event 只做一件事
- 类型安全：`add_value` vs `multiplier` 字段语义清晰

## 📦 实现细节

### 1. 新增文件

#### load_add_event.py
```python
class LoadAddEvent(MapdnBaseEvent):
    """负载加法事件"""
    def after_step(
        self,
        env: "MMARLMapdnEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        if current_step == p.trigger_step:
            root_env.powergrid.load["q_mvar"] += p.add_value
```

#### load_multiply_event.py
```python
class LoadMultiplyEvent(MapdnBaseEvent):
    """负载乘法事件"""
    def after_step(
        self,
        env: "MMARLMapdnEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        if current_step == p.trigger_step:
            root_env.powergrid.load["q_mvar"] *= p.multiplier
```

### 2. 修改文件

#### params.py
```python
@dataclass
class LoadAddParams(BaseEventParams):
    trigger_step: int  # 触发步数
    add_value: float  # 负载增加值

@dataclass
class LoadMultiplyParams(BaseEventParams):
    trigger_step: int  # 触发步数
    multiplier: float  # 负载变化倍数

@dataclass
class LoadChangeParams(BaseEventParams):
    """负载变化事件参数（已废弃）"""
    def __post_init__(self):
        warnings.warn(
            "LoadChangeParams 已废弃，请使用 LoadAddParams 或 LoadMultiplyParams 替代",
            DeprecationWarning,
            stacklevel=2,
        )
```

#### load_change_event.py
```python
class LoadChangeEvent(MapdnBaseEvent):
    """负载变化事件（已废弃）"""
    def __init__(self, params: LoadChangeParams | None = None) -> None:
        warnings.warn(
            "LoadChangeEvent 已废弃，请使用 LoadAddEvent 或 LoadMultiplyEvent 替代",
            DeprecationWarning,
            stacklevel=2,
        )
        super().__init__(params)
```

#### __init__.py
```python
# 注册新的 Event 类
EVENT_REGISTRY["mapdn.load_add"] = LoadAddEvent
EVENT_REGISTRY["mapdn.load_multiply"] = LoadMultiplyEvent
EVENT_REGISTRY["mapdn.load_change"] = LoadChangeEvent  # 保持向后兼容
```

## 📁 文件变化

| 文件路径 | 操作 | 内容 |
|---------|------|------|
| `load_add_event.py` | 新增 | 负载加法事件类 |
| `load_multiply_event.py` | 新增 | 负载乘法事件类 |
| `params.py` | 修改 | 新增 LoadAddParams 和 LoadMultiplyParams，标记 LoadChangeParams 为 deprecated |
| `load_change_event.py` | 修改 | 标记为 deprecated，使用时发出警告 |
| `__init__.py` | 修改 | 注册新的 Event 类 |

## 🎯 使用方式

### 代码中使用
```python
# 加法事件
from mmarl.framework.envs.mapdn.mmarl.events import LoadAddEvent, LoadAddParams

add_event = LoadAddEvent(params=LoadAddParams(trigger_step=100, add_value=5.0))

# 乘法事件
from mmarl.framework.envs.mapdn.mmarl.events import LoadMultiplyEvent, LoadMultiplyParams

multiply_event = LoadMultiplyEvent(params=LoadMultiplyParams(trigger_step=100, multiplier=1.5))
```

### Hydra 配置中使用
```yaml
# 加法事件配置
events:
  - name: load_add_test
    impl_id: mapdn.load_add
    params:
      trigger_step: 100
      add_value: 5.0

# 乘法事件配置
events:
  - name: load_multiply_test
    impl_id: mapdn.load_multiply
    params:
      trigger_step: 100
      multiplier: 1.5
```

## 🎨 设计亮点

1. **消除特殊情况**：没有 if/else 判断，每个类职责单一
2. **符合开闭原则**：通过扩展而非修改现有代码
3. **类型安全**：字段名称 `add_value` 和 `multiplier` 语义清晰
4. **向后兼容**：旧的 `LoadChangeEvent` 仍可用，但会发出废弃警告
5. **职责分离**：加法和乘法操作分别由独立的类实现

## 🏁 执行结果

✅ 完成了负载变化事件的重构
✅ 创建了两个独立的 Event 类：LoadAddEvent 和 LoadMultiplyEvent
✅ 保持了向后兼容性
✅ 符合好品味原则
✅ 代码提交成功

## 📝 提交信息
```
refactor(events): 拆分负载变化事件为加法和乘法两个独立类

- 新增 LoadAddEvent 和 LoadMultiplyEvent，分别支持加法和乘法操作
- 新增 LoadAddParams 和 LoadMultiplyParams 参数类
- LoadChangeEvent 和 LoadChangeParams 标记为 deprecated（向后兼容）
- 符合好品味原则：消除特殊情况，每个类职责单一
- 符合开闭原则：通过扩展而非修改

注册键映射：
- mapdn.load_add: LoadAddEvent（加法）
- mapdn.load_multiply: LoadMultiplyEvent（乘法）
- mapdn.load_change: LoadChangeEvent（已废弃）
```
