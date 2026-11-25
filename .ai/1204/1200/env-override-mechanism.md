# env_override 机制设计文档

> **创建时间**: 2025-12-04  
> **状态**: 已实现  
> **位置**:
>
> - HARL 层: `packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py`
> - MMARL 层: `packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py`
> - 示例: `sources/demo_experiment/experiments/basin_of_attraction/overrides/custom_interface.py`

---

## 一、概述

### 1.1 背景

在开发新型算法时，经常需要同时修改环境的细节和算法的细节，这就要求对 `root_env` 进行调整。然而，原有的框架 override 机制只覆盖到 Interface 层，无法直接覆盖 `root_env` 的创建逻辑。

`env_override` 机制允许实验目录通过 Override Interface 注入自定义 `root_env` 类，实现完全的环境定制能力，而无需修改框架底层代码。

### 1.2 核心能力

- **自定义 root_env**: 通过 `custom.env_override` 参数注入自定义环境类
- **优先级控制**: `env_override` 优先级最高，跳过所有 scenario 判断
- **向后兼容**: 不影响现有代码，完全可选
- **类型安全**: 只支持传入类（Type），由框架统一实例化

### 1.3 设计哲学

**消除特殊情况，让自定义环境自然融入框架**：

- ✅ 通过 `custom.env_override` 参数注入，无需修改底层代码
- ✅ 优先级清晰：`env_override > scenario > disturbs`
- ✅ 符合开闭原则：通过继承扩展，而非修改底层代码
- ✅ 最小侵入：只在 HARL 层添加约 5 行代码

---

## 二、架构设计

### 2.1 架构图

```
┌─────────────────────────────────────────────────────────────────┐
│  HARL 层：raw_env 支持 env_override 参数                         │
│                                                                  │
│  if custom.get("env_override"):                                 │
│      self.env = env_override(*args, **kwargs)  ← 使用传入的类    │
│  elif scenario == "default":                                    │
│      self.env = _env_custom(...)                                │
│  ...                                                            │
└─────────────────────────────────────────────────────────────────┘
                              ↑
                              │ 通过 custom 参数传入
                              │
┌─────────────────────────────────────────────────────────────────┐
│  MMARL 层：Override Interface._create_environments()            │
│                                                                  │
│  args["custom"]["env_override"] = MyCustomRootEnv  ← 注入       │
│  base_env, raw_env = env_with_raw(**args)                       │
└─────────────────────────────────────────────────────────────────┘
                              ↑
                              │
┌─────────────────────────────────────────────────────────────────┐
│  Experiment 目录：定义自定义 root_env                            │
│                                                                  │
│  class MyCustomRootEnv(MultiWalkerEnv):                         │
│      # 修改环境细节                                              │
└─────────────────────────────────────────────────────────────────┘
```

### 2.2 数据流

```
1. Experiment 目录定义自定义 root_env 类
   ↓
2. Override Interface 重写 _create_environments()
   ↓
3. 在 args["custom"]["env_override"] 中注入自定义类
   ↓
4. 调用 _create_environments_with_args(args)
   ↓
5. env_with_raw(**args) 传递到 HARL 层
   ↓
6. raw_env.__init__() 检测到 env_override，使用自定义类实例化
   ↓
7. 返回自定义的 root_env 实例
```

### 2.3 优先级规则

环境类选择的优先级（从高到低）：

1. **env_override** (最高优先级)
   - 如果 `custom.env_override` 存在，直接使用，跳过所有后续判断

2. **scenario**
   - `scenario == "default"` → `_env_custom`
   - `scenario == "move"` → `_env_move`
   - `talk == True` → `_env_talk`

3. **disturbs** (最低优先级)
   - `disturbs["friction"]["obs_enabled"]` → `_env_fric` 或 `_env_fric_stable`
   - `disturbs["motor"]["obs_enabled"]` → `_env_motor`
   - `disturbs["package_mass"]["obs_enabled"]` → `_env_package_mass`
   - 否则 → `_env_stable` 或 `_env_custom`

---

## 三、实现细节

### 3.1 HARL 层实现

**文件**: `packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py`

**修改位置**: `raw_env.__init__()` 方法

**关键代码**:

```python
# 在 custom_parameters 提取后，scenario 选择前添加：
env_override_cls = custom_parameters.get("env_override", None)

if env_override_cls is not None:
    # 使用外部传入的 env 类，跳过所有 scenario 判断
    self.env = env_override_cls(*args, **kwargs)
elif self.scenario == "default":
    # ... 原有逻辑不变 ...
```

**设计说明**:

- `env_override` 优先级最高，如果提供则直接使用，跳过所有 scenario 判断
- 只支持传入类（Type），由 `raw_env` 内部统一实例化
- 保持向后兼容，不影响现有代码

### 3.2 MMARL Interface 层实现

**文件**: `packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py`

**新增方法**: `_create_environments_with_args()`

**关键代码**:

```python
def _create_environments_with_args(
    self, args: dict[str, Any]
) -> tuple[
    aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
    _env_custom,
]:
    """
    从 args 创建环境（供子类复用）
    
    子类可以重写 _create_environments，然后调用此方法复用封装逻辑。
    例如：可以在调用此方法前修改 args，注入 custom.env_override 等参数。
    
    :param args: 环境参数字典（已包含 custom.env_override 等）
    :return: (library_env, root_env) 元组
    """
    base_env, raw_env = env_with_raw(**args)
    root_env: _env_custom = raw_env.env  # type: ignore[assignment]
    library_env = cast(
        aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
        ss.pad_action_space_v0(
            ss.pad_observations_v0(
                aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType](
                    base_env
                )
            )
        ),
    )
    return library_env, root_env
```

**重构后的 `_create_environments`**:

```python
def _create_environments(self, cfg: "MultiWalkerEnvConfig"):
    args = cfg.to_harl_env_args()
    return self._create_environments_with_args(args)
```

**设计说明**:

- 提取公共逻辑到 `_create_environments_with_args`，方便子类复用
- 子类可以重写 `_create_environments`，然后调用此方法复用封装逻辑
- 支持在调用前修改 `args`，注入 `custom.env_override` 等参数

---

## 四、使用示例

### 4.1 基本使用流程

#### Step 1: 定义自定义 root_env 类

```python
# my_experiment/overrides/custom_env.py
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import MultiWalkerEnv

class MyCustomRootEnv(MultiWalkerEnv):
    """自定义 root_env，修改环境细节"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 自定义初始化逻辑
        self.custom_setting = "custom_value"
    
    def reset(self):
        # 自定义 reset 逻辑
        result = super().reset()
        # 额外的处理
        return result
```

#### Step 2: 创建 Override Interface

```python
# my_experiment/overrides/custom_interface.py
from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .custom_env import MyCustomRootEnv
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig

@override_candidate(MultiWalkerEnvInterface)
class MyCustomInterface(MultiWalkerEnvInterface):
    """自定义 Interface，注入自定义 root_env"""
    
    def _create_environments(self, cfg: "MultiWalkerEnvConfig") -> tuple[Any, Any]:
        args = cfg.to_harl_env_args()
        
        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MyCustomRootEnv
        
        # 复用父类的封装逻辑
        return self._create_environments_with_args(args)
```

#### Step 3: 注册 Override

```python
# my_experiment/overrides/__init__.py
from mmarl.framework.core.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .custom_interface import MyCustomInterface

class ExperimentOverrideConfig(OverrideConfig):
    """实验 Override 配置"""
    
    def configure(self) -> None:
        """注册 override"""
        self.register(MultiWalkerEnvInterface, MyCustomInterface)
```

### 4.2 完整示例：吸引域测试

**文件**: `sources/demo_experiment/experiments/basin_of_attraction/overrides/custom_interface.py`

```python
@override_candidate(MultiWalkerEnvInterface)
class BasinOfAttractionInterface(MultiWalkerEnvInterface):
    """
    吸引域测试专用 Interface
    
    通过 env_override 注入 DynamicTerrainMultiWalkerEnv，
    支持动态地形配置功能。
    """
    
    def _create_environments(self, cfg: "MultiWalkerEnvConfig") -> tuple[Any, Any]:
        args = cfg.to_harl_env_args()
        
        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = DynamicTerrainMultiWalkerEnv
        
        # 复用父类的封装逻辑
        return self._create_environments_with_args(args)
```

---

## 五、API 参考

### 5.1 HARL 层 API

#### `raw_env.__init__()` 参数

**新增参数** (通过 `custom` 字典传递):

- `custom["env_override"]`: `Type[MultiWalkerEnv] | None`
  - 自定义环境类（可选）
  - 如果提供，优先级最高，跳过所有 scenario 判断
  - 必须是 `MultiWalkerEnv` 的子类

**使用示例**:

```python
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker import env_with_raw
from my_custom_env import MyCustomRootEnv

args = {
    "n_walkers": 3,
    "max_cycles": 500,
    "custom": {
        "env_override": MyCustomRootEnv,  # 注入自定义类
    },
}

base_env, raw_env = env_with_raw(**args)
root_env = raw_env.env  # 此时 root_env 是 MyCustomRootEnv 的实例
```

### 5.2 MMARL Interface 层 API

#### `MultiWalkerEnvInterface._create_environments_with_args()`

**方法签名**:

```python
def _create_environments_with_args(
    self, args: dict[str, Any]
) -> tuple[
    aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
    _env_custom,
]:
```

**参数**:

- `args`: `dict[str, Any]` - 环境参数字典，应包含 `custom.env_override` 等参数

**返回值**:

- `tuple[library_env, root_env]` - 环境实例元组

**使用示例**:

```python
class MyInterface(MultiWalkerEnvInterface):
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        args["custom"]["env_override"] = MyCustomRootEnv
        return self._create_environments_with_args(args)
```

---

## 六、设计原则

### 6.1 最小侵入

- ✅ 只在 HARL 层添加约 5 行代码
- ✅ 不影响现有代码逻辑
- ✅ 完全可选，不使用时不产生任何开销

### 6.2 向后兼容

- ✅ 不影响现有 scenario 逻辑
- ✅ 不影响现有 disturbs 逻辑
- ✅ 现有代码无需修改即可继续工作

### 6.3 优先级清晰

- ✅ `env_override > scenario > disturbs`
- ✅ 优先级规则明确，易于理解和调试

### 6.4 类型安全

- ✅ 只支持传入类（Type），统一实例化
- ✅ 类型检查在运行时进行
- ✅ IDE 可以提供完整的类型提示

### 6.5 开闭原则

- ✅ 通过继承扩展，不修改底层代码
- ✅ 实验目录拥有完全的控制权
- ✅ 框架代码保持稳定

---

## 七、常见问题

### Q1: 为什么需要 env_override 机制？

**A**: 在开发新型算法时，经常需要同时修改环境的细节和算法的细节。原有的 override 机制只覆盖到 Interface 层，无法直接覆盖 `root_env` 的创建逻辑。`env_override` 机制允许实验目录注入自定义 `root_env` 类，实现完全的环境定制能力。

### Q2: env_override 和 scenario 的区别？

**A**:

- `scenario`: 框架内置的环境类型选择（default、move、talk 等）
- `env_override`: 实验目录级别的自定义环境类注入

`env_override` 优先级更高，如果提供则跳过所有 `scenario` 判断。

### Q3: 如何确保自定义环境类兼容？

**A**: 自定义环境类必须是 `MultiWalkerEnv` 的子类，并且：

- 实现相同的接口（`reset()`, `step()`, `render()` 等）
- 接受相同的初始化参数（`*args, **kwargs`）
- 返回相同格式的观察和奖励

### Q4: 可以在多个实验中使用同一个自定义环境吗？

**A**: 可以。将自定义环境类定义在共享位置（例如 `packages/HARL/` 或公共实验目录），然后在多个实验的 Override Interface 中引用即可。

### Q5: env_override 会影响性能吗？

**A**: 不会。`env_override` 只是一个参数检查，开销可以忽略不计。自定义环境类的性能取决于其实现。

---

## 八、相关文档

- **吸引域测试系统**: `.ai/1204/0950/basin-of-attraction-system.md`
- **Override 机制**: `packages/MMARL/mmarl/framework/core/override.py`
- **MultiWalker Interface**: `packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py`
- **HARL raw_env**: `packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py`

---

## 九、变更历史

### v1.0 (2025-12-04)

- ✅ 初始实现：HARL 层添加 `env_override` 支持
- ✅ Interface 层添加 `_create_environments_with_args` 辅助方法
- ✅ 创建吸引域测试示例

---

**文档版本**: v1.0  
**最后更新**: 2025-12-04  
**维护者**: MMARL 团队




