---
name: mmarl-components
description: Event/Playbook/Metric 组件详解（底层组件系统）
---
# MMARL 组件详解

> **说明**：本文档描述 MMARL 框架的底层组件系统（Event/Playbook/Metric）。这些组件通过 `BaseEnvConfig` 配置，在 `CustomizedEnv` 架构中统一管理。关于如何使用 CustomizedEnv，请参考 `@mmarl-usage`。

## 核心组件概览

MMARL 框架提供三大核心组件系统：

- **Event 系统** - 在环境运行中注入动态事件，实现场景脚本化
- **Playbook 系统** - 组合多个事件和配置覆写，形成完整测试场景
- **Metric 系统** - 自动收集和统计环境运行数据，支持自定义指标

这三个系统通过 `EnhancedMMARLEnv` 统一管理，采用 Hook 模式在环境运行时自动注入调用。

## 1. 环境层 (MMARLEnv)

```python
class MMARLEnv(ABC):
    """
    必须赋值的变量：
    - discrete: bool       # 是否离散动作空间
    - max_cycles: int      # 最大周期数
    - library_env: Any     # RL 库兼容层环境 (PettingZoo/Gym)
    - root_env: Any        # 底层模拟器环境 (可直接操作)
    """
    def step(self, actions) -> StepReturnType: ...
    def reset(self) -> ResetReturnType: ...
```

**设计亮点**：`library_env` 与 `root_env` 分离，上层兼容 RL 库，下层可直接操作模拟器。

## 2. 增强环境 (EnhancedMMARLEnv)

统一管理所有 hook，在 step/reset 中自动注入调用：

```python
class EnhancedMMARLEnv(MMARLEnv):
    def __init__(self, playbook_specs, metric_cfgs):
        self._events: list[BaseEvent] = []
        self._playbooks: list[BasePlaybook] = []
        self._metrics: list[BaseMetric] = []

# 使用：多继承组合
class MMARLMultiWalkerEnv(MultiWalkerEnvInterface, EnhancedMMARLEnv):
    def __init__(self, args, playbook_specs=None, metric_cfgs=None):
        EnhancedMMARLEnv.__init__(self, playbook_specs, metric_cfgs)  # 先初始化 hook
        MultiWalkerEnvInterface.__init__(self, args)                   # 再初始化环境
```

## 3. 事件系统 (Event)

```python
class BaseEvent(ABC):
    def on_reset(self, env, ctx) -> None: ...
    def before_step(self, env, actions, ctx) -> None: ...
    def after_step(self, env, transition, ctx) -> None: ...

@dataclass
class EventSpec:
    name: str
    impl_cls: Type[BaseEvent]
    params: BaseEventParams | None
```

**已实现 (MultiWalker)**：FrictionChangeEvent, SpeedChangeEvent, PackageMassChangeEvent, WalkerParalyzeEvent

## 4. 剧本系统 (Playbook)

```python
@dataclass
class PlaybookSpec:
    name: str
    impl_cls: Type[BasePlaybook]
    params: BasePlaybookParams | None

class BasePlaybook(ABC):
    @abstractmethod
    def get_events(self) -> list[EventSpec]: ...
    
    def apply_config_override(self, env_cfg: BaseEnvConfig) -> BaseEnvConfig:
        return env_cfg  # 子类可覆写：修改环境配置
```

**设计**：Playbook = Events + Config Override，一个剧本就是一个完整测试场景。

## 5. 指标系统 (Metric)

```python
@dataclass
class StepTransition:
    observations: list[GeneralObsType]
    rewards: list[list[float]]
    dones: list[bool]
    infos: list[dict[str, Any]]
    env: MMARLEnv  # 直接访问 root_env

class BaseMetric(ABC):
    @abstractmethod
    def after_step(self, transition: StepTransition) -> float | None:
        """返回 None 时自动跳过存储"""
        pass
```

**关键原则**：Metric 直接从 `transition.env.root_env` 获取数据，不依赖 `infos`。

### 环境特定基类模式（推荐）

```python
# framework/envs/multiwalker/mmarl/metrics/base_metric.py
@dataclass
class MultiWalkerStepTransition(StepTransition):
    env: "MMARLMultiWalkerEnv"  # type: ignore[assignment]

class MultiWalkerBaseMetric(BaseMetric):
    @abstractmethod
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        pass

# 使用：无需空值检查，类型系统保证
class PackageAngleMetric(MultiWalkerBaseMetric):
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        return abs(transition.env.root_env.package.angle / 3.14 * 180)
```

## 6. 接口工厂 (BaseInterfaceFactory)

```python
class BaseInterfaceFactory(ABC):
    @abstractmethod
    def _get_base_interface_cls(self) -> Type: ...
    @abstractmethod
    def _get_mmarl_env_cls(self) -> Type: ...
    @abstractmethod
    def _get_env_config_cls(self) -> Type[BaseEnvConfig]: ...
    
    def make_train_env(self, seed, n_threads, env_args) -> VecEnv: ...
    def make_eval_env(self, seed, n_threads, env_args) -> VecEnv: ...
```

**职责**：dict → Config 转换、VecEnv 封装、Override 解析。

## 7. Override 机制

Override 机制允许实验目录下的 `overrides/` 文件夹中定义自定义类来替换框架默认实现，无需修改框架代码。

### 核心组件

```python
# 1. 标记为可覆写候选
@override_candidate(OriginalClass)
class MyCustomClass(BaseClass): ...

# 2. 显式启用覆写
class MyOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        self.register(OriginalClass, MyCustomClass)

# 3. 使用时自动解析
resolved_cls = resolve_class(OriginalClass)
```

**设计**：双层验证（装饰器标记 + 配置启用），未启用的候选会发出警告。

### Override 机制详解

#### 1. 装饰器标记

使用 `@override_candidate(OriginalClass)` 装饰器标记一个类为 override 候选：

```python
# overrides/custom_interface.py
from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

@override_candidate(MultiWalkerEnvInterface)
class DisturbEnvInterface(MultiWalkerEnvInterface):
    """自定义 Interface，注入自定义 root_env"""
    
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MyCustomMultiWalkerEnv
        return self._create_environments_with_args(args)
```

#### 2. OverrideConfig 配置类

创建 `OverrideConfig` 子类，在 `configure()` 方法中显式启用 override：

```python
# overrides/__init__.py
from mmarl.framework.core.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .custom_interface import DisturbEnvInterface

class DisturbEnvOverrideConfig(OverrideConfig):
    """Override 配置：注册自定义组件"""
    
    def configure(self) -> None:
        # 启用自定义环境接口
        self.register(MultiWalkerEnvInterface, DisturbEnvInterface)
```

#### 3. Entrypoint 中启用

在 Entrypoint 的 `__init__` 中实例化并调用 `configure()`：

```python
# customized_envs/disturb_env/entrypoint.py
from .overrides import DisturbEnvOverrideConfig

class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override 配置
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()
        
        super().__init__(experiment)
```

#### 4. 目录结构

带 override 的 customized_env 目录结构：

```text
customized_envs/
└── disturb_env/
    ├── __init__.py          # DisturbEnv 类
    ├── exp_config.py        # DisturbEnvConfig 配置类
    ├── entrypoint.py        # 三个 Entrypoint 类（启用 override）
    └── overrides/           # Override 模块目录
        ├── __init__.py      # DisturbEnvOverrideConfig 配置类
        ├── custom_interface.py      # 自定义 Interface
        ├── custom_playbook.py      # 自定义 Playbook（可选）
        ├── custom_metric.py         # 自定义 Metric（可选）
        └── custom_event.py         # 自定义 Event（可选）
```

### Override 使用场景

1. **替换环境接口**：注入自定义 root_env（如增加 observation 维度）
2. **替换组件实现**：自定义 Event、Metric、Playbook 等组件
3. **扩展框架功能**：在不修改框架代码的情况下扩展功能

### 设计原则

- **双层验证**：装饰器标记 + 配置启用，确保 override 的显式性和安全性
- **开闭原则**：通过 override 扩展，不修改框架代码
- **显式优于隐式**：必须显式调用 `configure()` 才能启用 override

## 8. 配置类

```python
@dataclass
class BaseEnvConfig(ABC):
    metric_cfgs: list[MetricSpec]
    playbook_specs: list[PlaybookSpec]
    
    @abstractmethod
    def to_harl_env_args(self) -> dict[str, Any]: ...

@dataclass
class ExperimentConfig:
    env_id: EnvId
    env_cfg: BaseEnvConfig
    algo_id: AlgoId
    algo_cfg: BaseAlgoConfig
```

**在新架构中的使用**：这些组件通过 `BaseEnvConfig` 配置，在 `CustomizedEnv` 的 `HydraRunConfig` 中定义：

```python
# customized_envs/gamma999/exp_config.py
class Gamma999EnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        # 配置 Metrics 和 Playbooks
        self.metric_cfgs = self.get_default_metric_specs()
        self.playbook_specs = [
            PlaybookSpec(
                name="my_playbook",
                impl_cls=MyPlaybook,
                params=MyPlaybookParams(...),
            ),
        ]
```

然后在 `CustomizedEnv.run(cfg)` 中，这些配置会自动传递给环境。

## 9. 高级用法示例

### 自定义 Event（FrictionChangeEvent）

```python
from mmarl.framework.envs.multiwalker.mmarl.events import (
    MultiWalkerBaseEvent,
    BaseEventParams,
)

@dataclass
class FrictionChangeParams(BaseEventParams):
    trigger_step: int
    new_friction: float

class FrictionChangeEvent(MultiWalkerBaseEvent):
    """改变摩擦力事件"""
    
    def after_step(self, env, transition, ctx) -> None:
        if ctx["step"] == self.params.trigger_step:
            env.root_env.friction = self.params.new_friction
            print(f"[Step {ctx['step']}] 摩擦力改变为 {self.params.new_friction}")
```

### 自定义 Playbook（StressTestPlaybook）

```python
from mmarl.framework.envs.multiwalker.mmarl.playbooks import MultiWalkerBasePlaybook

class StressTestPlaybook(MultiWalkerBasePlaybook):
    """压力测试剧本：组合多个事件"""
    
    def get_events(self) -> list[EventSpec]:
        return [
            EventSpec(
                name="friction_change",
                impl_cls=FrictionChangeEvent,
                params=FrictionChangeParams(trigger_step=100, new_friction=0.5),
            ),
            EventSpec(
                name="speed_change",
                impl_cls=SpeedChangeEvent,
                params=SpeedChangeParams(trigger_step=200, speed_multiplier=1.5),
            ),
        ]
    
    def apply_config_override(self, env_cfg):
        """修改环境配置"""
        env_cfg.max_cycles = 1000
        return env_cfg
```

### 自定义 Metric（PackageProgressMetric）

```python
from mmarl.framework.envs.multiwalker.mmarl.metrics import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)

class PackageProgressMetric(MultiWalkerBaseMetric):
    """包裹前进距离指标"""
    
    def __init__(self, params=None):
        super().__init__(params)
        self.initial_x = None
    
    def on_reset(self, env) -> None:
        """记录初始位置"""
        self.initial_x = env.root_env.package.position.x
    
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """计算前进距离"""
        if self.initial_x is None:
            return None
        current_x = transition.env.root_env.package.position.x
        return float(current_x - self.initial_x)
```

### 在配置中使用自定义组件

```python
# customized_envs/my_exp/exp_config.py
class MyExpEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        
        # 配置自定义 Playbooks
        self.playbook_specs = [
            PlaybookSpec(
                name="stress_test",
                impl_cls=StressTestPlaybook,
                params=None,
            ),
        ]
        
        # 配置自定义 Metrics
        self.metric_cfgs = [
            MetricSpec(
                name="package_progress",
                impl_cls=PackageProgressMetric,
                params=None,
            ),
            # 也可以同时使用默认 Metrics
            *self.get_default_metric_specs(),
        ]
```

## 10. 组件设计原则

### Event 设计原则

1. **单一职责**：一个 Event 只做一件事
2. **无状态优先**：尽量避免在 Event 中保存状态
3. **类型安全**：使用环境特定基类，获得类型提示
4. **参数化**：通过 Params 类传递配置，而非硬编码

### Playbook 设计原则

1. **场景完整性**：一个 Playbook 代表一个完整测试场景
2. **可组合性**：通过 Events 组合实现复杂场景
3. **配置覆写**：通过 `apply_config_override()` 统一修改环境配置
4. **文档化**：清晰描述场景目的和预期行为

### Metric 设计原则

1. **解耦设计**：直接从 `root_env` 获取数据，不依赖 `infos`
2. **返回规范**：返回 `None` 时自动跳过存储，用于处理特殊情况
3. **类型安全**：使用环境特定基类，消除空值检查
4. **轻量级**：Metric 计算应尽量轻量，避免影响性能

## 11. 已实现的 MultiWalker 组件

### Events

- **FrictionChangeEvent** - 改变摩擦系数
- **SpeedChangeEvent** - 改变速度
- **PackageMassChangeEvent** - 改变包裹质量
- **WalkerParalyzeEvent** - 麻痹指定 Walker

### Metrics

- **PackageAngleMetric** - 包裹角度
- **PackagePositionMetric** - 包裹位置
- **DeltaAngleMetric** - 角度变化
- **EpisodeRewardMetric** - 回合总奖励

### Playbooks

- **DefaultPlaybook** - 默认场景（无事件）
- **FrictionDisturbPlaybook** - 摩擦力扰动场景

## 12. 扩展新环境的标准流程

```text
# 1. 实现环境接口
framework/envs/some_env/harl/some_env_interface.py
  └── 继承 MMARLEnv，实现 step/reset/render

# 2. 实现环境配置
framework/envs/some_env/mmarl/config.py
  └── 继承 BaseEnvConfig，实现 to_harl_env_args()

# 3. 实现带 hook 的环境
framework/envs/some_env/mmarl/mmarl_some_env.py
  └── 继承 SomeEnvInterface + EnhancedMMARLEnv

# 4. （推荐）创建环境特定基类
framework/envs/some_env/mmarl/events/base_event.py
framework/envs/some_env/mmarl/metrics/base_metric.py
framework/envs/some_env/mmarl/playbooks/base_playbook.py

# 5. 实现接口工厂并注册
framework/core/env/env_id.py
  └── 在 EnvId 枚举中添加新条目
```

**关键点**：

1. **环境特定基类**：为 Event/Metric/Playbook 创建环境特定基类，提供类型安全
2. **类型注解**：完整的类型注解，让 IDE 提供自动补全
3. **解耦设计**：Metric 直接访问 `root_env`，不依赖 `infos`
4. **参数化**：使用 Params dataclass 传递配置
