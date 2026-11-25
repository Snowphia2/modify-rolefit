<!-- 429baf3b-798a-45ce-bf00-64383bebb8d9 f978851f-f035-4a62-a647-ed083e18a681 -->
# MMARL Override 机制实现计划

## 核心设计

### 1. 双层机制：装饰器标记 + 配置类注册

**装饰器 `@override_candidate(OriginalClass)`**：标记一个类是 override 候选

```python
# overrides/custom_events.py
from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.multiwalker.mmarl.events import SpeedChangeEvent

@override_candidate(SpeedChangeEvent)
class MySpeedChangeEvent(BaseEvent):
    """这是一个 override 候选"""
    def before_step(self, env, actions, ctx):
        # 自定义实现
        ...
```

**配置类 `OverrideConfig`**：继承后通过 `register()` 方法显式启用

```python
# overrides/__init__.py
from mmarl.framework.core.override import OverrideConfig
from mmarl.framework.envs.multiwalker.mmarl.events import SpeedChangeEvent
from .custom_events import MySpeedChangeEvent

class ExperimentOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        self.register(SpeedChangeEvent, MySpeedChangeEvent)
```

### 2. 核心模块 `mmarl/framework/core/override.py`

```python
# 主要组件
class OverrideRegistry:
    """单例注册表，存储 {原类: 替换类} 映射"""
    _candidates: dict[type, type]  # @override_candidate 标记的映射
    _active: dict[type, type]      # 实际生效的映射

def override_candidate(original_cls: type) -> Callable:
    """装饰器：标记一个类为 override 候选"""

class OverrideConfig(ABC):
    """配置基类，子类通过 register() 启用 override"""
    def register(self, original: type, override: type) -> None
    @abstractmethod
    def configure(self) -> None

def load_overrides(overrides_dir: Path) -> None:
    """扫描目录，导入模块，执行验证"""

def resolve_class(cls: type) -> type:
    """获取类时检查是否有 override，有则返回替换类"""
```

### 3. 验证机制（启动时）

1. `register()` 中检查：override 类必须有 `@override_candidate` 装饰
2. `register()` 中检查：装饰器的 `original_cls` 必须和 `register` 的第一个参数匹配
3. 加载完成后警告：有 `@override_candidate` 但未被 `register()` 启用的类

### 4. 启动时输出示例

```
========================================
MMARL Override System
========================================
[Override] 已启用:
  - SpeedChangeEvent -> MySpeedChangeEvent
  - FrictionChangeEvent -> MyFrictionChangeEvent

[Warning] 以下候选类未被启用:
  - MyPackageMassEvent (标记为 PackageMassChangeEvent 的候选)
========================================
```

### 5. Override 应用点

修改以下位置，使用 `resolve_class()` 检查替换：

- `EventSpec.build()` 
- `PlaybookConfig.build()` 
- `MetricSpec.build()`

### 6. 目录结构

```
experiments/demo/0000/
├── configClass/
│   └── exp_config.py
├── overrides/                        # Override 目录（可选）
│   ├── __init__.py                   # 定义 ExperimentOverrideConfig
│   ├── custom_events.py              # 自定义 Event
│   └── custom_playbooks.py           # 自定义 Playbook
└── Entrypoint.py
```

## 关键文件

| 文件 | 操作 | 说明 |

|------|------|------|

| `mmarl/framework/core/override.py` | 新建 | 核心模块 |

| `mmarl/framework/core/__init__.py` | 修改 | 导出 override 相关 |

| `mmarl/framework/core/entrypoint_base.py` | 修改 | 添加 override 加载 |

| `mmarl/framework/core/env/events/base_event.py` | 修改 | `EventSpec.build()` |

| `mmarl/framework/core/env/playbooks/base_playbook.py` | 修改 | `PlaybookConfig.build()` |

| `mmarl/framework/core/env/metrics/base_metric.py` | 修改 | `MetricSpec.build()` |

| `demo/0000/overrides/` | 新建 | 示例目录 |

### To-dos

- [ ] 创建插件系统核心基础设施（manager.py, base.py, discovery.py, loader.py）
- [ ] 在环境构建流程中集成插件检查（env_id.py中的interface_factory）
- [ ] 在Event构建流程中集成插件检查（base_event.py中的EventSpec.build）
- [ ] 在Playbook构建流程中集成插件检查（base_playbook.py中的PlaybookConfig.build）
- [ ] 在Metric构建流程中集成插件检查（base_metric.py中的MetricSpec.build）
- [ ] 在框架初始化时加载插件（core/__init__.py和entrypoint_base.py）
- [ ] 创建示例插件和使用文档（demo/0000/overrides/目录）
- [ ] 更新架构文档，添加插件系统说明