# MMARL 框架

> **多智能体强化学习的脚本化场景实验框架**

MMARL 是一个为多智能体强化学习（MMARL）实验提供**脚本化场景能力**的框架，让研究者可以轻松构建复杂的测试场景、收集指标数据，并确保实验的完全可复现性。

## 🎯 核心特性

- **🎬 Event 系统** - 在环境运行中注入动态事件（如"第 N 步改变摩擦系数"）
- **📚 Playbook 系统** - 组合多个事件，形成完整的测试场景
- **📊 Metric 系统** - 自动收集和统计环境运行数据
- **🔧 CustomizedEnv 架构** - 一个类管理所有组件，一行代码运行实验
- **🔄 Override 机制** - 在不修改框架代码的前提下扩展功能
- **📸 快照机制** - 自动创建完整快照，确保实验可复现
- **⚙️ Hydra 配置** - 强大的嵌套配置系统，支持命令行覆盖

## 📦 库结构

本项目包含两个独立的 Python 包：

### 1. MMARL（核心框架）

位于 `packages/MMARL/`，提供框架的核心功能：

```
mmarl/
├── framework/
│   ├── core/                    # 核心抽象层
│   │   ├── customized_env.py    # CustomizedEnv 基类
│   │   ├── hydra_config.py      # Hydra 配置基类
│   │   ├── configs.py           # 配置数据类
│   │   ├── base.py   # 入口点基类
│   │   ├── train.py  # 训练入口
│   │   ├── eval.py   # 评估入口
│   │   ├── render.py # 渲染入口
│   │   ├── snapshot.py          # 快照管理
│   │   ├── override.py          # Override 机制
│   │   └── env/                 # 环境抽象层
│   │       ├── interface_base.py   # 环境接口
│   │       ├── interface_with_plugins_base.py              # 增强环境（Hook）
│   │       ├── events/          # Event 系统
│   │       ├── metrics/         # Metric 系统
│   │       └── playbooks/       # Playbook 系统
│   └── envs/                    # 环境实现
│       └── multiwalker/         # MultiWalker 环境
│           ├── harl/            # HARL 接口实现
│           └── mmarl/           # MMARL 扩展
│               ├── config.py    # 环境配置
│               ├── events/      # MultiWalker Events
│               ├── metrics/     # MultiWalker Metrics
│               └── playbooks/   # MultiWalker Playbooks
```

### 2. MMARL_custom（用户实验层）

位于 `packages/MMARL_custom/`，包含具体的实验配置：

```
mmarl_custom/
└── customized_envs/             # 定制环境目录
    ├── gamma999/                # 基础实验（无 override）
    │   ├── __init__.py          # Gamma999Env 类
    │   ├── exp_config.py        # 配置类
    │   └── entrypoint.py        # 入口点类
    └── disturb_env/             # 带 Override 的实验
        ├── __init__.py          # DisturbEnv 类
        ├── exp_config.py        # 配置类
        ├── entrypoint.py        # 入口点类
        └── overrides/           # Override 模块
            ├── __init__.py      # OverrideConfig
            └── ...              # 自定义组件
```

## 🚀 快速开始

### 安装

本项目使用 `uv` 管理依赖。在项目根目录：

```bash
# 安装开发依赖（包含两个包）
uv sync --all-groups
```

### 运行示例

```bash
# 训练（默认模式）
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config

# 评估
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=eval

# 渲染（生成 GIF）
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render

# 命令行参数覆盖
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    env_cfg.max_cycles=1000 \
    algo_cfg.algo.gamma=0.99 \
    wandb.project=my_project
```

## 📖 核心概念

### 1. CustomizedEnv（定制环境）

**一个类管理所有组件**，实现"一行调用"的简洁设计：

```python
# customized_envs/gamma999/__init__.py
from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle

class Gamma999Env(BaseCustomizedEnv):
    """gamma999 定制环境"""
    
    # 类属性：指定默认配置类
    default_config_cls = Gamma999Config
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
```

### 2. HydraRunConfig（嵌套配置）

使用 Hydra 的嵌套配置结构，支持强大的命令行覆盖：

```python
# customized_envs/gamma999/exp_config.py
@dataclass
class Gamma999Config(HydraRunConfig):
    """配置类（嵌套结构）"""
    
    # 环境配置
    env_cfg: Gamma999EnvConfig = field(default_factory=Gamma999EnvConfig)
    
    # 算法配置（Train/Eval 分离）
    train_algo_cfg: Gamma999TrainAlgoConfig = field(default_factory=...)
    eval_algo_cfg: Gamma999EvalAlgoConfig = field(default_factory=...)
    
    # Wandb 配置
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(...))
    
    # to_experiment() 使用父类默认实现，无需覆写
```

**命令行覆盖示例**：

```bash
# 覆盖任意嵌套字段
uv run -m ... \
    env_cfg.scenario=raw \
    env_cfg.max_cycles=1000 \
    algo_cfg.algo.gamma=0.99 \
    wandb.project=my_project
```

### 3. Entrypoint（入口点）

三个模式的入口点，继承框架基类即可：

```python
# customized_envs/gamma999/entrypoint.py
from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint

class TrainEntrypoint(BaseTrainEntrypoint):
    """训练入口"""
    def __init__(self, experiment: ExperimentConfig):
        super().__init__(experiment)

class EvalEntrypoint(BaseEvalEntrypoint):
    """评估入口"""
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)

class RenderEntrypoint(BaseRenderEntrypoint):
    """渲染入口"""
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)
```

### 4. 运行配置（极简）

在 `runs/` 目录下创建运行配置，只需一行调用：

```python
# runs/251225/baseline_gamma999/config.py
@dataclass
class RunConfig(Gamma999Config):
    """本次运行配置：覆盖默认参数"""
    mode = RunMode.TRAIN

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    Gamma999Env.run(cfg)  # 🎯 核心：一行调用

if __name__ == "__main__":
    main()
```

### 5. Event 系统

在环境运行中注入动态事件：

```python
from mmarl.framework.core.env.plugins.core.events import BaseEvent, EventSpec
from mmarl.framework.envs.multiwalker.mmarl.events import MultiWalkerBaseEvent

@dataclass
class MyEventParams(BaseEventParams):
    trigger_step: int
    intensity: float

class MyEvent(MultiWalkerBaseEvent):
    """自定义事件"""
    def after_step(self, env, transition, ctx) -> None:
        if ctx["step"] == self.params.trigger_step:
            env.root_env.friction = self.params.intensity

# 使用
event_spec = EventSpec(
    name="my_event",
    impl_cls=MyEvent,
    params=MyEventParams(trigger_step=100, intensity=0.5),
)
```

### 6. Playbook 系统

组合多个事件，形成完整测试场景：

```python
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybook, PlaybookSpec

class MyPlaybook(BasePlaybook):
    """自定义剧本"""
    
    def get_events(self) -> list[EventSpec]:
        """返回剧本包含的事件"""
        return [
            EventSpec(name="event1", impl_cls=Event1, params=...),
            EventSpec(name="event2", impl_cls=Event2, params=...),
        ]
    
    def apply_config_override(self, env_cfg):
        """覆写环境配置（可选）"""
        env_cfg.max_cycles = 1000
        return env_cfg

# 在配置中使用
class MyEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        self.playbook_specs = [
            PlaybookSpec(
                name="my_playbook",
                impl_cls=MyPlaybook,
                params=MyPlaybookParams(...),
            ),
        ]
```

### 7. Metric 系统

自动收集和统计环境数据：

```python
from mmarl.framework.envs.multiwalker.mmarl.metrics import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)

class MyMetric(MultiWalkerBaseMetric):
    """自定义指标"""
    
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        """直接从 root_env 获取数据，不依赖 infos"""
        return float(transition.env.root_env.package.position.x)

# 在配置中使用
class MyEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        self.metric_cfgs = [
            MetricSpec(
                name="my_metric",
                impl_cls=MyMetric,
                params=None,
            ),
        ]
```

### 8. Override 机制

在不修改框架代码的前提下扩展功能：

```python
# customized_envs/disturb_env/overrides/custom_interface.py
from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate

@override_candidate(MultiWalkerEnvInterface)
class DisturbEnvInterface(MultiWalkerEnvInterface):
    """自定义环境接口"""
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        # 注入自定义 root_env
        args["custom"]["env_override"] = MyCustomEnv
        return self._create_environments_with_args(args)

# customized_envs/disturb_env/overrides/__init__.py
class DisturbEnvOverrideConfig(OverrideConfig):
    """Override 配置"""
    def configure(self) -> None:
        self.register(MultiWalkerEnvInterface, DisturbEnvInterface)

# customized_envs/disturb_env/entrypoint.py
class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment)
```

### 9. 快照机制

自动创建完整快照，确保实验可复现：

```
results/
└── 251225/                      # 日期
    └── 1530_42158/              # 时间戳
        └── train/               # 模式
            ├── customized_env_snapshot/  # 定制环境快照
            │   ├── __init__.py
            │   ├── exp_config.py
            │   ├── entrypoint.py
            │   └── overrides/            # Override 也会快照
            ├── config_snapshot.py        # 配置快照
            └── result/                  # 实验结果
```

**符号链接**：`runs/.../logs/` → `results/.../result/`，方便访问最新结果。

## 📝 创建新实验

### 方式 1：基础实验（无 Override）

**步骤 1**：创建 CustomizedEnv 目录

```bash
mkdir -p packages/MMARL_custom/mmarl_custom/customized_envs/my_exp
cd packages/MMARL_custom/mmarl_custom/customized_envs/my_exp
```

**步骤 2**：创建 `__init__.py`（定义 CustomizedEnv 类）

```python
from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MyExpConfig

class MyExp(BaseCustomizedEnv):
    """我的实验环境"""
    default_config_cls = MyExpConfig
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint
        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
```

**步骤 3**：创建 `exp_config.py`（定义配置类）

```python
from dataclasses import dataclass, field
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

class MyExpEnvConfig(MultiWalkerEnvConfig):
    """环境配置"""
    def __init__(self):
        super().__init__()
        self.max_cycles = 500
        self.n_walkers = 3
        # 配置 Metrics 和 Playbooks
        self.metric_cfgs = self.get_default_metric_specs()

@dataclass
class MyExpConfig(HydraRunConfig):
    """Hydra 配置"""
    env_cfg: MyExpEnvConfig = field(default_factory=MyExpEnvConfig)
    train_algo_cfg: MyExpTrainAlgoConfig = field(default_factory=...)
    eval_algo_cfg: MyExpEvalAlgoConfig = field(default_factory=...)
    wandb: WandbConfig = field(default_factory=...)
```

**步骤 4**：创建 `entrypoint.py`（定义入口点）

```python
from mmarl.framework.core.runtime.entrypoints.train import BaseTrainEntrypoint
from mmarl.framework.core.runtime.entrypoints.eval import BaseEvalEntrypoint
from mmarl.framework.core.runtime.entrypoints.render import BaseRenderEntrypoint

class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment): super().__init__(experiment)

class EvalEntrypoint(BaseEvalEntrypoint):
    def __init__(self, experiment, checkpoint): super().__init__(experiment, checkpoint)

class RenderEntrypoint(BaseRenderEntrypoint):
    def __init__(self, experiment, checkpoint): super().__init__(experiment, checkpoint)
```

**步骤 5**：创建运行配置

```bash
mkdir -p sources/new_arch/runs/251225/my_exp
```

```python
# sources/new_arch/runs/251225/my_exp/config.py
from mmarl_custom.customized_envs.my_exp import MyExp, MyExpConfig

@dataclass
class RunConfig(MyExpConfig):
    mode = RunMode.TRAIN

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MyExp.run(cfg)  # 一行调用

if __name__ == "__main__":
    main()
```

**步骤 6**：运行

```bash
uv run -m sources.new_arch.runs.251225.my_exp.config
```

### 方式 2：带 Override 的实验

在步骤 4 之后，额外创建 `overrides/` 目录：

**步骤 5**：创建 Override 目录

```bash
mkdir -p overrides
```

**步骤 6**：创建自定义组件（使用装饰器标记）

```python
# overrides/custom_interface.py
from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate

@override_candidate(MultiWalkerEnvInterface)
class MyCustomInterface(MultiWalkerEnvInterface):
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        args["custom"]["env_override"] = MyCustomEnv
        return self._create_environments_with_args(args)
```

**步骤 7**：创建 OverrideConfig

```python
# overrides/__init__.py
from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from .custom_interface import MyCustomInterface

class MyExpOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        self.register(MultiWalkerEnvInterface, MyCustomInterface)
```

**步骤 8**：在 Entrypoint 中启用 Override

```python
# entrypoint.py
from .overrides import MyExpOverrideConfig

class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment):
        override_cfg = MyExpOverrideConfig()
        override_cfg.configure()  # 启用 Override
        super().__init__(experiment)

# EvalEntrypoint 和 RenderEntrypoint 同理
```

## 🏆 最佳实践

### ✅ 推荐

1. **使用 CustomizedEnv 系统**
   - 一个实验 = 一个 CustomizedEnv 类
   - 统一管理所有组件（Entrypoints、Config、Overrides）

2. **使用嵌套配置结构**
   - 符合 Hydra 最佳实践
   - 支持命令行覆盖任意字段

3. **使用环境特定基类**
   - 继承 `MultiWalkerBaseMetric` 而非 `BaseMetric`
   - 集中管理类型定义，消除重复代码

4. **直接从 root_env 获取数据**
   - Metric 不依赖 `infos`
   - 实现解耦设计

5. **使用 dataclass 配置**
   - 获得类型检查和 IDE 支持
   - 避免使用 dict

6. **使用 Override 机制扩展**
   - 不修改框架代码
   - 通过 `overrides/` 目录和 `OverrideConfig` 扩展

7. **依赖快照机制**
   - 确保实验可复现
   - 自动快照 customized_env（含 overrides）和 config

### ❌ 避免

1. ❌ 手动管理 Entrypoint、配置转换、快照创建
   - ✅ 使用 `CustomizedEnv.run()`

2. ❌ 使用扁平配置结构
   - ✅ 使用嵌套配置结构

3. ❌ 在每个 Metric 中重复定义类型和空值检查
   - ✅ 使用环境特定基类

4. ❌ 依赖环境代码填充 infos
   - ✅ 直接从 root_env 获取数据

5. ❌ 使用 dict 替代 dataclass
   - ✅ 使用 dataclass

6. ❌ 直接修改框架代码
   - ✅ 使用 Override 机制扩展

## 🔧 高级用法

### 1. 自定义 Event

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
```

### 2. 自定义 Playbook

```python
from mmarl.framework.envs.multiwalker.mmarl.playbooks import MultiWalkerBasePlaybook

class StressTestPlaybook(MultiWalkerBasePlaybook):
    """压力测试剧本"""
    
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

### 3. 自定义 Metric

```python
from mmarl.framework.envs.multiwalker.mmarl.metrics import (
    MultiWalkerBaseMetric,
    MultiWalkerStepTransition,
)

class PackageProgressMetric(MultiWalkerBaseMetric):
    """包裹前进距离指标"""
    
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        # 直接从 root_env 获取数据
        return float(transition.env.root_env.package.position.x)
```

### 4. 扩展 RenderEntrypoint

```python
class RenderEntrypoint(BaseRenderEntrypoint):
    """自定义渲染入口"""
    
    def _export_additional_data(self, render_result: dict[str, Any]) -> None:
        """导出环境特定数据"""
        episode_obses_arr = render_result.get("episode_obses_arr")
        
        if episode_obses_arr is None:
            return
        
        # 保存观测数据到 JSON
        output_dir = self._setup_results_dir()
        data_dir = output_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # 自定义导出逻辑...
```

## 🗂️ 目录结构总览

```
project_root/
├── packages/
│   ├── MMARL/                   # 核心框架
│   │   ├── mmarl/
│   │   │   └── framework/
│   │   ├── setup.py
│   │   └── pyproject.toml
│   └── MMARL_custom/            # 用户实验层
│       ├── mmarl_custom/
│       │   └── customized_envs/
│       ├── setup.py
│       └── pyproject.toml
├── sources/
│   └── new_arch/
│       ├── runs/                # 运行配置
│       │   └── YYMMDD/
│       │       └── {exp_name}/
│       │           └── config.py
│       └── results/             # 实验结果（含快照）
│           └── YYMMDD/
│               └── {timestamp}/
│                   └── {mode}/
│                       ├── customized_env_snapshot/
│                       ├── config_snapshot.py
│                       └── result/
└── pyproject.toml               # 项目根配置（uv workspace）
```

## 🔗 设计哲学

MMARL 框架的设计遵循以下原则：

1. **消除特殊情况** - 让边界情况自然融入常规逻辑
2. **一个类一行调用** - CustomizedEnv 统一管理，一行运行
3. **配置即代码** - 使用 dataclass，而非 dict
4. **类型安全** - 完整的类型注解和 IDE 支持
5. **解耦设计** - Metric 直接从 root_env 获取数据
6. **开闭原则** - 通过 Override 扩展，不修改框架
7. **可复现性** - 快照机制确保实验完全可复现
8. **简洁性** - 极简的运行配置，强大的功能

> "好代码就是不需要例外的代码。" —— Linus Torvalds

## 📚 相关文档

框架的工作区规则（workspace rules）中包含更详细的文档：

- `@mmarl-overview` - 框架核心概述
- `@mmarl-components` - Event/Playbook/Metric 组件详解
- `@mmarl-usage` - 使用示例和最佳实践
- `@mmarl-patterns` - 好品味 vs 坏品味设计对比

## 🤝 贡献指南

创建新环境或组件时，请遵循以下准则：

1. **继承正确的基类**（MultiWalkerBaseEvent/MultiWalkerBaseMetric）
2. **使用 dataclass 配置**（而非 dict）
3. **提供完整的类型注解**
4. **遵循命名规范**（Event 以 Event 结尾，Metric 以 Metric 结尾）
5. **编写清晰的文档字符串**
6. **在 `overrides/` 目录中扩展**（而非修改框架代码）

## 📄 许可证

MIT License

## 🙋 常见问题

### Q: 为什么要分两个包？

**A**: 
- **MMARL** 是稳定的核心框架，提供抽象层和基础设施
- **MMARL_custom** 是用户实验层，包含具体实验配置，变化频繁
- 分离设计让框架升级不影响用户实验

### Q: 如何在不修改框架的前提下扩展功能？

**A**: 使用 Override 机制：
1. 在 `overrides/` 目录创建自定义组件
2. 使用 `@override_candidate` 装饰器标记
3. 创建 `OverrideConfig` 并注册
4. 在 Entrypoint 中调用 `configure()`

### Q: 快照机制包含哪些内容？

**A**: 
- `customized_env_snapshot/` - 完整的 customized_env 目录（含 overrides）
- `config_snapshot.py` - 运行时的配置文件
- `logs/` 符号链接 - 指向 results 目录，方便访问

### Q: 如何覆盖嵌套配置的字段？

**A**: 使用 Hydra 的点号语法：

```bash
# 覆盖环境配置
uv run -m ... env_cfg.max_cycles=1000

# 覆盖算法配置（嵌套两层）
uv run -m ... algo_cfg.algo.gamma=0.99

# 覆盖 Wandb 配置
uv run -m ... wandb.project=my_project
```

### Q: Metric 如何获取环境数据？

**A**: 直接从 `transition.env.root_env` 获取，不依赖 `infos`：

```python
def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
    # ✅ 直接访问 root_env
    return float(transition.env.root_env.package.position.x)
    
    # ❌ 不要依赖 infos
    # return transition.infos[0].get("package_x")
```

### Q: 为什么使用环境特定基类？

**A**: 消除重复代码和空值检查：

```python
# ❌ 使用通用基类需要重复定义类型
class MyMetric(BaseMetric):
    def after_step(self, transition: StepTransition) -> float | None:
        env = transition.env
        if env is None: return None
        # ...

# ✅ 使用环境特定基类，类型已定义
class MyMetric(MultiWalkerBaseMetric):
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        # 直接使用，无需空值检查
        return transition.env.root_env.package.angle
```

---

**Happy Coding! 🚀**


