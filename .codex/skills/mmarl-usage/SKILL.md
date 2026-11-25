---
name: mmarl-usage
description: 使用示例和最佳实践（包含 CustomizedEnv 使用指南）
---
# MMARL 使用指南

## 使用 CustomizedEnv 创建实验（推荐方式）

CustomizedEnv 是新架构的核心，提供**一个类一行调用**的简洁方式创建和运行实验。

### 1. 创建 BaseCustomizedEnv 子类

```python
# customized_envs/gamma999/__init__.py
from mmarl.framework.core.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import Gamma999Config

class Gamma999Env(BaseCustomizedEnv):
    """gamma999 定制环境"""
    
    # 类属性：直接指定配置类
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

### 2. 定义 HydraRunConfig 配置类

```python
# customized_envs/gamma999/exp_config.py
from dataclasses import dataclass, field
from typing import ClassVar
from mmarl.framework.core.hydra_config import HydraRunConfig, RunMode
from mmarl.framework.core import EnvId, AlgoId
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig

@dataclass
class Gamma999Config(HydraRunConfig):
    """gamma999 默认配置类（嵌套结构）"""
    
    # ═══════ 类变量：配置类型（父类 to_experiment() 使用） ═══════
    _train_algo_cfg_cls: ClassVar = Gamma999TrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = Gamma999EvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO
    
    # ═══════ 实例属性：配置值（嵌套结构） ═══════
    env_cfg: Gamma999EnvConfig = field(default_factory=Gamma999EnvConfig)
    algo_cfg: Gamma999AlgoConfig = field(default_factory=lambda: Gamma999AlgoConfig())
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(...))
    
    # to_experiment() 使用父类默认实现，无需覆写
```

### 3. 创建三个 Entrypoint 类

```python
# customized_envs/gamma999/entrypoint.py
from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from mmarl.framework.core.eval_entrypoint import BaseEvalEntrypoint
from mmarl.framework.core.render_entrypoint import BaseRenderEntrypoint
from mmarl.framework.core.configs import ExperimentConfig, CheckpointConfig

class TrainEntrypoint(BaseTrainEntrypoint):
    """gamma999 训练入口"""
    def __init__(self, experiment: ExperimentConfig):
        super().__init__(experiment)

class EvalEntrypoint(BaseEvalEntrypoint):
    """gamma999 评估入口"""
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)

class RenderEntrypoint(BaseRenderEntrypoint):
    """gamma999 渲染入口"""
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)
```

### 4. 创建 runs/config.py（极简）

```python
# runs/251225/baseline_gamma999/config.py
from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.gamma999 import Gamma999Env, Gamma999Config
from mmarl.framework.core.hydra_config import RunMode

@dataclass
class RunConfig(Gamma999Config):
    """本次运行配置：覆盖默认参数"""
    mode = RunMode.TRAIN

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    Gamma999Env.run(cfg)

if __name__ == "__main__":
    main()
```

## 运行实验

### 基础运行命令

```bash
# 训练（默认模式）
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config

# 评估
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=eval

# 渲染
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render
```

### 命令行参数覆盖

```bash
# 覆盖环境配置
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    env_cfg.scenario=raw \
    env_cfg.max_cycles=1000 \
    env_cfg.n_walkers=4

# 覆盖算法配置
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    algo_cfg.algo.gamma=0.99 \
    algo_cfg.algo.learning_rate=0.0001

# 覆盖 Wandb 配置
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    wandb.project=my_project \
    wandb.group=experiment_1

# 组合覆盖
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    mode=train \
    env_cfg.max_cycles=1000 \
    algo_cfg.algo.gamma=0.99 \
    wandb.project=my_project
```

### 指定 Checkpoint（eval/render）

```bash
# 使用 checkpoint 路径
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    mode=eval \
    checkpoint.path=/path/to/models

# 使用实验名（自动查找）
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    mode=eval \
    checkpoint.from_experiment=baseline_gamma999
```

## 目录结构

### customized_envs 目录

```text
customized_envs/
└── gamma999/
    ├── __init__.py          # Gamma999Env 类
    ├── exp_config.py        # Gamma999Config 配置类
    └── entrypoint.py        # 三个 Entrypoint 类
```

### runs 目录

```text
runs/
└── 251225/                  # 日期（YYMMDD）
    └── baseline_gamma999/   # 助记词
        └── config.py         # Hydra 入口（极简）
```

### results 目录（含快照）

```text
results/
└── 251225/                  # 日期（YYMMDD）
    └── 1530_42158/          # 时间戳（hhmm_SSsss）
        └── train/           # 运行模式
            ├── customized_env_snapshot/  # 定制环境快照
            │   ├── __init__.py
            │   ├── exp_config.py
            │   └── entrypoint.py
            ├── config_snapshot.py        # 配置快照
            └── result/                  # 实验结果
```

### logs 目录（符号链接）

```text
runs/
└── 251225/
    └── baseline_gamma999/
        └── logs/
            └── 1530_42158/
                └── train/
                    └── results -> ../../../../results/251225/1530_42158/train/result
```

## 配置机制详解

### HydraRunConfig 结构

```python
@dataclass
class HydraRunConfig(ABC):
    """Hydra 运行配置基类"""
    
    # ═══════ 类变量：配置类型（子类必须覆盖） ═══════
    _train_algo_cfg_cls: ClassVar[Type["BaseAlgoConfig"] | None] = None
    _eval_algo_cfg_cls: ClassVar[Type["BaseAlgoConfig"] | None] = None
    _env_id: ClassVar["EnvId | None"] = None
    _algo_id: ClassVar["AlgoId | None"] = None
    
    # ═══════ 实例属性：配置值 ═══════
    mode: RunMode = RunMode.TRAIN
    
    def to_experiment(self) -> "ExperimentConfig":
        """转换为 ExperimentConfig（默认实现）"""
        # 根据 mode 选择 Train 或 Eval 配置类
        # 实例化并复制 algo 参数
        # 构建 ExperimentConfig
```

### to_experiment() 转换逻辑

```python
# 1. 根据 mode 选择配置类
if self.mode == RunMode.TRAIN:
    new_algo_cfg = self._train_algo_cfg_cls()
else:
    new_algo_cfg = self._eval_algo_cfg_cls()

# 2. 复制 algo 参数
new_algo_cfg.algo = algo_cfg.algo

# 3. 构建 ExperimentConfig
return ExperimentConfig(
    env_id=self._env_id,
    env_cfg=env_cfg,
    algo_id=self._algo_id,
    algo_cfg=new_algo_cfg,
    wandb=wandb,
)
```

### 命令行覆盖示例

```bash
# 覆盖嵌套配置的任意字段
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config \
    env_cfg.scenario=raw                    # 环境配置
    env_cfg.max_cycles=1000                 # 环境配置
    algo_cfg.algo.gamma=0.99                # 算法配置（嵌套）
    algo_cfg.algo.learning_rate=0.0001      # 算法配置（嵌套）
    wandb.project=my_project                # Wandb 配置
    mode=train                              # 运行模式
```

## 添加新环境的标准流程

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

## Render 模式使用

Render 模式用于加载训练好的模型并渲染环境，生成 GIF 动画。

### 基础用法

```python
# customized_envs/gamma999/entrypoint.py
class RenderEntrypoint(BaseRenderEntrypoint):
    """gamma999 渲染入口"""
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        super().__init__(experiment, checkpoint)

# runs/251225/baseline_gamma999/config.py
@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    Gamma999Env.run(cfg)  # mode=render 时自动使用 RenderEntrypoint

# 运行
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render \
    checkpoint.from_experiment=baseline_gamma999
```

### 扩展环境特定功能

通过覆写 `_export_additional_data()` 方法，可以实现环境特定的数据导出：

```python
class RenderEntrypoint(BaseRenderEntrypoint):
    def _export_additional_data(self, render_result: dict[str, Any]) -> None:
        """
        导出环境特定数据
        
        render_result 包含：
        - rgb_array: 帧数组列表
        - rewards_arr: 奖励数组列表
        - episode_obses_arr: 观测数据（可选，MultiWalker 特有）
        - lidar_obs_arr: 激光雷达数据（可选，MultiWalker 特有）
        """
        episode_obses_arr = render_result.get("episode_obses_arr")
        
        if episode_obses_arr is None:
            return
        
        # 保存观测数据到 JSON
        output_dir = self._setup_results_dir()
        data_dir = output_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # ... 实现自定义导出逻辑
```

### 命令行使用

```bash
# 基础用法（使用配置文件中的 checkpoint）
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render

# 命令行覆盖 checkpoint
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render \
    checkpoint.path=/path/to/models
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render \
    checkpoint.from_experiment=baseline_gamma999
```

### 设计原则

- **框架简洁**：框架只提供核心能力（render + export_gif）
- **扩展机制**：环境特定功能通过 `_export_additional_data()` hook 实现
- **复用逻辑**：继承 `BaseEvalEntrypoint`，复用 checkpoint 解析
- **无特殊情况**：不在框架中硬编码环境特定逻辑

## 创建自定义 Event

```python
from dataclasses import dataclass
from mmarl.framework.core.env.events import BaseEvent, EventSpec, BaseEventParams

@dataclass
class MyEventParams(BaseEventParams):
    trigger_step: int
    intensity: float

# 方式1：通用 Event
class MyCustomEvent(BaseEvent):
    def after_step(self, env, transition, ctx) -> None:
        if ctx["step"] == self.params.trigger_step:
            env.root_env.some_property = self.params.intensity

# 方式2：环境特定 Event（推荐）
from mmarl.framework.envs.multiwalker.mmarl.events.base_event import MultiWalkerBaseEvent

class MyMultiWalkerEvent(MultiWalkerBaseEvent):
    def after_step(self, env: "MMARLMultiWalkerEnv", transition, ctx) -> None:
        if ctx["step"] == self.params.trigger_step:
            env.root_env.some_property = self.params.intensity  # 无需空值检查
```

## 创建自定义 Metric

```python
# 方式1：通用 Metric
class MyGenericMetric(BaseMetric):
    def after_step(self, transition: StepTransition) -> float | None:
        return sum(sum(r) for r in transition.rewards)

# 方式2：环境特定 Metric（推荐）
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric, MultiWalkerStepTransition,
)

class MyMultiWalkerMetric(MultiWalkerBaseMetric):
    def after_step(self, transition: MultiWalkerStepTransition) -> float | None:
        # 直接从 root_env 获取数据，不依赖 infos
        return float(transition.env.root_env.package.position.x)
```

## 创建自定义 Playbook

```python
from dataclasses import dataclass
from typing import cast
from mmarl.framework.core.env.playbooks import BasePlaybook, BasePlaybookParams, PlaybookSpec
from mmarl.framework.core.env.events import EventSpec

@dataclass
class UphillParams(BasePlaybookParams):
    angle: float = 10.0

class UphillPlaybook(BasePlaybook):
    def get_events(self) -> list[EventSpec]:
        return []  # 可返回相关 events
    
    def apply_config_override(self, env_cfg):
        """覆写环境配置"""
        p = cast(UphillParams, self.params)
        # env_cfg.terrain_slope = p.angle
        return env_cfg

# 使用
playbook_spec = PlaybookSpec(
    name="uphill",
    impl_cls=UphillPlaybook,
    params=UphillParams(angle=10.0),
)
```

## 创建带 Override 的 CustomizedEnv

当需要替换框架默认实现（如自定义环境接口、自定义组件）时，可以使用 Override 机制。

### 1. 创建 overrides 目录结构

```text
customized_envs/
└── disturb_env/
    ├── __init__.py
    ├── exp_config.py
    ├── entrypoint.py
    └── overrides/                    # Override 模块目录
        ├── __init__.py               # OverrideConfig 配置类
        ├── custom_interface.py       # 自定义 Interface
        └── ...                       # 其他自定义组件
```

### 2. 创建自定义组件（使用装饰器标记）

```python
# customized_envs/disturb_env/overrides/custom_interface.py
from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .mw_obs_disturbance import MultiWalkerEnv  # 自定义 root_env

@override_candidate(MultiWalkerEnvInterface)
class DisturbEnvInterface(MultiWalkerEnvInterface):
    """自定义 Interface，注入自定义 root_env"""
    
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MultiWalkerEnv
        return self._create_environments_with_args(args)
```

### 3. 创建 OverrideConfig 配置类

```python
# customized_envs/disturb_env/overrides/__init__.py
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

# 导出所有组件（供 exp_config.py 使用）
__all__ = [
    "DisturbEnvOverrideConfig",
    "DisturbEnvInterface",
    # ... 其他组件
]
```

### 4. 在 Entrypoint 中启用 Override

```python
# customized_envs/disturb_env/entrypoint.py
from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from mmarl.framework.core.configs import ExperimentConfig
from .overrides import DisturbEnvOverrideConfig

class TrainEntrypoint(BaseTrainEntrypoint):
    """训练入口：启用 Override 配置"""
    
    def __init__(self, experiment: ExperimentConfig):
        # 启用 Override 配置（必须在 super().__init__ 之前）
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()
        
        super().__init__(experiment)

class EvalEntrypoint(BaseEvalEntrypoint):
    """评估入口：启用 Override 配置"""
    
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment, checkpoint)

class RenderEntrypoint(BaseRenderEntrypoint):
    """渲染入口：启用 Override 配置"""
    
    def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig):
        override_cfg = DisturbEnvOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment, checkpoint)
```

### 5. 在 exp_config.py 中使用自定义组件

```python
# customized_envs/disturb_env/exp_config.py
from .overrides import (
    RandomDisturbancePlaybook,
    RandomDisturbanceParams,
    EpisodeSuccessMetric,
    EpisodeSuccessParams,
)

class DisturbEnvTrainEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        # 使用自定义 Playbook
        self.playbook_specs = [
            PlaybookSpec(
                name="random_disturbance",
                impl_cls=RandomDisturbancePlaybook,
                params=RandomDisturbanceParams(...),
            ),
        ]
        # 使用自定义 Metric
        self.metric_cfgs = [
            MetricSpec(
                name="episode_success",
                impl_cls=EpisodeSuccessMetric,
                params=EpisodeSuccessParams(),
            ),
        ]
```

### Override 机制要点

1. **装饰器标记**：使用 `@override_candidate(OriginalClass)` 标记自定义类
2. **配置类注册**：创建 `OverrideConfig` 子类，在 `configure()` 中调用 `register()`
3. **Entrypoint 启用**：在 Entrypoint 的 `__init__` 中实例化并调用 `configure()`
4. **快照包含**：`overrides/` 目录会被自动快照到 `customized_env_snapshot/`，确保实验可复现
5. **双层验证**：装饰器标记 + 配置启用，确保 override 的显式性和安全性

### Override 使用场景

- **替换环境接口**：注入自定义 root_env（如增加 observation 维度）
- **替换组件实现**：自定义 Event、Metric、Playbook 等组件
- **扩展框架功能**：在不修改框架代码的情况下扩展功能

## 📝 创建新实验的完整流程

### 方式 1：基础实验（无 Override）

#### 步骤 1：创建 CustomizedEnv 目录

```bash
mkdir -p packages/MMARL_custom/mmarl_custom/customized_envs/my_exp
cd packages/MMARL_custom/mmarl_custom/customized_envs/my_exp
```

#### 步骤 2：创建 `__init__.py`（定义 CustomizedEnv 类）

```python
from mmarl.framework.core.customized_env import BaseCustomizedEnv, EntrypointBundle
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

#### 步骤 3：创建 `exp_config.py`（定义配置类）

```python
from dataclasses import dataclass, field
from mmarl.framework.core.hydra_config import HydraRunConfig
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
    _train_algo_cfg_cls: ClassVar = MyExpTrainAlgoConfig
    _eval_algo_cfg_cls: ClassVar = MyExpEvalAlgoConfig
    _env_id: ClassVar = EnvId.PETTINGZOO_MW
    _algo_id: ClassVar = AlgoId.MAPPO
    
    env_cfg: MyExpEnvConfig = field(default_factory=MyExpEnvConfig)
    algo_cfg: MyExpAlgoConfig = field(default_factory=...)
    wandb: WandbConfig = field(default_factory=...)
```

#### 步骤 4：创建 `entrypoint.py`（定义入口点）

```python
from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from mmarl.framework.core.eval_entrypoint import BaseEvalEntrypoint
from mmarl.framework.core.render_entrypoint import BaseRenderEntrypoint

class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment): super().__init__(experiment)

class EvalEntrypoint(BaseEvalEntrypoint):
    def __init__(self, experiment, checkpoint): super().__init__(experiment, checkpoint)

class RenderEntrypoint(BaseRenderEntrypoint):
    def __init__(self, experiment, checkpoint): super().__init__(experiment, checkpoint)
```

#### 步骤 5：创建运行配置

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
    MyExp.run(cfg)  # 🎯 一行调用

if __name__ == "__main__":
    main()
```

#### 步骤 6：运行

```bash
uv run -m sources.new_arch.runs.251225.my_exp.config
```

### 方式 2：带 Override 的实验

在方式 1 的基础上，额外创建 `overrides/` 目录：

#### 步骤 5：创建 Override 目录

```bash
mkdir -p overrides
```

#### 步骤 6：创建自定义组件

```python
# overrides/custom_interface.py
from mmarl.framework.core.override import override_candidate

@override_candidate(MultiWalkerEnvInterface)
class MyCustomInterface(MultiWalkerEnvInterface):
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        args["custom"]["env_override"] = MyCustomEnv
        return self._create_environments_with_args(args)
```

#### 步骤 7：创建 OverrideConfig

```python
# overrides/__init__.py
from mmarl.framework.core.override import OverrideConfig
from .custom_interface import MyCustomInterface

class MyExpOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        self.register(MultiWalkerEnvInterface, MyCustomInterface)
```

#### 步骤 8：在 Entrypoint 中启用

```python
# entrypoint.py
from .overrides import MyExpOverrideConfig

class TrainEntrypoint(BaseTrainEntrypoint):
    def __init__(self, experiment):
        override_cfg = MyExpOverrideConfig()
        override_cfg.configure()
        super().__init__(experiment)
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

## 🙋 常见问题

### Q: 为什么要分两个包（MMARL 和 MMARL_custom）？

**A**: 
- **MMARL** 是稳定的核心框架，提供抽象层和基础设施
- **MMARL_custom** 是用户实验层，包含具体实验配置，变化频繁
- 分离设计让框架升级不影响用户实验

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

### Q: 快照机制包含哪些内容？

**A**: 
- `customized_env_snapshot/` - 完整的 customized_env 目录（含 overrides）
- `config_snapshot.py` - 运行时的配置文件
- `logs/` 符号链接 - 指向 results 目录，方便访问

### Q: 如何在不修改框架的前提下扩展功能？

**A**: 使用 Override 机制：
1. 在 `overrides/` 目录创建自定义组件
2. 使用 `@override_candidate` 装饰器标记
3. 创建 `OverrideConfig` 并注册
4. 在 Entrypoint 中调用 `configure()`
