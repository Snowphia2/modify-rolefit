# MMARL 框架架构图

## 整体架构概览

```
┌─────────────────────────────────────────────────────────────────┐
│                         MMARL Framework                         │
│                    (packages/MMARL/mmarl/framework/)            │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ├─────────────────────────────────────┐
                              │                                     │
                    ┌─────────▼─────────┐              ┌────────────▼─────────┐
                    │   Core Layer      │              │   Env Implementations │
                    │   (core/)         │              │   (envs/)            │
                    └─────────┬─────────┘              └────────────┬─────────┘
                              │                                     │
                              │                                     │
        ┌──────────────────────┼──────────────────────┐             │
        │                      │                      │             │
┌───────▼────────┐  ┌──────────▼──────────┐  ┌───────▼────────┐    │
│  Config Layer  │  │   Env Abstraction   │  │  Entrypoint   │    │
│                │  │                     │  │                │    │
│ - EnvId        │  │ - BaseMMARLEnv      │  │ - BaseEntry    │    │
│ - AlgoId       │  │   Interface         │  │   point        │    │
│ - BaseEnvConfig│  │ - EnvId              │  │                │    │
│ - BaseAlgoConfig│ │ - EventfulEnvWrapper│  │                │    │
│ - Experiment   │  │ - BaseEvent         │  │                │    │
│   Config       │  │ - BasePlaybook      │  │                │    │
│                │  │ - BaseMetric        │  │                │    │
└────────────────┘  └─────────────────────┘  └────────────────┘    │
                                                                   │
                    ┌──────────────────────────────────────────────┘
                    │
        ┌───────────▼────────────┐
        │  MultiWalker Env      │
        │  (envs/multiwalker/)  │
        │                        │
        │  - harl/              │
        │    └─ multiwalker_    │
        │       interface.py    │
        │                        │
        │  - mmarl/             │
        │    ├─ config.py       │
        │    ├─ events/         │
        │    └─ playbooks/      │
        └────────────────────────┘
```

## 核心目录结构

```
packages/MMARL/mmarl/framework/
├── core/                          # 核心抽象层
│   ├── __init__.py                # 统一导出入口
│   ├── algo_id.py                 # 算法标识符枚举 (AlgoId)
│   ├── configs.py                 # 配置类 (BaseEnvConfig, BaseAlgoConfig, ExperimentConfig)
│   ├── entrypoint_base.py         # Entrypoint 基类
│   │
│   └── env/                       # 环境相关抽象（统一在 env/ 下）
│       ├── __init__.py            # 环境相关统一导出
│       ├── base_mmarl_env_interface.py  # 环境接口基类
│       ├── env_id.py              # 环境标识符枚举 (EnvId)
│       ├── env_wrapper.py         # EventfulEnvWrapper
│       │
│       ├── events/                # Event 抽象
│       │   ├── __init__.py
│       │   └── base_event.py     # BaseEvent, EventSpec
│       │
│       ├── playbooks/             # Playbook 抽象
│       │   ├── __init__.py
│       │   └── base_playbook.py  # BasePlaybook, PlaybookConfig
│       │
│       └── metrics/               # Metric 抽象
│           ├── __init__.py
│           └── base_metric.py    # BaseMetric, MetricSpec
│
└── envs/                          # 环境实现
    └── multiwalker/
        ├── harl/                  # HARL 接口封装
        │   └── multiwalker_interface.py
        └── mmarl/                 # MMARL 实现
            ├── config.py          # MultiWalkerEnvConfig
            ├── events/            # MultiWalker Event 实现
            │   ├── speed_change_event.py
            │   ├── friction_change_event.py
            │   ├── package_mass_change_event.py
            │   └── walker_paralyze_event.py
            └── playbooks/         # MultiWalker Playbook 实现
                ├── speed_test_playbook.py
                ├── friction_test_playbook.py
                ├── package_mass_test_playbook.py
                ├── walker_paralyze_playbook.py
                ├── combined_stress_test_playbook.py
                └── uphill_playbook.py
```

## 实验目录结构

```
sources/{proj_name}/experiments/MMDD/hhmm/
├── configClass/
│   └── exp_config.py              # 实验配置（继承 MultiWalkerEnvConfig）
├── overrides/                     # 本地实验类（可选）
│   ├── custom_events.py
│   └── custom_metrics.py
├── results/                       # 运行时输出目录（自动创建）
├── Entrypoint.py                  # 实验入口点（继承 BaseEntrypoint）
└── README.md
```

## 核心类关系图

```
┌─────────────────────────────────────────────────────────────┐
│                    ExperimentConfig                        │
│  ┌──────────────┐         ┌──────────────┐                │
│  │   env_id     │         │   algo_id    │                │
│  │  (EnvId)     │         │  (AlgoId)    │                │
│  └──────┬───────┘         └──────┬───────┘                │
│         │                        │                         │
│  ┌──────▼──────────┐    ┌────────▼──────────┐            │
│  │   env_cfg       │    │   algo_cfg         │            │
│  │ (BaseEnvConfig) │    │ (BaseAlgoConfig)   │            │
│  │                 │    │                    │            │
│  │ - metric_cfgs   │    │ - seed             │            │
│  │ - playbook_cfgs │    │ - n_threads        │            │
│  └─────────────────┘    │ - lr, batch_size  │            │
│                         └────────────────────┘            │
└─────────────────────────────────────────────────────────────┘
         │
         │ build_env()
         ▼
┌─────────────────────────────────────────────────────────────┐
│              BaseMMARLEnvInterface                         │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  surface_env: 能够被直接用于和harl通信的env         │   │
│  │  root_env: 能直接操作模拟器的env（包含各种模拟信息）│   │
│  └──────────────────────────────────────────────────────┘   │
│                                                             │
│  + step() -> (obs, share_obs, rewards, dones, infos, ...)  │
│  + reset() -> (obs, share_obs, action_available)           │
│  + close(), render(), seed()                               │
└─────────────────────────────────────────────────────────────┘
         ▲
         │
         │ 包装（如果有 playbook）
         │
┌────────▼────────────────────────────────────────────────────┐
│              EventfulEnvWrapper                             │
│                                                             │
│  - _events: list[BaseEvent]                                │
│  - _playbooks: list[BasePlaybook]                          │
│                                                             │
│  step() 流程:                                               │
│    1. 调用所有 event.before_step()                         │
│    2. 调用所有 playbook.custom_playbook_before_step()      │
│    3. 调用 base_env.step()                                 │
│    4. 调用所有 event.after_step()                          │
│    5. 调用所有 playbook.custom_playbook_after_step()      │
└─────────────────────────────────────────────────────────────┘
```

## 配置层次结构

```
ExperimentConfig
├── env_id: EnvId
│   └── PETTINGZOO_MW = ("pettingzoo_mw", raw_env_cls, interface_factory)
│
├── env_cfg: BaseEnvConfig
│   ├── metric_cfgs: list[MetricSpec]
│   │   └── MetricSpec(name, impl_cls, params)
│   │
│   └── playbook_cfgs: list[PlaybookConfig]
│       └── PlaybookConfig(
│           name,
│           events: list[EventSpec],
│           config_override: Callable,
│           playbook_cls: type[BasePlaybook]
│       )
│
├── algo_id: AlgoId
│   └── MAPPO = ("mappo", OnPolicyMARunner)
│
└── algo_cfg: BaseAlgoConfig
    ├── seed, n_threads, total_steps
    └── lr, batch_size, gamma, ...
```

## 数据流图

```
┌──────────────┐
│  Entrypoint  │
│   .run()     │
└──────┬───────┘
       │
       │ 1. experiment.build_env()
       ▼
┌─────────────────────────────────────┐
│  ExperimentConfig.build_env()       │
│                                     │
│  for playbook_cfg in playbook_cfgs: │
│      env_cfg = playbook_cfg         │
│          .config_override(env_cfg)  │
│                                     │
│  base_env = build_env(env_id, cfg) │
│                                     │
│  if playbook_cfgs:                 │
│      return EventfulEnvWrapper(...) │
└──────────────┬──────────────────────┘
               │
               │ 2. experiment.build_runner(mode, env)
               ▼
┌─────────────────────────────────────┐
│  ExperimentConfig.build_runner()    │
│                                     │
│  runner_cls = algo_id.runner_cls   │
│  return runner_cls(**harl_cfg)     │
└──────────────┬──────────────────────┘
               │
               │ 3. runner.run() / runner.eval() / runner.render()
               ▼
┌─────────────────────────────────────┐
│  HARL Runner                        │
│  (OnPolicyMARunner / etc.)         │
│                                     │
│  - 训练循环                         │
│  - 调用 env.step() / env.reset()   │
│  - 记录 metrics（通过 logger hook） │
└─────────────────────────────────────┘
```

## 关键设计原则

### 1. 环境抽象层（core/env/）

所有环境相关的抽象都统一放在 `core/env/` 目录下：
- **BaseMMARLEnvInterface**: 环境接口基类，定义标准 API
- **EnvId**: 环境标识符枚举，支持多字段（harl_name, raw_env_cls, interface_factory）
- **EventfulEnvWrapper**: 环境包装器，注入 Event/Playbook 逻辑
- **BaseEvent / EventSpec**: Event 抽象，用于脚本化场景
- **BasePlaybook / PlaybookConfig**: Playbook 抽象，支持配置覆写和自定义流程
- **BaseMetric / MetricSpec**: Metric 抽象，通过 logger hook 注入

### 2. 配置层次

- **ExperimentConfig**: 顶层组合体，只负责组合 env_id/env_cfg 和 algo_id/algo_cfg
- **BaseEnvConfig**: 环境侧配置，包含 metric_cfgs 和 playbook_cfgs
- **BaseAlgoConfig**: 算法侧配置，包含 seed、n_threads、超参等

### 3. 类型安全

- 使用 `Enum` 替代字符串 + dict 映射
- `EnvId` 和 `AlgoId` 直接包含类引用，提供写时查错能力
- 使用 `TYPE_CHECKING` 避免循环依赖

### 4. 模块化设计

- Event、Playbook、Metric 从环境中解耦
- 通过 wrapper 机制注入，不修改底层环境
- 支持实验级别的 override，无需修改框架代码

## 使用示例

```python
# sources/demo_experiment/experiments/demo/0000/configClass/exp_config.py

from mmarl.framework.core import (
    EnvId, AlgoId, ExperimentConfig, BaseAlgoConfig
)
from mmarl.framework.envs.multiwalker.mmarl import (
    MultiWalkerEnvConfig,
    create_uphill_playbook,
)

class MyMultiWalkerEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        self.scenario = "move"
        self.playbook_cfgs = [
            create_uphill_playbook(angle=10.0, length=50),
        ]

class MyAlgoConfig(BaseAlgoConfig):
    def __init__(self):
        super().__init__()
        self.seed = 0
        self.n_threads = 1

experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=MyMultiWalkerEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=MyAlgoConfig(),
)
```

```python
# sources/demo_experiment/experiments/demo/0000/Entrypoint.py

from mmarl.framework.core import BaseEntrypoint
from configClass.exp_config import experiment

class ExperimentEntrypoint(BaseEntrypoint):
    def __init__(self):
        super().__init__(experiment=experiment)

if __name__ == "__main__":
    ep = ExperimentEntrypoint()
    ep.run(mode="train")
```

## 与 HARL 的集成

```
MMARL Framework
    │
    │ 通过 EnvId.harl_name 获取 HARL 兼容字符串
    │ 通过 AlgoId.runner_cls 直接引用 HARL Runner 类
    │
    ▼
HARL (packages/HARL/)
    │
    ├── harl/runners/
    │   ├── OnPolicyMARunner
    │   ├── OffPolicyMARunner
    │   └── ...
    │
    └── harl/envs/pettingzoo_mw/
        └── PettingZooMWEnv
```

## 总结

MMARL 框架的核心设计理念：

1. **统一抽象**: 所有环境相关抽象集中在 `core/env/` 目录
2. **类型安全**: 使用 Enum + 类引用替代字符串映射
3. **模块化**: Event/Playbook/Metric 从环境中解耦
4. **可扩展**: 支持实验级别的 override，无需修改框架
5. **HARL 兼容**: 保持与 HARL 的兼容性，复用现有 Runner

