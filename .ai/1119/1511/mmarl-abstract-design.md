# MMARL 抽象设计文档

**创建时间**: 2024-11-19 15:11  
**版本**: v1.0  
**状态**: 设计完成，待实现

---

## 目录

1. [概述](#概述)
2. [设计目标与原则](#设计目标与原则)
3. [核心抽象层](#核心抽象层)
4. [MultiWalker 实现](#multiwalker-实现)
5. [使用指南](#使用指南)
6. [架构决策记录](#架构决策记录)

---

## 概述

本文档描述了 MMARL（Multi-Agent Reinforcement Learning）框架的抽象设计，旨在解决传统强化学习代码架构中的以下问题：

1. **环境逻辑高度耦合**：环境模拟、场景设计、奖励计算、指标测算全部耦合在一个单独的文件里，数百到上千行
2. **配置缺乏类型检查**：所有配置都是 YAML，没有结构检查，没有类型检查，特殊的场景有特殊配置只能手动输入
3. **缺乏灵活的测试支持**：只实现了基于 runner 的批量 eval pipeline，对于更复杂的自定义测试和检测完全不支持

MMARL 通过以下方式解决这些问题：

- **基于 Enum + 类引用的选择机制**：替代字符串 + dict 映射，提升写时查错能力
- **强类型的配置类**：使用 Python dataclass 替代 YAML，提供类型检查和结构验证
- **模块化的组件设计**：将 Metric、Event、Playbook 从环境中解耦，支持灵活组合

---

## 设计目标与原则

### 核心目标

1. **完全复用 HARL 现有的 runner 训练/评估流程**，不再额外引入 EnvSimulator 类
2. **用多字段 Enum + 直接类引用**取代基于字符串和 dict 的 env/algo 选择
3. **实验入口放在 `sources/{proj_name}/experiments/MMDD/hhmm/` 下**，Entrypoint 通过 ConfigClass → Enum → HARL runner 串起整条链路
4. **Metrics 通过 HARL logger 的 hook 机制挂载**，Events/Playbooks 通过 env wrapper 实现

### 设计原则

1. **好品味（Good Taste）**：

   - 消除特殊情况，而不是增加 if/else 判断
   - 结构设计应让边界情况自然融入常规逻辑
   - 如果一个逻辑里出现了三个以上分支，立刻停下，重构数据结构

2. **实用主义**：

   - 代码必须解决真实存在的问题，而不是假设中的威胁
   - 永远先写能跑的最简单实现，再考虑扩展和优化

3. **简洁执念**：
   - 函数要短小，只做一件事并做到极致
   - 超过 3 层缩进，说明设计错误，必须重构
   - 任何函数超过 20 行，必须停下来问自己："我是不是做错了？"

---

## 核心抽象层

### 1. EnvId：环境选择枚举

**位置**: `packages/MMARL/mmarl/framework/core/env_id.py`

**设计**：多字段 Enum，包含：

- `value`: HARL 旧世界的 `env_name` 字符串，用于兼容
- `raw_env_cls`: HARL 原始环境类（可选）
- `interface_factory`: MMARL interface 工厂函数（可选）

**示例**：

```python
class EnvId(str, Enum):
    PETTINGZOO_MW = ("pettingzoo_mw", PettingZooMWEnv, None)
    MULTIWALKER_MM = ("pettingzoo_mw", None, MultiWalkerEnvInterface.from_config)
```

**使用**：

```python
env_id = EnvId.PETTINGZOO_MW
env_name = env_id.harl_name  # 获取 HARL 兼容字符串
env = build_env(env_id, env_cfg)  # 使用工厂函数构造环境
```

### 2. AlgoId：算法选择枚举

**位置**: `packages/MMARL/mmarl/framework/core/algo_id.py`

**设计**：多字段 Enum，包含：

- `value`: HARL 旧世界的 `algo_name` 字符串
- `runner_cls`: 直接引用 HARL 的 runner 类（延迟导入）

**示例**：

```python
class AlgoId(str, Enum):
    MAPPO = ("mappo", "OnPolicyMARunner")
    HAPPO = ("happo", "OnPolicyHARunner")
    MADDPG = ("maddpg", "OffPolicyMARunner")
```

**使用**：

```python
algo_id = AlgoId.MAPPO
runner = algo_id.runner_cls(harl_cfg, ...)  # 直接使用类引用
```

**关键决策**：

- 不使用 `RunnerKind` 枚举和推导函数，直接将 runner 类写在 Enum 里
- 这样可以在编写时获得类型检查能力，避免字符串拼写错误

### 3. 配置类层次结构

#### BaseEnvConfig

**位置**: `packages/MMARL/mmarl/framework/core/configs.py`

**职责**：承载所有环境侧配置

- `env_parameters`: 环境本身的结构参数
- `metric_cfgs: list[MetricSpec]`: 该环境下启用的 metric 及其参数
- `playbook_cfgs: list[PlaybookConfig]`: 每个 playbook 对应一组事件脚本

**方法**：

- `to_harl_env_args() -> dict[str, Any]`: 转换为 HARL 期望的 env_args 结构

#### BaseAlgoConfig

**职责**：承载所有算法/训练侧配置

- `seed`, `n_threads`, `total_steps`: 训练控制参数
- `lr`, `batch_size`, `gamma`: 算法超参

**方法**：

- `to_harl_algo_args() -> dict[str, Any]`: 转换为 HARL 期望的 algo 配置结构

#### ExperimentConfig

**职责**：顶层组合体，只负责组合

- `env_id: EnvId`
- `env_cfg: BaseEnvConfig`
- `algo_id: AlgoId`
- `algo_cfg: BaseAlgoConfig`

**方法**：

- `build_env() -> Any`: 构造环境实例
- `build_runner(mode, env) -> Any`: 构造 runner 实例

**关键决策**：

- Metric/Event/Playbook 完全归属到 `env_cfg`，不在顶层出现
- Seed/n_threads 等训练参数归属到 `algo_cfg`

### 4. Metric 抽象

**位置**: `packages/MMARL/mmarl/framework/core/metrics.py`

**BaseMetric**：定义 metric hook 接口

- `on_step(log_dict: dict[str, Any]) -> None`
- `on_episode_end(episode_stats: dict[str, Any]) -> None`
- `result() -> dict[str, float | Any]`

**MetricSpec**：描述一个 metric 的配置

- `name: str`: 逻辑名称
- `impl_cls: type[BaseMetric]`: 具体实现类（可来自框架或 override）
- `params: dict[str, Any]`: 构造参数

**集成方式**：

- Metric 通过 HARL `logger` 的 hook 机制注入
- env 通过在 `infos` 中写入结构化字段为 metric 提供原材料

### 5. Event/Playbook 抽象

**位置**:

- `packages/MMARL/mmarl/framework/core/events.py`
- `packages/MMARL/mmarl/framework/core/playbooks.py`

**BaseEvent**：定义 event hook 接口

- `on_reset(env, ctx) -> None`
- `before_step(env, actions, ctx) -> None`
- `after_step(env, transition, ctx) -> None`

**EventSpec**：描述一个 event 的配置

- `name: str`
- `impl_cls: type[BaseEvent]`
- `params: dict[str, Any]`

**PlaybookConfig**：描述一个 playbook（一组 event 的组合）

- `name: str`
- `events: list[EventSpec]`

**集成方式**：

- 通过 `EventfulEnvWrapper` 包装底层 env，在 reset/step 周围调用 event hook
- runner 仍然只感知到"一个普通 env"，但环境内部按脚本运行

### 6. Entrypoint 基类

**位置**: `packages/MMARL/mmarl/framework/core/entrypoint_base.py`

**BaseEntrypoint**：提供公共方法

- `_build_env()`: 封装 `experiment.build_env()`
- `_build_runner(mode, env)`: 封装 `experiment.build_runner(mode, env)`
- `_run_mode(mode)`: 根据字符串调用 `runner.run()/eval()/render()`
- `_setup_results_dir()`: 创建/管理 `results/` 目录
- `run(mode)`: 统一入口，完成 env/runner 构建与执行

**使用方式**：

```python
class ExperimentEntrypoint(BaseEntrypoint):
    def __init__(self):
        super().__init__(experiment=experiment)
```

---

## MultiWalker 实现

### 1. MultiWalkerEnvConfig

**位置**: `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/config.py`

**继承自**: `BaseEnvConfig`

**包含的参数**：

- **基础参数**：`n_walkers`, `max_cycles`, `terrain_length`, `position_noise`, `angle_noise`
- **奖励参数**：`forward_reward`, `terminate_reward`, `fall_reward`, `shared_reward`
- **自定义参数**：`scenario` ("default", "move"), `use_angle_reward`, `talk`, `is_eval`
- **扰动参数**：`friction_disturb_enabled`, `motor_disturb_enabled`, `package_mass_disturb_enabled` 等
- **move scenario 特定**：`reward_factor`

**实现的方法**：

- `to_harl_env_args() -> dict[str, Any]`: 转换为 HARL 期望的配置结构

### 2. MultiWalker Event 类

**位置**: `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/events.py`

**实现的 Event**：

1. **SpeedChangeEvent**: 在指定步数时改变目标速度（适用于 move scenario）
2. **FrictionChangeEvent**: 在指定步数时改变地面摩擦系数
3. **PackageMassChangeEvent**: 在指定步数时改变包裹质量
4. **WalkerParalyzeEvent**: 在指定步数时使某个 walker 瘫痪（停止动作）

所有 Event 都继承自 `BaseEvent`，实现了标准的 hook 接口。

### 3. MultiWalker Playbook 工厂函数

**位置**: `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/playbooks.py`

**提供的工厂函数**：

1. `create_speed_test_playbook(trigger_step, new_target_v)`: 速度测试 playbook
2. `create_friction_test_playbook(trigger_step, new_friction)`: 摩擦测试 playbook
3. `create_package_mass_test_playbook(trigger_step, new_mass)`: 包裹质量测试 playbook
4. `create_walker_paralyze_playbook(trigger_step, walker_idx)`: walker 瘫痪测试 playbook
5. `create_combined_stress_test_playbook(...)`: 组合压力测试 playbook（包含多个事件）

---

## 使用指南

### 1. 创建实验配置

在 `sources/{proj_name}/experiments/MMDD/hhmm/configClass/exp_config.py` 中：

```python
from mmarl.framework.core import EnvId, AlgoId, ExperimentConfig, BaseAlgoConfig
from mmarl.framework.envs.multiwalker.mmarl import (
    MultiWalkerEnvConfig,
    create_speed_test_playbook,
)

class MyMultiWalkerEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        self.scenario = "move"
        self.max_cycles = 500
        self.n_walkers = 3
        self.reward_factor = 1.0

        # 添加 playbook
        self.playbook_cfgs = [
            create_speed_test_playbook(trigger_step=100, new_target_v=0.5),
        ]

class MyAlgoConfig(BaseAlgoConfig):
    def __init__(self):
        super().__init__()
        self.seed = 0
        self.n_threads = 1
        self.total_steps = 1000000

    def to_harl_algo_args(self) -> dict:
        return {
            "seed": {"seed": self.seed},
            "train": {
                "n_rollout_threads": self.n_threads,
                "num_env_steps": self.total_steps,
            },
            # ...
        }

experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=MyMultiWalkerEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=MyAlgoConfig(),
)
```

### 2. 创建 Entrypoint

在 `sources/{proj_name}/experiments/MMDD/hhmm/Entrypoint.py` 中：

```python
from mmarl.framework.core.entrypoint_base import BaseEntrypoint
from configClass.exp_config import experiment

class ExperimentEntrypoint(BaseEntrypoint):
    def __init__(self):
        super().__init__(experiment=experiment)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="train", choices=["train", "eval", "render"])
    args = parser.parse_args()

    ep = ExperimentEntrypoint()
    ep.run(mode=args.mode)
```

### 3. 自定义 Event/Metric（可选）

在 `sources/{proj_name}/experiments/MMDD/hhmm/overrides/custom_events.py` 中：

```python
from mmarl.framework.core.env.events import BaseEvent

class DebugEvent(BaseEvent):
    def on_reset(self, env, ctx):
        print("Reset called")
    def before_step(self, env, actions, ctx):
        pass
    def after_step(self, env, transition, ctx):
        pass
```

然后在 `configClass/exp_config.py` 中引用：

```python
from overrides.custom_events import DebugEvent
from mmarl.framework.core.env.events import EventSpec
from mmarl.framework.core.env.playbooks import PlaybookConfig

experiment.env_cfg.playbook_cfgs = [
    PlaybookConfig(
        name="debug",
        events=[EventSpec(name="debug", impl_cls=DebugEvent, params={})],
    ),
]
```

---

## 架构决策记录

### ADR-1: 使用多字段 Enum 而非字符串 + dict

**决策**：使用多字段 Enum（`EnvId`, `AlgoId`）替代字符串 + dict 映射

**理由**：

- 提升写时查错能力：IDE 可以自动补全，类型检查可以发现错误
- 消除魔法字符串：所有选择都在 Enum 中明确定义
- 支持直接类引用：未来可以直接使用类引用，不再需要 registry

**影响**：

- 需要维护 Enum 定义，但避免了分散的 dict 映射
- 新增环境/算法时需要在 Enum 中添加一项

### ADR-2: Metric/Event 归属到 env_cfg

**决策**：将 Metric 和 Event/Playbook 配置归属到 `BaseEnvConfig`，而非顶层 `ExperimentConfig`

**理由**：

- Metric 和 Event 是环境相关的概念，应该与环境配置放在一起
- 符合"环境侧"和"算法侧"的清晰划分

**影响**：

- `ExperimentConfig` 结构更简洁
- 环境配置类需要管理 metric 和 playbook

### ADR-3: 不引入 EnvSimulator 类

**决策**：完全复用 HARL 现有的 runner 训练/评估流程，不额外引入 EnvSimulator

**理由**：

- HARL 已经有完整的 runner 体系，重复造轮子会增加复杂度
- runner 已经提供了足够的控制流能力

**影响**：

- Entrypoint 需要直接与 HARL runner 交互
- Metric 需要通过 logger hook 机制注入

### ADR-4: Entrypoint 作为基类

**决策**：将 Entrypoint 设计为基类，每个实验只需定义极薄的子类

**理由**：

- 所有实验共享同一套入口逻辑（env/runner 构造、results 目录管理等）
- 避免重复代码
- 如需扩展特殊行为，只需覆写少量方法

**影响**：

- 实验侧代码更简洁
- 框架需要提供完整的基类实现

### ADR-5: override 目录作为本地实验类容器

**决策**：override 目录只作为"本地实验类实现"的容器，不设计通用 patch 机制

**理由**：

- 简单直接：实验可以直接定义自定义类，无需复杂的 patch 机制
- 灵活性：可以引用框架类或本地类，通过 EventSpec/MetricSpec 的 `impl_cls` 字段选择

**影响**：

- 实验侧可以灵活扩展，但需要手动管理类引用
- 不提供自动的配置覆写机制

---

## 文件结构

```
packages/MMARL/mmarl/framework/
├── core/                          # 核心抽象层
│   ├── env_id.py                 # EnvId 枚举
│   ├── algo_id.py                # AlgoId 枚举
│   ├── configs.py                 # 配置类（BaseEnvConfig, BaseAlgoConfig, ExperimentConfig）
│   ├── metrics.py                 # Metric 抽象
│   ├── events.py                  # Event 抽象
│   ├── playbooks.py               # Playbook 抽象
│   ├── env_wrapper.py             # EventfulEnvWrapper
│   ├── entrypoint_base.py         # BaseEntrypoint
│   └── __init__.py
│
└── envs/
    └── multiwalker/
        ├── harl/
        │   └── multiwalker_interface.py
        └── mmarl/                 # MultiWalker MMARL 实现
            ├── config.py          # MultiWalkerEnvConfig
            ├── events.py          # MultiWalker Event 类
            ├── playbooks.py       # MultiWalker Playbook 工厂函数
            └── __init__.py

sources/{proj_name}/experiments/MMDD/hhmm/
├── configClass/
│   └── exp_config.py              # 实验配置（继承 MultiWalkerEnvConfig）
├── overrides/                     # 本地实验类（可选）
│   ├── custom_events.py
│   └── custom_metrics.py
├── results/                       # 运行时输出目录
├── Entrypoint.py                  # 实验入口点（继承 BaseEntrypoint）
└── README.md
```

---

## 后续工作

1. **完善 MultiWalkerEnvInterface 的工厂函数**：在 `EnvId` 中填入 `interface_factory`
2. **实现 Metric 的具体类**：为 multiwalker 定义核心 metric（angle/v_deviation 等）
3. **完善 HARL runner 集成**：确保 `ExperimentConfig.build_runner()` 能正确构造 HARL runner
4. **实现 logger hook 机制**：在 HARL logger 中添加 metric hook 支持
5. **测试与验证**：创建完整的实验示例，验证整个流程

---

## 参考

- [HARL Runner Registry](../packages/HARL/harl/runners/__init__.py)
- [MultiWalker Interface](../packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py)
- [示例实验配置](../sources/demo_experiment/experiments/demo/0000/configClass/exp_config.py)
