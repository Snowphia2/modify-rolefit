# 创建 MMARL 实验配置

快速创建标准化的 MMARL 实验目录结构和配置文件。

## 核心原则

**最小化显式配置**：只设置与默认值不同的参数，其余使用默认值。

这遵循 Linus 的代码哲学："好代码就是不需要例外的代码"。通过只显式设置关键差异，代码更简洁、更易维护。

## 使用方法

### 方式一：提供结构化配置信息

在聊天框中输入配置信息，格式如下：

```
实验名称: <experiment_name>
描述: <description>
环境类型: <scenario>  # default/move/raw/其他
地形配置: <terrain_config>  # 如: [{"type": "terrain", "length": 600}]
gamma: <gamma_value>  # 如: 0.99
算法: <algorithm>  # MAPPO/HAPPO/HASAC
是否需要默认Metrics: <yes/no>
是否需要Playbooks: <yes/no>
其他配置: <additional_config>  # 可选
```

### 方式二：提供配置 JSON（推荐）

直接提供完整的配置 JSON（如从 wandb 或配置文件），AI 会自动：

1. 分析配置，提取与默认值不同的关键参数
2. 只显式设置关键差异
3. 在代码中注释说明哪些参数使用默认值

示例：

```
/create-experiment

@config.yaml:1-50 + {配置 JSON}
```

## 配置分析流程

当提供复杂配置时，AI 会执行以下分析：

### 1. 查看默认值

AI 会查询以下文件的默认值：

- **环境配置默认值**: `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/config.py`
  - `MultiWalkerEnvConfig` 类的字段默认值
- **算法配置默认值**: `packages/MMARL/mmarl/framework/core/algo_configs.py`
  - `BaseMAPPOAlgoConfig`, `BaseHAPPOAlgoConfig`, `BaseHASACAlgoConfig` 的默认值
  - `PPOParamConfig`, `SACParamConfig` 的默认值
  - `ModelConfig` 的默认值

### 2. 对比配置差异

对比用户配置与默认值，识别需要显式设置的参数：

| 参数 | 用户配置值 | 默认值 | 是否需要显式设置 |
|------|-----------|--------|----------------|
| `terminate_reward` | `-10.0` | `-100.0` | ✅ 是 |
| `max_cycles` | `1000` | `500` | ✅ 是 |
| `n_walkers` | `3` | `3` | ❌ 否（使用默认值）|
| `gamma` | `0.999` | `0.99` | ✅ 是 |

### 3. 生成最小化配置

只显式设置与默认值不同的参数，其余使用默认值。

## 默认值参考表

### MultiWalkerEnvConfig 默认值

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `n_walkers` | `3` | 智能体数量 |
| `position_noise` | `1e-3` | 位置噪声 |
| `angle_noise` | `1e-3` | 角度噪声 |
| `forward_reward` | `1.0` | 前进奖励系数 |
| `terminate_reward` | `-100.0` | 终止奖励 |
| `fall_reward` | `-10.0` | 跌倒奖励 |
| `shared_reward` | `True` | 是否共享奖励 |
| `terminate_on_fall` | `True` | 跌倒时是否终止 |
| `remove_on_fall` | `False` | 跌倒时是否移除 |
| `terrain_length` | `200` | 地形长度 |
| `max_cycles` | `500` | 最大周期数 |
| `scenario` | `"default"` | 场景类型 |
| `use_angle_reward` | `False` | 是否使用角度奖励 |
| `talk` | `False` | 是否启用通信 |
| `reward_factor` | `None` | 奖励因子（move scenario 使用）|
| `disturbs` | 全部 `False` | 所有扰动都禁用 |

### BaseMAPPOAlgoConfig 默认值

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `model.lr` | `0.001` | 学习率（注意：ModelConfig 默认是 0.0005）|
| `algo.gamma` | `0.99` | 折扣因子 |
| `algo.ppo_epoch` | `10` | PPO 更新轮数 |
| `algo.actor_num_mini_batch` | `1` | Actor mini-batch 数量 |
| `algo.share_param` | `True` | 是否共享参数 |
| `algo.fixed_order` | `True` | 是否固定顺序 |

### PPOParamConfig 默认值

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `ppo_epoch` | `10` | PPO 更新轮数 |
| `critic_epoch` | `5` | Critic 更新轮数 |
| `clip_param` | `0.2` | Clip 参数 |
| `actor_num_mini_batch` | `1` | Actor mini-batch 数量 |
| `critic_num_mini_batch` | `1` | Critic mini-batch 数量 |
| `entropy_coef` | `0.01` | 熵系数 |
| `value_loss_coef` | `1` | 价值损失系数 |
| `gamma` | `0.99` | 折扣因子 |
| `gae_lambda` | `0.95` | GAE lambda |

### ModelConfig 默认值

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `lr` | `0.0005` | 学习率 |
| `critic_lr` | `0.0005` | Critic 学习率 |
| `hidden_sizes` | `[128, 128]` | 隐藏层大小 |

## 生成内容

在 `sources/demo_experiment/experiments/<experiment_name>/` 目录下生成：

```
<experiment_name>/
├── __init__.py                 # 包初始化，包含实验描述
├── config_class/
│   ├── __init__.py            # 配置类包初始化
│   └── exp_config.py          # 环境配置、算法配置、实验配置实例
├── train.py                    # ✅ 训练入口点（使用 BaseTrainEntrypoint）
├── eval.py                     # ✅ 评估入口点（使用 BaseEvalEntrypoint）
└── README.md                  # 使用说明文档（包含配置对比表）
```

如果需要 overrides，还会生成：

```
<experiment_name>/
├── overrides/
│   ├── __init__.py
│   ├── custom_playbooks.py   # 自定义 Playbook（可选）
│   ├── custom_metrics.py     # 自定义 Metric（可选）
│   └── custom_events.py      # 自定义 Event（可选）
```

## 配置模板

### train.py

```python
"""
<experiment_name> 训练入口点

继承 BaseTrainEntrypoint，提供标准的训练入口逻辑。
"""

from mmarl.framework.core.train_entrypoint import BaseTrainEntrypoint
from .config_class.exp_config import train_experiment


class TrainEntrypoint(BaseTrainEntrypoint):
    """
    <experiment_name> 训练入口点

    使用 BaseTrainEntrypoint 的标准逻辑，无需额外实现。
    """

    def __init__(self):
        """初始化训练入口点"""
        super().__init__(train_experiment)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：训练模式
    # ============================================================
    # 支持 --exp-name 参数
    TrainEntrypoint.cli_entrypoint()
```

### eval.py

```python
"""
<experiment_name> 评估入口点

继承 BaseEvalEntrypoint，提供标准的评估入口逻辑。
"""

from mmarl.framework.core.eval_entrypoint import BaseEvalEntrypoint
from .config_class.exp_config import eval_experiment


class EvalEntrypoint(BaseEvalEntrypoint):
    """
    <experiment_name> 评估入口点

    使用 BaseEvalEntrypoint 的标准逻辑，无需额外实现。
    """

    def __init__(self):
        """初始化评估入口点"""
        super().__init__(eval_experiment)


if __name__ == "__main__":
    # ============================================================
    # 标准 CLI 入口：评估模式
    # ============================================================
    # 支持 --exp-name 和 --checkpoint 参数
    EvalEntrypoint.cli_entrypoint()
```

### 基类导入

```python
from dataclasses import dataclass, field
from typing import Any

from mmarl.framework.core import (
    EnvId,
    AlgoId,
    TrainExperimentConfig,  # ✅ 训练配置
    EvalExperimentConfig,   # ✅ 评估配置
)
from mmarl.framework.core.algo_configs import BaseMAPPOAlgoConfig, PPOParamConfig
from mmarl.framework.core.configs import (
    WandbConfig,
    CheckpointConfig,  # ✅ Checkpoint 配置
    TrainConfig,       # ✅ 训练配置
    EvalConfig,        # ✅ 评估配置
)
from mmarl.framework.core.configs import ModelConfig  # 如需自定义 model
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig
```

### 环境配置类模板（好品味）

```python
class <ExperimentName>EnvConfig(MultiWalkerEnvConfig):
    """
    <experiment_name> 环境配置

    基于配置分析，显式设置与默认值不同的参数。
    """

    def __init__(self):
        super().__init__()
        # ════════════════════════════════════════════════════════════════
        # 需要显式设置的参数（与默认值不同）
        # ════════════════════════════════════════════════════════════════
        self.scenario = "raw"  # 默认: "default"
        self.terminate_reward = -10.0  # 默认: -100.0
        self.max_cycles = 1000  # 默认: 500
        self.terrain_length = 600  # 默认: 200
        self.use_angle_reward = True  # 默认: False

        # ════════════════════════════════════════════════════════════════
        # 使用默认值的参数（无需显式设置）
        # ════════════════════════════════════════════════════════════════
        # n_walkers: 3 (默认值)
        # position_noise: 1e-3 (默认值)
        # angle_noise: 1e-3 (默认值)
        # forward_reward: 1.0 (默认值)
        # fall_reward: -10.0 (默认值)
        # shared_reward: True (默认值)
        # terminate_on_fall: True (默认值)
        # remove_on_fall: False (默认值)
        # talk: False (默认值)
        # disturbs: 所有都是 False (默认值)

        # ════════════════════════════════════════════════════════════════
        # Metrics 配置
        # ════════════════════════════════════════════════════════════════
        self.metric_cfgs = self.get_default_metric_specs()

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        覆写父类方法，添加 terrain_config 配置（如果需要）。
        """
        env_args = super().to_harl_env_args()

        # 如果需要自定义地形配置，可以在这里添加
        # env_args["terrain_config"] = [{"type": "terrain", "length": 600}]

        return env_args
```

### 算法配置类模板（好品味）

```python
@dataclass
class <ExperimentName>AlgoConfig(BaseMAPPOAlgoConfig):
    """
    <experiment_name> 算法配置

    继承 BaseMAPPOAlgoConfig，显式设置与默认值不同的参数。
    """

    model: ModelConfig = field(  # type: ignore[assignment]
        default_factory=lambda: ModelConfig(
            lr=0.0001,  # 默认: 0.0005
        )
    )

    algo: PPOParamConfig = field(  # type: ignore[assignment]
        default_factory=lambda: PPOParamConfig(
            gamma=0.999,  # 默认: 0.99
            ppo_epoch=5,  # 默认: 10
            actor_num_mini_batch=2,  # 默认: 1
            share_param=True,  # 默认值，显式设置以保持清晰
            fixed_order=True,  # 默认值，显式设置以保持清晰
        )
    )
```

### 训练实验配置实例

```python
# ════════════════════════════════════════════════════════════════
# Wandb 配置（训练）
# ════════════════════════════════════════════════════════════════

train_wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-<experiment_name>",
    group="<group_name>",
    tags=["train", "<tag1>", "<tag2>"],
    sync_tensorboard=True,
)

# ════════════════════════════════════════════════════════════════
# 训练实验配置
# ════════════════════════════════════════════════════════════════

train_experiment = TrainExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=<ExperimentName>EnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=<ExperimentName>AlgoConfig(),  # 包含 TrainConfig
    wandb=train_wandb_cfg,
)
```

### 评估实验配置实例

```python
# ════════════════════════════════════════════════════════════════
# Wandb 配置（评估）
# ════════════════════════════════════════════════════════════════

eval_wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-<experiment_name>",
    group="<group_name>",
    tags=["eval", "<tag1>", "<tag2>"],
    sync_tensorboard=True,
)

# ════════════════════════════════════════════════════════════════
# Checkpoint 配置
# ════════════════════════════════════════════════════════════════

checkpoint_cfg = CheckpointConfig(
    # 方式1：从训练实验名自动查找（推荐）
    from_experiment="<train_experiment_name>",  # 如: "sweep_250723_mappo"
    seed=1,  # 可选：指定 seed，None 则自动选择第一个
    
    # 方式2：显式指定路径（备选）
    # path="/path/to/models",
    
    # 方式3：相对路径（备选）
    # relative_path="../../train_experiment/seed-00001/models",
)

# ════════════════════════════════════════════════════════════════
# 评估算法配置（包含 EvalConfig）
# ════════════════════════════════════════════════════════════════

@dataclass
class <ExperimentName>EvalAlgoConfig(BaseMAPPOAlgoConfig):
    """评估算法配置"""
    
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(
            use_eval=True,
            n_eval_rollout_threads=10,
            eval_episodes=20,
        )
    )

# ════════════════════════════════════════════════════════════════
# 评估实验配置
# ════════════════════════════════════════════════════════════════

eval_experiment = EvalExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=<ExperimentName>EvalEnvConfig(),  # 评估专用环境配置（可选）
    algo_id=AlgoId.MAPPO,
    algo_cfg=<ExperimentName>EvalAlgoConfig(),  # 包含 EvalConfig
    checkpoint=checkpoint_cfg,  # ✅ 必须提供 checkpoint 配置
    wandb=eval_wandb_cfg,
)
```

### CheckpointConfig 详解

`CheckpointConfig` 支持三种方式指定 checkpoint，优先级：`path` > `from_experiment` > `relative_path`

```python
# ════════════════════════════════════════════════════════════════
# 方式1：从训练实验名自动查找（推荐，最方便）
# ════════════════════════════════════════════════════════════════
checkpoint_cfg = CheckpointConfig(
    from_experiment="sweep_250723_mappo",  # 训练实验名
    seed=1,  # 可选：指定 seed，None 则自动选择第一个 seed
)
# 自动查找路径：results/{env}/{task}/{algo}/{exp_name}/seed-00001/models/

# ════════════════════════════════════════════════════════════════
# 方式2：显式指定绝对路径
# ════════════════════════════════════════════════════════════════
checkpoint_cfg = CheckpointConfig(
    path="/absolute/path/to/models",
)

# ════════════════════════════════════════════════════════════════
# 方式3：相对路径（相对于 results 目录）
# ════════════════════════════════════════════════════════════════
checkpoint_cfg = CheckpointConfig(
    relative_path="multiwalker/multiwalker/mappo/train_exp/seed-00001/models",
)
```

## 好品味 vs 坏品味

### ❌ 坏品味：重复设置所有参数

```python
class BadConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        # 重复设置所有参数，包括默认值
        self.n_walkers = 3  # 默认值，无需设置
        self.position_noise = 1e-3  # 默认值，无需设置
        self.angle_noise = 1e-3  # 默认值，无需设置
        self.forward_reward = 1.0  # 默认值，无需设置
        self.terminate_reward = -10.0  # 需要设置（与默认值不同）
        self.fall_reward = -10.0  # 默认值，无需设置
        # ... 更多默认值
```

**问题**：

- 代码冗余，难以阅读
- 当默认值改变时，需要更新多处
- 违反了"最小化显式配置"原则

### ✅ 好品味：只设置关键差异

```python
class GoodConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        # ════════════════════════════════════════════════════════════════
        # 需要显式设置的参数（与默认值不同）
        # ════════════════════════════════════════════════════════════════
        self.terminate_reward = -10.0  # 默认: -100.0
        self.max_cycles = 1000  # 默认: 500
        
        # ════════════════════════════════════════════════════════════════
        # 使用默认值的参数（无需显式设置）
        # ════════════════════════════════════════════════════════════════
        # n_walkers: 3 (默认值)
        # position_noise: 1e-3 (默认值)
        # ... 其他默认值
```

**优势**：

- 代码简洁，一目了然
- 当默认值改变时，只需更新显式设置的参数
- 符合"最小化显式配置"原则

## 处理流程

1. **解析配置信息**：从用户输入或 JSON 中提取参数
2. **分析配置差异**：对比用户配置与默认值，识别关键差异
3. **创建目录结构**：创建实验目录和子目录
4. **生成 `__init__.py`**：包初始化文件
5. **生成 `exp_config.py`**：
   - 训练配置：`TrainExperimentConfig` + `TrainConfig`
   - 评估配置：`EvalExperimentConfig` + `EvalConfig` + `CheckpointConfig`
   - 只包含与默认值不同的参数，添加清晰注释
6. **生成 `train.py`**：训练入口点（使用 `BaseTrainEntrypoint`）
7. **生成 `eval.py`**：评估入口点（使用 `BaseEvalEntrypoint`）
8. **生成 `README.md`**：包含配置对比表和使用说明
9. **生成 `overrides/`**（可选）：如果需要自定义组件

## 命名规范

- **实验名称**：小写字母+下划线，如 `gamma999`, `uphill_test`, `sweep_250723_mappo`
- **类名**：PascalCase，如 `Gamma999EnvConfig`, `UphillTestAlgoConfig`
- **文件名**：snake_case，如 `exp_config.py`, `custom_playbooks.py`

## 代码风格

- 使用 dataclass 而非 dict
- 完整的类型注解
- ASCII 风格的分块注释（`════════════════`）
- 中文注释
- 遵循 Linus 的代码哲学：简洁、消除特殊情况、好品味
- **只显式设置与默认值不同的参数**

## 配置参数映射

| 用户输入 | 生成代码 | 说明 |
|---------|---------|------|
| 环境类型: default | `self.scenario = "default"` | 如果与默认值相同，可不设置 |
| 环境类型: move | `self.scenario = "move"` + `self.reward_factor = 1.0` | move scenario 需要 reward_factor |
| 环境类型: raw | `self.scenario = "raw"` | 使用 raw 场景 |
| gamma: 0.999 | `gamma=0.999` in PPOParamConfig | 显式设置（与默认值 0.99 不同）|
| 算法: MAPPO | `BaseMAPPOAlgoConfig` + `share_param=True, fixed_order=True` | 使用 MAPPO 基类默认值 |
| 算法: HAPPO | `BaseHAPPOAlgoConfig` + `share_param=False, fixed_order=False` | 使用 HAPPO 基类默认值 |
| 算法: HASAC | `BaseHASACAlgoConfig` + SACParamConfig | 使用 HASAC 基类默认值 |
| 是否需要默认Metrics: yes | `self.metric_cfgs = self.get_default_metric_specs()` | 调用基类方法 |
| 是否需要默认Metrics: no | `self.metric_cfgs = []` | 空列表 |
| **训练配置** | `TrainExperimentConfig` + `TrainConfig` | 训练专用配置，不包含 checkpoint |
| **评估配置** | `EvalExperimentConfig` + `EvalConfig` + `CheckpointConfig` | 评估专用配置，必须包含 checkpoint |
| checkpoint: from_experiment | `CheckpointConfig(from_experiment="exp_name", seed=1)` | 从训练实验名自动查找（推荐）|
| checkpoint: path | `CheckpointConfig(path="/path/to/models")` | 显式指定绝对路径 |
| checkpoint: relative_path | `CheckpointConfig(relative_path="...")` | 相对路径（相对于 results）|

## 高级特性

### 自定义地形配置

支持多段地形组合：

```python
def to_harl_env_args(self) -> dict[str, Any]:
    env_args = super().to_harl_env_args()
    env_args["terrain_config"] = [
        {"type": "flat", "length": 50},      # 平地 50 步
        {"type": "up", "length": 10, "angle": 15},  # 上坡 10 步，15 度
        {"type": "terrain", "length": 540},  # 随机地形 540 步
    ]
    return env_args
```

### Wandb 集成

自动生成 Wandb 配置（可选）：

```python
wandb_cfg = WandbConfig(
    enabled=True,
    project="mmarl-basin-of-attraction",
    group="<date>_<experiment_name>",
    tags=["<experiment_type>"],
    sync_tensorboard=True,
)
```

## 最佳实践

1. **最小化显式配置**：只设置与默认值不同的参数
2. **清晰注释**：标注哪些参数是显式设置的，哪些使用默认值
3. **配置对比表**：在 README.md 中包含配置对比表，方便理解
4. **消除冗余**：使用基类方法（如 `get_default_metric_specs()`）
5. **类型安全**：使用 dataclass 和完整类型注解
6. **文档完整**：README.md 应包含配置说明和使用方法
7. **命名清晰**：实验名称应反映实验目的
8. **分离训练和评估**：✅ 使用 `train.py` 和 `eval.py` 分离入口点，避免 `if mode == "train"` 判断
9. **Checkpoint 配置**：评估配置必须包含 `CheckpointConfig`，优先使用 `from_experiment` 自动查找
10. **单一职责**：每个入口点只做一件事（训练或评估），符合 Linus 的"好品味"原则

## 错误处理

- 如果实验目录已存在，提示用户是否覆盖
- 如果配置参数缺失，使用默认值并提示
- 如果配置参数冲突，报错并说明原因
- 如果无法确定默认值，查询代码库并提示

## 示例输出

执行命令后，会输出创建的文件列表和关键配置信息：

```
✓ 创建实验目录: sources/demo_experiment/experiments/sweep_250723_mappo/
✓ 创建 __init__.py
✓ 创建 config_class/__init__.py
✓ 创建 config_class/exp_config.py
  - Sweep250723MappoEnvConfig: 
    * 显式设置: scenario=raw, terminate_reward=-10, max_cycles=1000
    * 使用默认值: n_walkers=3, position_noise=1e-3, ...
  - Sweep250723MappoAlgoConfig:
    * 显式设置: gamma=0.999, ppo_epoch=5, lr=0.0001
    * 使用默认值: share_param=True, fixed_order=True, ...
  - train_experiment: TrainExperimentConfig
  - eval_experiment: EvalExperimentConfig
    * checkpoint: from_experiment="sweep_250723_mappo", seed=1
✓ 创建 train.py（使用 BaseTrainEntrypoint）
✓ 创建 eval.py（使用 BaseEvalEntrypoint）
✓ 创建 README.md（包含配置对比表）

实验配置已完成！

运行训练：
  uv run -m sources.demo_experiment.experiments.sweep_250723_mappo.train

运行评估：
  uv run -m sources.demo_experiment.experiments.sweep_250723_mappo.eval
```

## 配置分析示例

### 输入：复杂配置 JSON

```json
{
  "env": {
    "terminate_reward": -10,
    "max_cycles": 1000,
    "n_walkers": 3,
    "scenario": "raw"
  },
  "algo": {
    "gamma": 0.999,
    "ppo_epoch": 5,
    "lr": 0.0001
  }
}
```

### 输出：最小化配置代码

```python
class MyEnvConfig(MultiWalkerEnvConfig):
    def __init__(self):
        super().__init__()
        # 只设置与默认值不同的参数
        self.scenario = "raw"  # 默认: "default"
        self.terminate_reward = -10.0  # 默认: -100.0
        self.max_cycles = 1000  # 默认: 500
        # n_walkers=3 使用默认值，无需设置

@dataclass
class MyAlgoConfig(BaseMAPPOAlgoConfig):
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(lr=0.0001)  # 默认: 0.0005
    )
    algo: PPOParamConfig = field(
        default_factory=lambda: PPOParamConfig(
            gamma=0.999,  # 默认: 0.99
            ppo_epoch=5,  # 默认: 10
        )
    )
```

## Train/Eval 拆分架构

### 设计原则

**消除特殊情况**：不再需要 `if mode == "train"` 判断，每个入口点只做一件事。

- ✅ **单一职责**：`train.py` 只负责训练，`eval.py` 只负责评估
- ✅ **类型安全**：`TrainExperimentConfig` vs `EvalExperimentConfig`，编译期检查配置错误
- ✅ **显式优于隐式**：文件名即意图：`train.py` / `eval.py`
- ✅ **自动同步配置**：`CheckpointConfig` → `algo_args["train"]["model_dir"]`，用户无需手动设置

### 架构设计

```
BaseEntrypoint (抽象基类)
├─ 公共逻辑：
│  ├─ _setup_results_dir()
│  ├─ _init_wandb()
│  ├─ _finish_wandb()
│  └─ _to_harl_config()
│
├─ BaseTrainEntrypoint
│  ├─ _get_runner_mode() -> "train"
│  ├─ run() -> 训练逻辑
│  └─ 使用：TrainExperimentConfig
│
└─ BaseEvalEntrypoint
   ├─ _get_runner_mode() -> "eval"
   ├─ run() -> 评估逻辑
   ├─ _resolve_checkpoint() -> 自动查找 checkpoint
   └─ 使用：EvalExperimentConfig（必须包含 CheckpointConfig）
```

### Checkpoint 自动查找

`BaseEvalEntrypoint` 支持三种方式指定 checkpoint：

1. **`from_experiment`**（推荐）：从训练实验名自动查找

   ```python
   CheckpointConfig(from_experiment="sweep_250723_mappo", seed=1)
   ```

   自动查找路径：`results/{env}/{task}/{algo}/{exp_name}/seed-00001/models/`

2. **`path`**：显式指定绝对路径

   ```python
   CheckpointConfig(path="/absolute/path/to/models")
   ```

3. **`relative_path`**：相对路径（相对于 results 目录）

   ```python
   CheckpointConfig(relative_path="multiwalker/multiwalker/mappo/train_exp/seed-00001/models")
   ```

优先级：`path` > `from_experiment` > `relative_path`

### 使用示例

```bash
# ✅ 好品味：文件名即意图
uv run -m sources.demo_experiment.experiments.basin_of_attraction.train
uv run -m sources.demo_experiment.experiments.basin_of_attraction.eval

# 命令行覆盖 checkpoint
uv run -m sources.demo_experiment.experiments.basin_of_attraction.eval \
    --checkpoint /path/to/models

# ❌ 坏品味（旧版，已废弃）
uv run -m sources.demo_experiment.experiments.basin_of_attraction.Entrypoint --mode train
```

## 相关文档

- MMARL 框架核心概述: `.cursor/rules/mmarl-core.mdc`
- MMARL 组件详解: `.cursor/rules/mmarl-components.mdc`
- MMARL 设计模式: `.cursor/rules/mmarl-patterns.mdc`
- MMARL 使用指南: `.cursor/rules/mmarl-usage.mdc`
- Entrypoint 拆分设计: `docs/design/entrypoint_split_design.md`
- Train/Eval 拆分实现: `docs/implementation/train_eval_split_implementation.md`
