# gamma999 标准训练实验

## 概述

标准训练配置，用于 MultiWalker 环境的基线训练。配置特点：

- **环境类型**: `custom` (scenario="default")
- **地形配置**: 全程 `terrain` 类型，长度 600 步
- **折扣因子**: `gamma=0.999` (而非默认的 0.99)
- **Metrics**: 使用默认的 4 个 Metrics
  - `package_angle`: 包裹角度统计
  - `delta_angle`: 角度变化量统计
  - `package_x`: 包裹前进距离统计
  - `episode_termination`: Episode 终止步数统计
- **无 Playbooks**: 不注入任何事件，纯标准训练

## 配置参数

### 环境配置

- `scenario`: "default" (使用 `_env_custom`)
- `terrain_length`: 600
- `max_cycles`: 500
- `n_walkers`: 3
- `terrain_config`: `[{"type": "terrain", "length": 600}]`

### 算法配置

- `gamma`: 0.999 (关键修改)
- `share_param`: True
- `fixed_order`: True
- 其他参数使用 `BaseMAPPOAlgoConfig` 的默认值

## 使用方法

### 新架构：使用 Hydra config.py（推荐）

在 `sources/new_arch/runs/YYMMDD/{助记词}/` 目录下创建 `config.py`：

```python
from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.gamma999 import Gamma999Env, Gamma999Config
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(Gamma999Config):
    """
    本次运行配置：覆盖默认参数
    
    可通过 Hydra 命令行覆盖任何字段：
    - mode=train/eval/render
    - env_cfg.scenario=raw
    - env_cfg.max_cycles=1000
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """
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

### 命令行运行

```bash
# 训练模式
cd sources/new_arch/runs/YYMMDD/{助记词}/
uv run python config.py

# 评估模式
uv run python config.py mode=eval

# 渲染模式
uv run python config.py mode=render

# 覆盖参数
uv run python config.py env_cfg.max_cycles=1000 algo_cfg.algo.gamma=0.995
```

## 配置流转

### Hydra → ExperimentConfig → HARL

```
config.py (Hydra)
  ↓
Gamma999Config.to_experiment()  # 继承自 HydraRunConfig
  ↓
ExperimentConfig(
  env_cfg=Gamma999EnvConfig(...),
  algo_cfg=Gamma999AlgoConfig(...)
)
  ↓
Gamma999Env.run(cfg)  # BaseCustomizedEnv.run()
  ↓
TrainEntrypoint/EvalEntrypoint/RenderEntrypoint
  ↓
HARL Runner
```

### terrain_config 传递

```
Gamma999EnvConfig.to_harl_env_args()
  ↓ 
env_args["terrain_config"] = [{"type": "terrain", "length": 600}]
  ↓
PettingZoo MultiWalkerEnv 初始化时读取 terrain_config
  ↓
_generate_custom_terrain() 使用配置生成地形
```

### gamma 传递

```
Gamma999AlgoConfig.algo.gamma = 0.999
  ↓
Hydra → to_experiment() → ExperimentConfig
  ↓
HARL Runner 使用 gamma=0.999 计算 advantage
```

## 新架构优势

### 与老式 Entrypoint 的对比

| 对比项 | 老架构（Entrypoint.py） | 新架构（config.py + Hydra） |
|--------|-------------------------|----------------------------|
| 配置方式 | 硬编码在类中 | Hydra 配置，可命令行覆盖 |
| 代码重复 | experiment/train_experiment/eval_experiment 分离 | 统一的 Gamma999Config |
| 快照管理 | 手动创建 | 自动创建（BaseCustomizedEnv.run()） |
| Override 支持 | 需要在每个文件中初始化 | 无需 Override（标准配置） |
| 扩展性 | 修改代码 | 通过 dataclass 继承 |

### 适用场景

- **标准训练**: 无需自定义组件（playbook、metric、interface）
- **无 Playbook**: 不注入任何事件，纯标准训练流程
- **参数调整**: 只修改必要的参数（gamma 和 terrain_config）

## 注意事项

- 此配置用于标准训练，不包含任何测试场景
- `gamma=0.999` 相比默认的 `0.99` 会让模型更关注长期奖励
- `terrain` 类型地形会生成随机起伏的地形，增加训练难度
- 新架构自动管理快照（代码备份、配置备份、日志）
