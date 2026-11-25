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

### 命令行运行

```bash
# 训练模式
cd sources/demo_experiment/experiments/gamma999
uv run python Entrypoint.py --mode train

# 评估模式
uv run python Entrypoint.py --mode eval

# 渲染模式
uv run python Entrypoint.py --mode render
```

### Python 代码调用

```python
from sources.demo_experiment.experiments.gamma999 import Entrypoint

entrypoint = Entrypoint()

# 训练
entrypoint.train()

# 评估
entrypoint.eval()

# 渲染
entrypoint.render()
```

## 配置流转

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
BaseEntrypoint._to_harl_config()
  ↓
HARL Runner 使用 gamma=0.999 计算 advantage
```

## 与 basin_of_attraction 的区别

- **无 Override**: 不需要自定义组件（playbook、metric、interface）
- **无 Playbook**: 不注入任何事件，纯标准训练流程
- **简化配置**: 只修改必要的参数（gamma 和 terrain_config）

## 注意事项

- 此配置用于标准训练，不包含任何测试场景
- gamma=0.999 相比默认的 0.99 会让模型更关注长期奖励
- terrain 类型地形会生成随机起伏的地形，增加训练难度
