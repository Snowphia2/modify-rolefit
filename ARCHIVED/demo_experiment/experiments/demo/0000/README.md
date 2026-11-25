# 实验模板说明

这是一个 MMARL 实验的模板目录结构。

## 目录结构

```text
experiments/demo/0000/
├── config_class/
│   └── exp_config.py          # 实验配置定义
├── overrides/                 # 本地实验类实现（可选）
│   ├── custom_events.py
│   └── custom_metrics.py
├── results/                   # 运行时输出目录（自动创建）
├── Entrypoint.py              # 实验入口点
├── test.py                    # 配置测试脚本
└── README.md                  # 本文件
```

## 使用方式

1. **定义实验配置**：编辑 `config_class/exp_config.py`，创建 `ExperimentConfig` 实例
2. **测试配置**（推荐先运行）：

   ```bash
   uv run python test.py
   ```

   这会验证配置是否正确加载、Entrypoint 是否能正确初始化、配置转换是否正确。

3. **运行实验**：

   ```bash
   uv run python Entrypoint.py --mode train
   uv run python Entrypoint.py --mode eval
   uv run python Entrypoint.py --mode render
   ```

## 配置说明

### ExperimentConfig 结构

```python
experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,      # 环境标识符
    env_cfg=MultiWalkerEnvConfig(),   # 环境配置（包含 metric/playbook）
    algo_id=AlgoId.MAPPO,             # 算法标识符
    algo_cfg=MultiWalkerAlgoConfig(), # 算法配置
)
```

### 环境配置（env_cfg）

- `env_parameters`: 环境本身的结构参数（scenario, max_cycles 等）
- `metric_cfgs`: 启用的 metric 列表（`MetricSpec` 列表）
- `playbook_specs`: 启用的 playbook 列表（`PlaybookSpec` 列表，每个 playbook 包含一组 event）

### 算法配置（algo_cfg）

- `seed`: 随机种子
- `n_threads`: 并行环境数
- `total_steps`: 训练总步数
- `lr`: 学习率
- 其他算法超参

## Playbook 配置示例

使用声明式配置方式创建 Playbook：

```python
from mmarl.framework.core.env.playbooks import PlaybookSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks import (
    UphillPlaybook,
    UphillParams,
)

self.playbook_specs = [
    PlaybookSpec(
        name="uphill",
        impl_cls=UphillPlaybook,
        params=UphillParams(
            angle=10.0,
            length=50,
        ),
    ),
]
```

## 扩展说明

### 自定义 Event/Metric

如果需要在某个实验中测试自定义的 event 或 metric，可以在 `overrides/` 目录下定义：

```python
# overrides/custom_events.py
from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)

class DebugEvent(MultiWalkerBaseEvent):
    def on_reset(self, env, ctx):
        print("Reset called")
    # ...
```

然后在 `config_class/exp_config.py` 中通过 Playbook 引用：

```python
from overrides.custom_events import DebugEvent
from mmarl.framework.core.env.events import EventSpec
from mmarl.framework.core.env.playbooks import PlaybookSpec, BasePlaybook

class DebugPlaybook(BasePlaybook):
    def get_events(self):
        return [
            EventSpec(
                name="debug",
                impl_cls=DebugEvent,
                params=None,
            ),
        ]

self.playbook_specs = [
    PlaybookSpec(
        name="debug",
        impl_cls=DebugPlaybook,
        params=None,
    ),
]
```
