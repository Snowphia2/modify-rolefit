# Checkpoint 批量评估工具

用于快速评估多个 checkpoint 并生成对比 CSV 的工具。

## 使用方式

### 方式 1：交互式快速评估

直接运行 `checkpoints.py` 进入交互模式：

```bash
uv run -m sources.new_arch.eval_runs.checkpoints
```

交互流程：
1. 多选要评估的 checkpoint（空格切换，回车确认）
2. 输入额外参数（空格分隔，直接回车跳过）
3. 自动并行执行评估
4. 生成对比 CSV

结果保存在：`sources/new_arch/eval_runs/logs/interactive_<timestamp>/summary.csv`

### 方式 2：预定义评估任务

创建评估任务文件（如 `260108/terrain_comparison.py`）：

```python
from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    BASELINE_RUN_FAST,
    PHASE2_20M,
)

@dataclass
class TerrainComparisonConfig(EvalTaskConfig):
    task_name: str = "terrain_comparison"
    checkpoints: list = field(default_factory=lambda: [
        BASELINE_RUN_FAST,
        PHASE2_20M,
    ])
    extra_overrides: list[str] = field(default_factory=lambda: [
        "eval_env_cfg.terrain_roughness=0"
    ])
    parallel: bool = True
    n_threads: int = 15

if __name__ == "__main__":
    config = TerrainComparisonConfig()
    runner = EvalRunner(logs_base_dir="sources/new_arch/eval_runs/logs")
    runner.run(config)
```

运行：

```bash
uv run -m sources.new_arch.eval_runs.260108.terrain_comparison
```

结果保存在：`sources/new_arch/eval_runs/logs/terrain_comparison/summary.csv`

## CSV 输出格式

CSV 文件包含以下列：
- `Metric`: 指标名称（如 `delta_angle`、`package_angle`）
- `Type`: 统计类型（如 `avg`、`std`、`cnt`、`value`）
- 后续列：每个 checkpoint 的值

示例：

| Metric                  | Type  | baseline_run | phase2_20m |
|-------------------------|-------|--------------|------------|
| delta_angle             | avg   | 0.0729       | 0.0654     |
| delta_angle             | std   | 0.0764       | 0.0612     |
| delta_angle > 0         | value | 6053.9286    | 5821.4567  |
| package_angle           | avg   | 1.4270       | 1.1234     |

## 添加新的 Checkpoint

在 `checkpoints.py` 中添加新的 `TrainedCheckpointSpec`：

```python
NEW_CHECKPOINT = TrainedCheckpointSpec(
    name="new_checkpoint",
    path="/path/to/models",
    module_path="sources.new_arch.runs.XXXX.xxx.config",
    default_overrides=["eval_env_cfg.some_param=True"],
)

# 添加到 ALL_CHECKPOINTS 字典
ALL_CHECKPOINTS["new_checkpoint"] = NEW_CHECKPOINT
```

## 文件结构

```
eval_runs/
├── __init__.py
├── checkpoints.py          # 所有 checkpoint 定义 + 交互式入口
├── 260108/
│   └── terrain_comparison.py  # 示例评估任务
└── logs/                   # 评估结果
    ├── interactive_<timestamp>/
    │   └── summary.csv
    └── terrain_comparison/
        └── summary.csv
```
