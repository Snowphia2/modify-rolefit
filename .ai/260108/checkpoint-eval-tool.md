# Checkpoint 批量评估工具

## 📋 概述

Checkpoint 批量评估工具是一个用于快速评估多个已训练 checkpoint 并生成对比结果的工具。它支持并行执行多个评估任务，自动收集 metrics 数据，并生成便于对比的 CSV 文件。

### 核心功能

- **批量评估**：一次性评估多个 checkpoint，支持并行执行
- **自动收集**：自动查找并收集每个 checkpoint 的评估结果（metrics.json）
- **结果对比**：生成 CSV 格式的对比表格，便于分析不同 checkpoint 的表现
- **灵活配置**：支持为每个 checkpoint 设置默认参数，以及为整个任务设置额外参数
- **交互式选择**：提供交互式界面，方便快速选择要评估的 checkpoint

## 🏗️ 架构设计

### 目录结构

```
sources/new_arch/eval_runs/
├── __init__.py                    # 包初始化文件
├── checkpoints.py                  # 所有 checkpoint 定义 + 交互式入口
├── 260108/                        # 按日期组织的评估任务
│   └── terrain_comparison.py      # 示例评估任务
└── logs/                          # 评估结果目录
    ├── interactive_<timestamp>/   # 交互式评估结果
    │   └── summary.csv
    └── terrain_comparison/         # 预定义任务结果
        └── summary.csv
```

### 核心组件

#### 1. `TrainedCheckpointSpec`

定义单个已训练 checkpoint 的配置：

```python
@dataclass
class TrainedCheckpointSpec:
    name: str                      # checkpoint 助记词，如 "baseline_run_fast"
    path: str                      # checkpoint 目录绝对路径
    default_overrides: list[str]   # 默认 hydra 参数，如 ["eval_env_cfg.baseline_compatible_obs=True"]
```

**设计说明**：`module_path` 不在 checkpoint 层定义，而是在任务层（`EvalTaskConfig`）定义，这样多个不同的 checkpoint 可以在同一个环境配置下评估。

#### 2. `EvalTaskConfig`

定义评估任务的配置：

```python
@dataclass
class EvalTaskConfig:
    task_name: str                 # 任务名，如 "terrain_comparison"
    module_path: str               # 运行的 module，如 "sources.new_arch.runs.260102.transient_baseline.config"
    checkpoints: list[TrainedCheckpointSpec]  # 要评估的 checkpoint 列表
    extra_overrides: list[str]     # 额外参数，如 ["eval_env_cfg.terrain_roughness=0"]
    parallel: bool = True          # 是否并行执行
    n_threads: int = 15            # 每个 eval 的线程数
```

**设计说明**：`module_path` 在任务层定义，确保所有 checkpoint 在同一个环境和 eval_playbook 配置下评估。

#### 3. `EvalRunner`

批量评估执行器，负责：

- 构建评估命令
- 并行执行多个评估任务
- 查找并收集 metrics.json 文件
- 解析 metrics 数据
- 生成对比 CSV 文件

#### 4. `InteractiveSelector`

交互式选择器，提供终端菜单界面：

- 多选 checkpoint（空格切换，回车确认）
- 输入 module_path（运行的 module）
- 输入额外参数
- 自动创建任务配置并执行

### 工作流程

```
1. 定义/选择 Checkpoint
   ↓
2. 构建评估命令（包含 run_group.manual_path）
   ↓
3. 并行执行评估任务
   ↓
4. 等待所有任务完成
   ↓
5. 查找 metrics.json（根据 run_group 路径）
   ↓
6. 解析 metrics 数据
   ↓
7. 生成对比 CSV
```

### Run Group 机制

工具使用 `run_group.manual_path` 来控制评估结果的保存位置：

- **格式**：`eval_runs/{task_name}/{checkpoint_name}`
- **作用**：确保每个 checkpoint 的评估结果保存在可预测的位置
- **路径结构**：`sources/new_arch/runs/{组织文件夹}/{助记词}/logs/eval_runs/{task_name}/{checkpoint_name}/eval/results/metrics.json`

## 🚀 使用方法

### 方式 1：交互式快速评估

直接运行 `checkpoints.py` 进入交互模式：

```bash
uv run -m sources.new_arch.eval_runs.checkpoints
```

**交互流程**：

1. **选择 checkpoint**：使用空格键切换选中状态，回车确认
2. **输入 module_path**：输入要运行的 module 路径（如 `sources.new_arch.runs.260102.transient_baseline.config`）
3. **输入额外参数**：输入空格分隔的 Hydra 参数（如 `eval_env_cfg.terrain_roughness=0`），直接回车跳过
4. **自动执行**：工具会自动并行执行所有选中的评估任务
5. **生成结果**：完成后自动生成对比 CSV

**结果位置**：`sources/new_arch/eval_runs/logs/interactive_<timestamp>/summary.csv`

### 方式 2：预定义评估任务

创建评估任务文件（如 `260108/terrain_comparison.py`）：

```python
"""
地形对比评估任务

对比不同 checkpoint 在不同地形粗糙度下的表现。
"""

from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    BASELINE_RUN_FAST,
    BASELINE_NORMAL,
    PHASE2_20M,
)

@dataclass
class TerrainComparisonConfig(EvalTaskConfig):
    task_name: str = "terrain_comparison"
    module_path: str = "sources.new_arch.runs.260102.transient_baseline.config"
    checkpoints: list = field(default_factory=lambda: [
        BASELINE_RUN_FAST,
        BASELINE_NORMAL,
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

**运行**：

```bash
uv run -m sources.new_arch.eval_runs.260108.terrain_comparison
```

**结果位置**：`sources/new_arch/eval_runs/logs/terrain_comparison/summary.csv`

## 📊 输出格式

### CSV 文件结构

CSV 文件采用以下格式：

- **列结构**：`Metric | Type | checkpoint1 | checkpoint2 | ...`
- **行结构**：每行代表一个指标的一个统计类型
- **数据格式**：数值保留 4 位小数，缺失值显示为空

### 示例输出

```csv
Metric,Type,baseline_run_fast,baseline_normal,phase2_20m
delta_angle,cnt,1999.0000,1999.0000,1999.0000
delta_angle,avg,0.0729,0.0685,0.0654
delta_angle,std,0.0764,0.0712,0.0612
delta_angle > 0,value,6053.9286,5821.4567,5789.1234
package_angle,cnt,2000.0000,2000.0000,2000.0000
package_angle,avg,1.4270,1.5234,1.1234
package_angle,std,2.1682,2.7611,2.1234
episode_termination,cnt,1.0000,1.0000,1.0000
episode_termination,avg,1281.2000,1200.5678,1350.2345
```

### Metrics 解析规则

工具会自动解析 `metrics.json` 中的指标：

1. **标准统计类型**：识别 `_cnt`、`_avg`、`_std`、`_var`、`_sum` 等后缀
2. **频率分布**：识别 `_freq_distribute`、`_freq_larger_than` 等后缀
3. **特殊格式**：处理包含 ` > ` 的指标名（如 `delta_angle > 0`）
4. **默认类型**：无法识别的指标使用 `value` 类型

### 统计类型排序

CSV 中的统计类型按以下顺序排列：

1. `cnt` - 计数
2. `avg` - 平均值
3. `std` - 标准差
4. `var` - 方差
5. `sum` - 总和
6. `freq_distribute` - 频率分布
7. `freq_larger_than` - 大于阈值频率
8. `value` - 其他值

## 🔧 扩展指南

### 添加新的 Checkpoint

在 `sources/new_arch/eval_runs/checkpoints.py` 中添加：

```python
NEW_CHECKPOINT = TrainedCheckpointSpec(
    name="new_checkpoint",                    # 助记词
    path="/path/to/models",                   # checkpoint 绝对路径
    default_overrides=["eval_env_cfg.some_param=True"],   # 兼容性参数
)

# 添加到 ALL_CHECKPOINTS 字典
ALL_CHECKPOINTS["new_checkpoint"] = NEW_CHECKPOINT
```

**注意**：`module_path` 不在 checkpoint 层定义，而是在评估任务层（`EvalTaskConfig`）定义。

### 创建新的评估任务

1. **创建任务文件**：在 `eval_runs/` 下按日期创建目录（如 `260108/`）

2. **定义任务配置**：

```python
from dataclasses import dataclass, field
from mmarl.framework.tools.checkpoint_eval import EvalTaskConfig, EvalRunner
from sources.new_arch.eval_runs.checkpoints import (
    CHECKPOINT1,
    CHECKPOINT2,
)

@dataclass
class MyTaskConfig(EvalTaskConfig):
    task_name: str = "my_task"
    module_path: str = "sources.new_arch.runs.XXXX.xxx.config"  # 运行的 module
    checkpoints: list = field(default_factory=lambda: [
        CHECKPOINT1,
        CHECKPOINT2,
    ])
    extra_overrides: list[str] = field(default_factory=lambda: [
        "eval_env_cfg.param1=value1",
        "eval_env_cfg.param2=value2",
    ])
    parallel: bool = True
    n_threads: int = 15

if __name__ == "__main__":
    config = MyTaskConfig()
    runner = EvalRunner(logs_base_dir="sources/new_arch/eval_runs/logs")
    runner.run(config)
```

1. **运行任务**：

```bash
uv run -m sources.new_arch.eval_runs.260108.my_task
```

### 自定义 EvalRunner

如果需要自定义行为，可以继承 `EvalRunner` 并重写方法：

```python
class CustomEvalRunner(EvalRunner):
    def _parse_metrics(self, metrics_json_path: Path) -> dict[str, dict[str, float]]:
        # 自定义 metrics 解析逻辑
        ...
    
    def _generate_csv(self, task_config, all_metrics) -> Path:
        # 自定义 CSV 生成逻辑
        ...
```

## 📝 注意事项

1. **路径要求**：
   - Checkpoint 路径必须是绝对路径
   - Module 路径（在 `EvalTaskConfig` 中定义）必须是完整的 Python module 路径

2. **并行执行**：
   - 默认并行执行所有评估任务
   - 每个任务独立运行，互不干扰
   - 输出直接显示在终端，便于实时查看进度

3. **Metrics 查找**：
   - 工具会根据 `run_group.manual_path` 自动查找 metrics.json
   - 查找路径：`sources/new_arch/runs/**/logs/eval_runs/{task_name}/{checkpoint_name}/eval/results/metrics.json`
   - 如果找不到，会回退搜索不在 `results/` 目录下的旧格式文件

4. **CSV 生成**：
   - CSV 文件保存在 `logs_base_dir/{task_name}/summary.csv`
   - 如果某个 checkpoint 的某个指标缺失，对应单元格为空

5. **日志输出**：
   - 使用 `common_logger` 进行统一日志输出
   - 包含详细的查找和匹配过程日志，便于调试

## 🔗 相关文件

- **核心工具**：`packages/MMARL/mmarl/framework/tools/checkpoint_eval.py`
- **Checkpoint 定义**：`sources/new_arch/eval_runs/checkpoints.py`
- **示例任务**：`sources/new_arch/eval_runs/260108/terrain_comparison.py`
- **文档**：`sources/new_arch/eval_runs/README.md`
 