# 吸引域测试实验

## 概述

评估 MultiWalker policy 在不同上坡角度和坡长参数下的成功率，生成吸引域（Basin of Attraction）分析结果。

## 参数扫描范围

- **角度**：1-49 度，步长 2（共 25 个角度）
- **坡长**：5, 7, 10（共 3 个坡长）
- **总组合数**：25 × 3 = 75 个参数组合

## 成功标准

Episode 成功的条件：
- 完成 `max_cycles`（500 步）
- 无 walker fall

## 使用方法

```python
from sources.demo_experiment.experiments.basin_of_attraction import Entrypoint

entrypoint = Entrypoint()
# 运行评估
entrypoint.eval()
```

## 结果分析

评估完成后，可以使用 `BasinOfAttractionAnalyzer` 进行结果分析和可视化：

```python
from sources.demo_experiment.experiments.basin_of_attraction.overrides import BasinOfAttractionAnalyzer
from pathlib import Path

# 加载结果（从 Metric 的 result() 方法获取）
analyzer = BasinOfAttractionAnalyzer()
df = analyzer.load_results(result_dict)

# 生成热力图
analyzer.plot_heatmap(df, Path("basin_heatmap.png"))

# 导出统计摘要
analyzer.export_summary(df, Path("basin_summary.json"))
```

## 配置说明

- `eval_playbook_specs`：使用 `BasinOfAttractionPlaybook`，根据 `env_rank` 自动切换测试参数
- `metric_cfgs`：
  - `EpisodeSuccessMetric`：记录每个 episode 的成功情况
  - `BasinOfAttractionMetric`：按参数组合统计成功率

## 注意事项

- 需要足够的 `eval_episodes` 和 `n_eval_rollout_threads` 来覆盖所有参数组合
- 建议设置 `eval_episodes * n_eval_rollout_threads >= 75`（参数组合总数）

