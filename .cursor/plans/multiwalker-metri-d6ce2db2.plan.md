<!-- d6ce2db2-d8a4-4a51-980a-951c5b9677e9 af0ad760-3d92-402f-8931-edb4ca5df89a -->
# MultiWalker Metric 实现计划

## 目标

参考 `sources/skill/code/eval.py:449-529` 的统计逻辑，为 MultiWalker 环境实现 4 个专用 Metric，并集成到配置系统中。

## 需要实现的 Metric

| Metric | 数据来源 | 统计配置 |

|--------|---------|---------|

| PackageAngleMetric | `infos[agent]["package_angle"]` | cnt, avg, sum, freq_larger_than (0-10, step=0.5) |

| DeltaAngleMetric | 相邻帧 package_angle 差值 | avg, sum, freq_larger_than (0-5, step=0.2) |

| PackageProgressMetric | `infos[agent]["package_x"]` | cnt, avg, sum, freq_distribute, freq_larger_than |

| EpisodeTerminationMetric | episode 终止步数 | cnt, avg |

## 实现步骤

### 1. 创建 metrics 目录结构

在 `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/` 下创建：

```
metrics/
├── __init__.py
├── package_angle_metric.py
├── delta_angle_metric.py
├── package_progress_metric.py
└── episode_termination_metric.py
```

### 2. 实现各 Metric 类

每个 Metric 继承 `BaseMetric`，实现：

- `after_step(log_dict)`: 从 transition 中提取数据，返回 float
- `on_episode_end(episode_stats)`: 处理 episode 结束逻辑
- 配置适当的 `StatisticsConfig`

关键点：

- `DeltaAngleMetric` 需要内部状态 `_last_angle` 记录上一帧角度
- `EpisodeTerminationMetric` 在 `on_episode_end` 中记录终止步数

### 3. 更新 MultiWalkerEnvConfig

在 [`config.py`](packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/config.py) 中添加：

- `get_default_metric_specs()` 类方法：返回默认 MetricSpec 列表
- 保持与现有配置风格一致

### To-dos

- [ ] 创建 metrics/ 目录和 __init__.py
- [ ] 实现 PackageAngleMetric
- [ ] 实现 DeltaAngleMetric
- [ ] 实现 PackageProgressMetric
- [ ] 实现 EpisodeTerminationMetric
- [ ] 更新 MultiWalkerEnvConfig 添加默认 metric 配置