# MAPDN Metrics 补全

> 日期: 2026-01-14 22:30
> 任务: 对照 `mapdn_logger.py` 中的指标定义，为 MMARL 框架实现缺失的 MAPDN Metrics

## 背景

`mapdn_logger.py` 中定义了 13 个评估指标，但 MMARL 框架的 `get_default_metric_specs()` 中只实现了部分。需要查漏补缺，将缺失的指标补全。

## 实现内容

### 新增 6 个 Metric 文件（共 9 个 Metric 类）

| 文件名 | 包含的 Metric 类 | 对应原指标 |
|--------|------------------|------------|
| `episode_voltage_out_of_control_metric.py` | `EpisodeVoltageOutOfControlMetric` | `percentage_of_v_out_of_control` |
| | `EpisodeLowerVoltageViolationMetric` | `percentage_of_lower_than_lower_v` |
| | `EpisodeUpperVoltageViolationMetric` | `percentage_of_higher_than_upper_v` |
| `episode_controllable_ratio_metric.py` | `EpisodeControllableRatioMetric` | `totally_controllable_ratio` |
| `episode_average_voltage_metric.py` | `EpisodeAverageVoltageMetric` | `average_voltage` |
| `episode_max_voltage_deviation_metric.py` | `EpisodeMaxVoltageDropDeviationMetric` | `max_voltage_drop_deviation` |
| | `EpisodeMaxVoltageRiseDeviationMetric` | `max_voltage_rise_deviation` |
| `episode_line_loss_metric.py` | `EpisodeLineLossMetric` | `total_line_loss` |
| `episode_q_loss_metric.py` | `EpisodeQLossMetric` | `q_loss` |

### 更新的文件

1. **`metrics/__init__.py`**
   - 导入所有新 Metric 类和 Params 类
   - 注册到 `METRIC_REGISTRY`（共 9 个新注册项）
   - 更新 `__all__` 导出列表

2. **`config.py`**
   - 添加所有新 Params 类的导入
   - 在 `get_default_metric_specs()` 中添加所有 9 个新 Metrics
   - 更新文档字符串

## 设计决策

1. **Episode-level Metrics**: 所有新 Metrics 均为 Episode-level，与原 logger 逻辑一致
2. **取最后值策略**: 每 step 收集数据到临时列表，episode 结束时取最后一个值（对应原版的"结束时刻"逻辑）
3. **preserve_on_reset**: 使用 `preserve_on_reset = True`，避免在 reset 时被清空
4. **数据源一致性**: 数据获取方式与 `voltage_control_env.py:757-799` 中的计算逻辑完全一致

## 数据获取方式

```python
v = powergrid.res_bus["vm_pu"]
v_upper, v_lower = 1.05, 0.95  # 从 env.args 获取

# 各指标计算逻辑
percentage_of_v_out_of_control = (sum(v < v_lower) + sum(v > v_upper)) / len(v)
percentage_of_lower_than_lower_v = sum(v < v_lower) / len(v)
percentage_of_higher_than_upper_v = sum(v > v_upper) / len(v)
totally_controllable_ratio = 0.0 if percentage > 1e-3 else 1.0
average_voltage = np.mean(v)
max_voltage_drop_deviation = np.max((v < v_lower) * (v_lower - v))
max_voltage_rise_deviation = np.max((v > v_upper) * (v - v_upper))
total_line_loss = np.sum(powergrid.res_line["pl_mw"])
q_loss = np.mean(np.abs(powergrid.res_sgen["q_mvar"]))
```

## 未实现的指标

- `destroy`: 总是返回 0.0，无实际意义，故未实现

## 文件变更清单

```
packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/
├── episode_voltage_out_of_control_metric.py  [新增]
├── episode_controllable_ratio_metric.py      [新增]
├── episode_average_voltage_metric.py         [新增]
├── episode_max_voltage_deviation_metric.py   [新增]
├── episode_line_loss_metric.py               [新增]
├── episode_q_loss_metric.py                  [新增]
├── __init__.py                               [修改]
└── ../config.py                              [修改]
```

## 验证

- 无 linter 错误
- 代码风格与现有 Metric 实现一致
- 所有新 Metrics 已添加到 `get_default_metric_specs()` 中
