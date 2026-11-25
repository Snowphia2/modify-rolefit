# 添加 MAPDN destroy metric 和修复 choices 配置

**日期**: 2026-01-16 23:03  
**任务**: 根据旧代码 `ARCHIVED/skill/code/eval.py` 的统计需求，补充缺失的 MAPDN metric 并修复统计配置

## 📋 任务背景

对比旧代码 `ARCHIVED/skill/code/eval.py:530-625` 中 MAPDN 环境的统计指标，发现：
1. **缺失的 Metric**: `destroy`（电网崩溃标记）
2. **Choices 配置不完整**: 大多数 Episode-level Metric 缺少 `sum` 和 `freq_larger_than` 统计选项

## ✅ 完成的工作

### 1. 创建 `EpisodeDestroyMetric`

**文件**: `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_destroy_metric.py`

- **功能**: 统计 Episode 中电网崩溃（destroy）的情况
  - 从 `infos` 中提取 `destroy` 字段
  - 正常情况下 `destroy=0.0`，潮流计算无法收敛时 `destroy=1.0`
  - 每 step 收集数据到临时列表，episode 结束时取最后一个值
- **默认 StatisticsConfig**: 
  ```python
  choices=["cnt", "avg", "sum", "freq_larger_than"],
  freq_larger_than_args={"start_at": 0, "end_at": 1, "step": 0.1}
  ```

### 2. 修复所有 Episode-level Metric 的 StatisticsConfig

为以下 Metric 添加了 `sum` 和 `freq_larger_than` 统计选项：

- ✅ `EpisodeVoltageOutOfControlMetric`（3 个类）
- ✅ `EpisodeControllableRatioMetric`
- ✅ `EpisodeVoltageDeviationMetric`
- ✅ `EpisodeAverageVoltageMetric`
- ✅ `EpisodeQLossMetric`
- ✅ `EpisodeLineLossMetric`（已有 `sum`，补充 `freq_larger_than`）
- ✅ `EpisodeRewardMetric`（已有 `sum`，补充 `freq_larger_than`）

**注意**: `EpisodeMaxVoltageDropDeviationMetric` 和 `EpisodeMaxVoltageRiseDeviationMetric` 使用 `["cnt", "avg", "max"]`，这是合理的，因为它们统计的是最大值。

### 3. 注册和配置

- ✅ 在 `__init__.py` 中导入并注册 `EpisodeDestroyMetric`
- ✅ 添加到 `__all__` 导出列表
- ✅ 在 `config.py` 的 `get_default_metric_specs()` 中添加 `EpisodeDestroyMetric`
- ✅ 更新文档字符串说明

## 📊 修改的文件清单

1. **新增文件**:
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_destroy_metric.py`

2. **修改文件**:
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/__init__.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/config.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_voltage_out_of_control_metric.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_controllable_ratio_metric.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_voltage_deviation_metric.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_average_voltage_metric.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_q_loss_metric.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_line_loss_metric.py`
   - `packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/episode_reward_metric.py`

## 🎯 对齐旧代码统计需求

现在 MAPDN 环境的 metric 系统完全对齐旧代码 `ARCHIVED/skill/code/eval.py` 中的统计需求：

| 旧代码指标 | 新 MMARL Metric | 状态 |
|-----------|----------------|------|
| `percentage_of_v_out_of_control` | `episode_voltage_out_of_control` | ✅ |
| `percentage_of_lower_than_lower_v` | `episode_lower_voltage_violation` | ✅ |
| `percentage_of_higher_than_upper_v` | `episode_upper_voltage_violation` | ✅ |
| `totally_controllable_ratio` | `episode_controllable_ratio` | ✅ |
| `average_voltage_deviation` | `episode_voltage_deviation` | ✅ |
| `average_voltage` | `episode_average_voltage` | ✅ |
| `max_voltage_drop_deviation` | `episode_max_voltage_drop_deviation` | ✅ |
| `max_voltage_rise_deviation` | `episode_max_voltage_rise_deviation` | ✅ |
| `total_line_loss` | `episode_line_loss` | ✅ |
| `q_loss` | `episode_q_loss` | ✅ |
| `destroy` | `episode_destroy` | ✅ **新增** |
| `sum_rewards` | `episode_reward` | ✅ |

所有 Metric 现在都支持：
- `cnt`: 计数统计
- `avg`: 平均值统计
- `sum`: 求和统计 ✅ **新增**
- `freq_larger_than`: 频率分布统计 ✅ **新增**（参数：`start_at=0, end_at=1, step=0.1`）

## ✨ 设计亮点

1. **消除特殊情况**: `EpisodeDestroyMetric` 从 `infos` 中提取数据，如果没有找到则默认为 0.0（正常情况）
2. **一致性**: 所有 Episode-level Metric 使用统一的统计配置模式
3. **向后兼容**: 默认配置与旧代码的统计需求完全对齐

## 🔍 代码质量

- ✅ 无 lint 错误
- ✅ 类型注解完整
- ✅ 文档字符串清晰
- ✅ 遵循项目代码规范
