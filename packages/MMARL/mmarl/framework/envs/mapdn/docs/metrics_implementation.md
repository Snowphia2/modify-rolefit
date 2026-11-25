# MAPDN 评估 Metrics 机制实现文档

> **日期**: 2026-01-11  
> **状态**: 已完成  
> **作者**: MMARL AI Assistant (Linus Style)

## 1. 概述

本文档记录了为 MAPDN 环境引入 episode-level 评估指标（Metrics）的架构设计与具体实现。该机制借鉴并优化了 MultiWalker 环境的评估逻辑，通过对框架核心类 `MMARLEnvInterfaceWithPluginsBase` 的重构，实现了一套通用、可扩展且符合“好品味”原则的评估系统。

## 2. 背景与目标

在强化学习实验中，除了每步（step）的即时指标，回合级（episode-level）的统计指标（如终止步数、成功率、回合平均值）对于性能评估至关重要。

**目标指标**：
- `termination_step`: Episode 终止时的总步数。
- `early_stop`: 标识 Episode 是否在达到 `max_cycles` 之前因违规或失败而终止。
- `episode_voltage_deviation_avg`: 整个 Episode 期间的平均电压偏差。

## 3. 核心设计架构

### 3.1 Episode-level Metrics 生命周期

系统采用了 Hook 模式，通过 `on_episode_end` 钩子在环境检测到 `dones` 时触发统计。

```mermaid
sequenceDiagram
    participant E as MMARLEnvInterfaceWithPluginsBase
    participant M as Metric
    
    loop 每个 Step
        E->>M: after_step(transition)
        Note over M: 收集数据到临时内存 (可选)
        M-->>M: 返回 None (不计入 step 统计)
    end
    
    Note over E: Episode 结束 (any(dones)==True)
    E->>E: 构建通用 episode_stats
    E->>E: 调用 _build_env_specific_episode_stats()
    E->>M: on_episode_end(episode_stats)
    M->>M: 计算最终指标并计入 _data
```

### 3.2 消除特殊情况的抽象

为了避免在框架代码中出现 `if env == "multiwalker"` 这样的硬编码，我们采用了 **虚方法模式**：

1. **`MMARLEnvInterfaceWithPluginsBase`**: 提供 `_build_env_specific_episode_stats()` 虚方法，默认返回空。
2. **`MMARLMultiWalkerEnv`**: 覆写该方法，填充 `fallen_walkers`、`success` 等特定字段。
3. **`MMARLMapdnEnv`**: 使用默认实现，通过 `root_env` 直接访问电力网络数据。

## 4. 具体实现细节

### 4.1 基础类增强
- **`MapdnBaseMetric`**: 添加了 `on_episode_end` 的默认空实现，作为所有 MAPDN 指标的契约基类。

### 4.2 新增指标类
- **`EpisodeTerminationMetric`**: 记录 `episode_stats["step"]`。
- **`EarlyStopMetric`**: 比较 `step` 与 `max_cycles`，记录 `1.0` (提前终止) 或 `0.0` (正常完成)。
- **`EpisodeVoltageDeviationMetric`**: 
    - `after_step`: 实时计算全网电压偏差并存入 `_episode_deviations` 列表。
    - `on_episode_end`: 计算该列表的均值并清空，实现“回合平均”逻辑。

### 4.3 注册与配置
- **注册表**: 在 `mapdn.mmarl.metrics.__init__` 中将新类注册到 `METRIC_REGISTRY`。
- **默认配置**: 在 `MapdnEnvConfig.get_default_metric_specs()` 中定义了标准的评估组合，确保用户开箱即用。

## 5. 设计原则自检 (Good Taste)

- **消除特殊情况**: 通过重构 `episode_stats` 的构建逻辑，让边界情况（不同环境的特定指标）自然融入常规流程。
- **类型安全**: 全程使用 `MapdnStepTransition` 和强类型注解，消除 `dict.get()` 带来的不确定性。
- **解耦设计**: 指标直接从 `transition.env.root_env` 获取原始物理量（如电压），不依赖环境内部的 `infos` 填充，实现了指标与环境逻辑的解耦。
- **简洁性**: 每个指标类均保持在 50 行代码以内，职责单一且清晰。

## 6. 验证建议

建议通过以下命令运行评估：
```bash
uv run -m sources.new_arch.runs.{date}.{exp_name}.config mode=eval
```
验证 Wandb 中是否出现以下项：
- `mapdn/episode_termination_avg`
- `mapdn/early_stop_avg`
- `mapdn/episode_voltage_deviation_avg`

---

> "好代码就是不需要例外的代码。" —— Linus Torvalds
