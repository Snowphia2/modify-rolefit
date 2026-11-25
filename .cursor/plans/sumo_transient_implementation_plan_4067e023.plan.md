---
name: ""
overview: ""
todos: []
---

# SUMO 暂态/稳态框架实施方案

本方案旨在 SUMO 交通控制环境中实施 "暂态/稳态自适应框架"，架构遵循 `transient_migration_plan.md`。

## 1. 核心决策与架构

-   **基础奖励 ($R_{target}$)**: 使用 SUMO 内置的 **`pressure`** 奖励（最大压力控制原理）。
    -   **理由**: 对流量激增具有鲁棒性，且能反映交通疏导效率；用户已确认选择。
-   **暂态整形 ($R_{stage}$)**: 叠加计算出的整形奖励 ($R = R_{pressure} + w \cdot R_{stage}$)。
    -   **核心状态 ($x$)**: 路网的 **最大等待时间 ($T_{max}$)**（或局部最大值的均值）。
    -   **逻辑**:
        -   **稳态 (Steady)**: 重点惩罚 $T_{max}$ 的方差，追求平稳。
        -   **暂态 (Transient)**: 重点奖励 $\dot{T}_{max} < 0$（队列消散趋势）。
-   **时间粒度**: **`delta_time = 30s`**（用户已选）。
    -   **优势**: 允许探测器使用 `window_size=10`（约 5 分钟历史），在“捕捉趋势滞后性”与“抗噪声干扰”之间取得平衡。
-   **实施路径**: `CustomizedEnv` + `Override` 模式（零侵入式，无需修改 MMARL 核心框架）。

## 2. 实施步骤

### Phase 1: 基础设施与配置

-   **创建目录结构**: `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_transient/`
-   **定义配置 (`exp_config.py`)**:
    -   继承 `SumoEnvConfig`。
    -   强制设置 `reward_fn="pressure"`。
    -   设置 `delta_time=30`。
    -   定义适用于交通领域的 `TransientDetectorConfig` 和 `PhaseAdaptiveRewardConfig`（等待时间尺度为秒级，例如 0-300s，需做归一化适配）。

### Phase 2: 接口实现 (`overrides/interface.py`)

-   **实现 `SumoTransientInterface`** (继承 `SumoEnvInterface`):
    -   **状态追踪**: 实现 `_get_network_t_max()` 方法，通过 `traci`/`sumo` API 获取路网等待时间（遍历车辆或聚合信号灯数据）。
    -   **历史维护**: 维护 $T_{max}$ 和 $\dot{T}_{max}$ 的 `deque` 队列。
    -   **探测器集成**: 使用 `TransientDetector` 判定当前系统阶段 (Steady/Transient/Collapse)。
    -   **奖励整形**:
        -   使用 `PhaseAdaptiveRewardShaper` 计算 $R_{stage}$。
        -   叠加到原始奖励: `rewards += R_stage`。
    -   **观测扩展**: 将 $[T_{max\_norm}, \dot{T}_{max\_norm}, phase\_code]$ 追加到每个智能体的观测向量中。

### Phase 3: 组装与入口

-   **Override 配置 (`overrides/__init__.py`)**: 注册 `SumoTransientInterface` 替换默认接口。
-   **入口点 (`entrypoint.py`)**: 创建启用 override 的标准 Train/Eval/Render 入口类。
-   **运行配置 (`config.py`)**: 创建基于 Hydra 的运行配置脚本。

## 3. 验证计划

-   **冒烟测试**: 运行一个简短的训练回合（debug 模式）以确保：
    -   SUMO 仿真以 `step_length=30s` 启动。
    -   Agent 能够接收到非零的 `pressure` 奖励。
    -   `R_stage` 正在正确计算（通过日志/打印检查）。
    -   Observation 维度正确扩展（原始维度 + 3）。

## 4. 文件结构

```text
packages/MMARL_custom/mmarl_custom/customized_envs/sumo_transient/
├── __init__.py          # Env 类定义
├── exp_config.py        # 配置类 (Detector/Reward 参数)
├── entrypoint.py        # 入口点
└── overrides/
    ├── __init__.py      # OverrideConfig 配置
    └── interface.py     # SumoTransientInterface (核心逻辑)
```