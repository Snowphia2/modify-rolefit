# 环境

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面时的上下文：

- [.cursor/plans/dataclass-kwargs-c430929f.plan.md](/.cursor/plans/dataclass-kwargs-c430929f.plan.md)
- [packages/HARL/harl/envs/mapdn/__init__.py](/packages/HARL/harl/envs/mapdn/__init__.py)
- [packages/HARL/harl/envs/pettingzoo_mw/walker/disturbances/move/SkillMoveBase.py](/packages/HARL/harl/envs/pettingzoo_mw/walker/disturbances/move/SkillMoveBase.py)
- [packages/HARL/harl/envs/pettingzoo_mw/walker/disturbances/move/SkillMoveSpeed.py](/packages/HARL/harl/envs/pettingzoo_mw/walker/disturbances/move/SkillMoveSpeed.py)
- [packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/mw_move.py](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/mw_move.py)
- [packages/MMARL/mmarl/framework/core/__init__.py](/packages/MMARL/mmarl/framework/core/__init__.py)
- [packages/MMARL/mmarl/framework/core/configs.py](/packages/MMARL/mmarl/framework/core/configs.py)
- [packages/MMARL/mmarl/framework/core/env/__init__.py](/packages/MMARL/mmarl/framework/core/env/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py](/packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py)
- [packages/MMARL/mmarl/framework/core/env/env_id.py](/packages/MMARL/mmarl/framework/core/env/env_id.py)
- [packages/MMARL/mmarl/framework/core/env/events/__init__.py](/packages/MMARL/mmarl/framework/core/env/events/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/events/base_event.py](/packages/MMARL/mmarl/framework/core/env/events/base_event.py)
- [packages/MMARL/mmarl/framework/core/env/playbooks/__init__.py](/packages/MMARL/mmarl/framework/core/env/playbooks/__init__.py)
- [packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py](/packages/MMARL/mmarl/framework/core/env/playbooks/base_playbook.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py](/packages/MMARL/mmarl/framework/envs/multiwalker/harl/multiwalker_interface.py)
- [packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py](/packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py)

</details>



本页概述了 MMARL 框架中支持的多智能体环境，包括它们的领域特定特征、协作任务和控制目标。有关基础环境集成层的实现细节，请参见 [环境接口系统](#2.5)。有关环境增强能力（事件、指标、剧本），请参见 [扩展机制](#5)。

---

## 支持的环境概览

MMARL 框架支持来自不同领域的四个协作型多智能体环境。每个环境都带来独特的协调挑战和控制目标：

| 环境 | 领域 | 智能体 | 任务 | 关键挑战 |
|------------|--------|--------|------|---------------|
| **MultiWalker** | 机器人 | 3 个双足行走器 | 搬运包裹穿越地形 | 物理协调、负载均衡 |
| **MAPDN** | 电力系统 | 6-33 台发电机 | 配电网电压控制 | 无功功率调度、电压稳定性 |
| **SUMO** | 交通控制 | 4-16 个路口 | 最小化车辆等待时间 | 交通流优化、拥堵管理 |
| **Overcooked** | 服务运营 | 2 个智能体 | 准备并交付订单 | 任务分配、空间协同 |

**来源：** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1), [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L44](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L44)

---

## 环境集成架构

下图说明了环境如何通过三层封装架构与 MMARL 框架集成：

```mermaid
graph TB
    subgraph "MMARL Framework Layer"
        A["BaseCustomizedEnv<br/>Orchestrator"]
        B["EnhancedMMARLEnv<br/>Hook Manager"]
    end
    
    subgraph "Interface Layer"
        C["MultiWalkerEnvInterface<br/>PettingZoo AEC → Parallel"]
        D["MapdnEnvInterface<br/>HARL Wrapper"]
        E["SumoEnvInterface<br/>TraCI Integration"]
        F["OvercookedInterface<br/>Layout Manager"]
    end
    
    subgraph "HARL Runner Layer"
        G["MMARLMultiWalkerEnv<br/>raw_env → parallel_env"]
        H["MapdnHARLEnv<br/>HarlEnvWithEvents"]
    end
    
    subgraph "Base Environment Layer"
        I["MultiWalkerEnv<br/>Box2D Physics"]
        J["VoltageControl<br/>pandapower Simulator"]
        K["TraCI<br/>SUMO Traffic Simulator"]
        L["Overcooked<br/>Grid World"]
    end
    
    A --> B
    B --> C
    B --> D
    B --> E
    B --> F
    
    C --> G
    D --> H
    
    G --> I
    H --> J
    E --> K
    F --> L
    
    style A fill:#e1f5ff,stroke:#333,stroke-width:2px
    style B fill:#e1ffe1,stroke:#333,stroke-width:2px
    style I fill:#fff4e1,stroke:#333,stroke-width:2px
    style J fill:#fff4e1,stroke:#333,stroke-width:2px
```

**关键组件：**

- **`EnhancedMMARLEnv`**：提供用于事件、剧本和指标的钩子系统，而无需修改基础环境代码
- **接口层**：封装第三方库以提供一致的 API（`step()`、`reset()`、`observation_space`、`action_space`）
- **HARL 层**：将环境转换为与 HARL 兼容的格式，包含向量化观测与全局状态
- **基础层**：原始环境实现（PettingZoo、pandapower、SUMO TraCI）

**来源：** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L158](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L158), [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L99](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L99)

---

## 环境特定实现

### MultiWalker（PettingZoo）

**核心类：**
- **`MultiWalkerEnv`**（[/multiwalker_base.py](/multiwalker_base.py)）：带双足行走器的 Box2D 物理仿真
- **`raw_env`**（[/multiwalker.py#L158](/multiwalker.py#L158)）：实现 PettingZoo API 的 AEC 环境封装器
- **`parallel_env`**（[/multiwalker.py#L460](/multiwalker.py#L460)）：用于同时动作执行的并行封装器
- **`BipedalWalker`**（[/multiwalker_base.py](/multiwalker_base.py)）：具有 4 个关节执行器的单个行走器智能体

**观测空间（31 维）：**
- 索引 0-13：行走器状态（躯干角度/速度、关节角度/速度、接地接触）
- 索引 14-23：LIDAR 传感器读数
- 索引 24-27：邻居相对位置（含噪声）
- 索引 28-30：包裹相对位置与角度（含噪声）

**动作空间：** 连续 4 维向量（每条腿的髋/膝关节力），范围 `[-1, 1]`

**瞬态扩展：**
- **`TransientMultiWalkerEnv`**（[/mw_transient_env.py#L149](/mw_transient_env.py#L149)）：用包裹重量、停运状态、角速度/角加速度、系统相位扩展观测空间
- 扩展观测：35 + N 维（N = 行走器数量）

**来源：** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L43](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L43)

---

### MAPDN（配电网）

**核心类：**
- **`VoltageControl`**（[/voltage_control_env.py#L44](/voltage_control_env.py#L44)）：基于 pandapower 的电压控制仿真器
- **`MapdnWrapperEnv`**（[/mapdn_env.py#L99](/mapdn_env.py#L99)）：封装 `VoltageControl` 以提供基于 dict 的观测 API
- **`MapdnHARLEnv`**（[/mapdn_env.py#L208](/mapdn_env.py#L208)）：与 HARL 兼容、支持事件的封装器

**三层架构：**
```
VoltageControl (pandapower) 
    ↓
MapdnWrapperEnv (dict API)
    ↓
MapdnHARLEnv (HARL format + events)
```

**控制模式：**
- **分布式**（mode="distributed"）：每台发电机是一个独立智能体（n_agents = n_generators）
- **去中心化**（mode="decentralised"）：智能体控制发电机分区（n_agents = n_zones - 1）**状态空间组件**（可通过 `state_space` 列表配置）：
- `"demand"`：母线上的有功/无功负荷需求
- `"pv"`：PV 发电机有功功率输出
- `"reactive"`：无功功率设定值（动作）
- `"vm_pu"`：母线电压幅值（标幺值）
- `"va_degree"`：母线电压相角（度）

**动作空间：** 每个智能体连续 1D，无功功率设定值范围为 `[action_bias - action_scale, action_bias + action_scale]`

**奖励函数：**
```python
reward = -voltage_barrier_loss * voltage_weight 
         - q_loss * q_weight 
         - line_loss * line_weight (optional)
         - dv_dq * dq_dv_weight (optional)
```

**瞬态扩展：**
- **`MapdnTransientInterface`**：添加电压导数观测用于瞬态检测
- **`LoadChangeEventManager`**（[/load_change.py#L15](/load_change.py#L15)）：实现带可配置倍乘系数的负荷扰动

**来源：** [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20)，[/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L44](/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L44)

---

### SUMO（交通控制）

**核心类：**
- **`SumoEnvInterface`**：SUMO 交通仿真器的 TraCI 包装器
- **`SumoLogger`**：收集交通相关指标（等待时间、拥堵水平）

**控制目标：** 通过自适应交通信号控制，最小化路口车辆等待时间

**观测空间：** 交通状态，包括车辆位置、速度、排队长度

**动作空间：** 信号灯相位选择

**注：** 完整实现细节位于 SUMO 包中（在提供的文件中未完整文档化）。

---

### Overcooked（服务运营）

**核心类：**
- **`OvercookedInterface`**：用于协作烹饪任务的网格世界环境
- 用于不同厨房配置的布局管理

**任务：** 在时间限制内协同完成订单（切配食材、烹饪、装盘、交付）

**观测空间：** 智能体位置、食材状态、订单队列

**动作空间：** 离散移动与交互动作

**注：** 完整实现细节位于 Overcooked 包中（在提供的文件中未完整文档化）。

---

## 观测与动作空间汇总

下图将环境配置映射到观测/动作空间维度：

```mermaid
graph LR
    subgraph "MultiWalker"
        MW_Base["Base: 31D obs<br/>4D continuous action"]
        MW_Trans["Transient: 35+N D obs<br/>4D continuous action"]
    end
    
    subgraph "MAPDN"
        MAPDN_Dist["Distributed:<br/>variable obs<br/>1D continuous action"]
        MAPDN_Dec["Decentralised:<br/>variable obs<br/>N_gen continuous action"]
    end
    
    subgraph "SUMO"
        SUMO["Variable agents<br/>Traffic state obs<br/>Discrete phase action"]
    end
    
    subgraph "Overcooked"
        OC["2 agents<br/>Grid world obs<br/>Discrete action"]
    end
    
    MW_Base --> MW_Trans
    MAPDN_Dist -.alternative.-> MAPDN_Dec
```

**观测空间维度：**

| 环境 | 基础维度 | 瞬态扩展 | 备注 |
|------------|-----------------|----------------------|-------|
| MultiWalker | 每个智能体 31 | +4+N（重量、故障、速度、加速度、相位） | N = walker 数量 |
| MAPDN Distributed | 可变（取决于 `state_space`） | +电压导数 | 填充到所有智能体中的最大长度 |
| MAPDN Decentralised | 可变（取决于 `state_space`） | +电压导数 | 基于区域的观测 |
| SUMO | 可变 | — | 交通状态 |
| Overcooked | 可变 | — | 网格世界状态 |

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L122](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L122)，[/packages/HARL/harl/envs/mapdn/mapdn_env.py#L111](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L111)

---

## 控制目标与奖励结构

### MultiWalker 奖励函数

**基础奖励组件：**
1. **前进进度：** `forward_reward * Δx_package * 130 / SCALE`（默认 `forward_reward=1.0`）
2. **Walker 塑形：** `-5.0 * |head_angle|`（鼓励水平头部朝向）
3. **跌倒惩罚：** `fall_reward`（默认 `-10.0`），每个跌倒的 walker 计一次
4. **终止惩罚：** 若包裹跌落或越过左侧边界，则为 `terminate_reward`（默认 `-100.0`）

**瞬态奖励扩展：**
- **相位自适应奖励**（[/phase_adaptive_reward.py#L13](/phase_adaptive_reward.py#L13)）：根据系统相位（稳态/瞬态/崩溃）调整奖励
  - **稳态相位：** 惩罚角速度方差与均值
  - **瞬态相位：** 鼓励收敛趋势（负 ω·α）
  - **崩溃相位：** 强惩罚（默认 `-50.0`）

**来源：** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L25](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L25)，[/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L31](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L31)

---

### MAPDN 奖励函数

**电压屏障损失：**
```python
voltage_loss = voltage_barrier(|v - v_nominal|)
```
支持的屏障类型：`"l1"`、`"l2"`、`"bowl"`、`"courant_beltrami"`、`"bump"`

**无功功率损失：**
```python
q_loss = mean(|q_mvar|)
```

**总奖励：**
```python
reward = -(voltage_weight * voltage_loss + q_weight * q_loss)
```

**附加惩罚：**
- 若潮流计算未能收敛，则为 `-200.0`
- 线路损耗与电压导数惩罚（可选）

**来源：** [/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L89](/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L89)

---

## 环境配置类

下图展示了环境设置的配置层级结构：

```mermaid
classDiagram
    class BaseEnvConfig {
        +to_harl_env_args() dict
        +get_default_metric_specs() list
    }
    
    class MultiWalkerEnvConfig {
        +scenario: str
        +n_walkers: int
        +terrain_length: int
        +max_cycles: int
        +terminate_reward: float
        +playbook_specs: list
        +metric_cfgs: list
    }
    
    class TransientEnvConfig {
        +baseline_compatible_obs: bool
        +transient_terrain_enabled: bool
        +terrain_roughness: float
    }
    
    class MapdnEnvConfig {
        +voltage_barrier_type: str
        +voltage_weight: float
        +q_weight: float
        +state_space: list
        +mode: str
        +scenario: str
    }
    
    BaseEnvConfig <|-- MultiWalkerEnvConfig
    MultiWalkerEnvConfig <|-- TransientEnvConfig
    BaseEnvConfig <|-- MapdnEnvConfig
```

**配置模式：**
1. 基础配置定义通用参数（场景、max_cycles）
2. 环境特定配置添加领域参数（例如 MAPDN 的 `voltage_barrier_type`）
3. 瞬态配置通过观测空间标志与地形参数进行扩展
4. `to_harl_env_args()` 方法转换为与 HARL 兼容的 dict 格式

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48)，[/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20)

---

## 扰动与事件系统

环境通过事件系统支持动态扰动（详见 [事件与剧本](#5.2)）：

### MultiWalker 扰动

**事件类型：**
- **`PackageWeightChange`**：修改 `package_weight` 倍乘系数（范围 0.5-2.0）
- **`WalkerOutage`**：将 walker 动作有效性降低 `reduction_factor`（范围 0.3-0.7）

**实现：** 在动作执行前于 `step()` 方法中应用（[/mw_transient_env.py#L294](/mw_transient_env.py#L294)）

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L294](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L294)

---

### MAPDN 扰动

**事件类型：**- **`LoadChangeEvent`**：将负载无功功率按可配置因子进行乘法缩放
- **`PvStopEvent`**：将特定发电机动作置零（模拟 PV 故障停机）

**实现：** 
- `LoadChangeEventManager`（[/load_change.py#L15](/load_change.py#L15)）修改 `powergrid.load["q_mvar"]`
- `VoltageControl.step()`（[/voltage_control_env.py#L225](/voltage_control_env.py#L225)）中的 PV 停止逻辑

**随机触发：**
- 训练期间基于概率的激活
- 可配置的持续时间窗口

**来源：** [/packages/HARL/harl/envs/mapdn/events/load_change.py#L15](/packages/HARL/harl/envs/mapdn/events/load_change.py#L15), [/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L225](/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L225)

---

## 课程学习集成

环境通过课程剧本支持分阶段训练（详见 [课程学习](#5.3)）：

**MultiWalker 课程：**
- **阶段 1（0-20M steps）：** 无扰动的基线训练
- **阶段 2（20M-30M steps）：** 引入权重变化（5% 触发概率）
- **阶段 3（30M-40M steps）：** 增加 walker 故障（5% 触发概率）

**MAPDN 课程：**
- **阶段 1：** 基线电压控制
- **阶段 2：** 小负载变化
- **阶段 3：** 大负载扰动与 PV 故障停机

**配置：** 在 `CurriculumPlaybookParams` 中定义，并通过 `stages` 列表指定 `start_step`、`end_step`、`event_type` 和 `trigger_prob`。

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L86](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L86)

---

## 评估网格配置

为进行系统化评估，环境通过 `TransientGridPlaybook` 支持参数网格测试：

**MultiWalker 评估网格：**
- **权重缩放：** 4 种变体（L=large，S=small，NL=no-load，NS=no-small）
- **故障配置：** 3 个 walkers × 2 个缩放 = 6 种组合
- **总场景：** 10 种单扰动配置

**MAPDN 评估网格：**
- **负载倍率：** 10 组，覆盖 0.2-2.0 范围
- **故障配置：** 按区域的 PV 故障停机

**实现：** `TransientGridParams` 定义网格参数，`TransientGridPlaybook.get_events()` 为每个评估 episode 生成事件规范。

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L195](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L195)

---

## 环境特定指标

每个环境通过指标系统收集领域特定指标（参见 [指标系统](#5.1)）：

| Environment | 关键指标 | 实现 |
|------------|-------------|----------------|
| MultiWalker | `package_angle`、`package_velocity`、`forward_progress`、`walker_falls`、`transient_phase` | `PettingZooMWLogger`、`TransientPhaseMetric` |
| MAPDN | `voltage_deviation`、`line_loss`、`q_loss`、`solvable_ratio` | `MAPDNLogger` |
| SUMO | `waiting_times`、`congestion_level`、`throughput` | `SumoLogger` |
| Overcooked | `order_completion_rate`、`coordination_efficiency` | `OvercookedLogger` |

**瞬态阶段检测：** `TransientPhaseMetric` 基于对角动态的滑动窗口分析，将系统状态分类为稳态/瞬态/崩溃（参见 [瞬态检测框架](#8)）。

**来源：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py)（文件中未完全展示）