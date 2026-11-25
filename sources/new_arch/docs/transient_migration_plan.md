# 稳态/暂态框架迁移与实施方案

> **文档状态**: Draft
> **目标**: 将基于 MultiWalker 验证的"稳态/暂态自适应强化学习框架"迁移至 MAPDN (电力调度)、SUMO (交通管控) 和 Overcooked (服务运营) 环境。
> **核心引用**: MultiWalker Transient Implementation (`packages/MMARL_custom/.../multiwalker_transient`), Paper (`.ai/paper.tex`)

## 1. 核心机制总结 (The "Transient" Core)

本框架的核心在于突破传统马尔可夫决策过程（MDP）仅观测“当前状态”的局限，引入**高阶导数**信息来精准判定系统所处的物理阶段，并据此动态调整奖励机制。

### 1.1 稳态量化判定 (Detector)

**核心思想**: 只有当系统的**速度**（一阶导数）趋零，且**加速度**（二阶导数）也趋零（或指向稳定点）时，才认为系统进入“真稳态”。

* **实现类**: `TransientDetector`
* **输入**: 核心状态 $x$ 的历史窗口 $W$ (Window Size)。
* **判定逻辑**:

| 阶段 | 判定条件 (逻辑与) | 物理含义 |
| :--- | :--- | :--- |
| **Collapse (崩溃)** | 1. 状态越界 $x \notin [x_{min}, x_{max}]$ <br> **OR** <br> 2. 速度过大 $|\bar{x}'| > \delta_{collapse}$ | 系统失控，发生不可逆故障。 |
| **Steady (稳态)** | 1. **低速**: $|\bar{x}'|_W \leq \delta_{steady}$ <br> 2. **震荡衰减**: $Var(x_{recent}) \leq Var(x_{early})$ <br> 3. **加速度稳定**: $|\bar{x}''|_W \leq \delta_{jerk}$ | 系统平滑运行，无剧烈波动。 |
| **Transient (暂态)** | **NOT** Collapse **AND** **NOT** Steady | 系统受扰动后的回复过程，允许速度较大，但应具备回稳趋势。 |

### 1.2 阶段化动态奖励 (Adaptive Reward)

**核心思想**: 解决“目标奖励压制暂态回稳”的矛盾。构建统一的奖励框架，由目标、约束、阶段适配三部分组成，根据系统阶段动态调整权重。

* **抽象奖励公式 (Based on Paper)**:
    $$ R = w_1 R_{\text{target}} + w_2 R_{\text{constraint}} + w_3 R_{\text{stage}} $$

* **分模块定义**:
    1. **目标奖励 ($R_{\text{target}}$)**: 引导状态收敛至目标。
        * 静态目标: $-\rho(x - C_0)$
        * 动态目标: $-\rho(x - c(x))$ (如随流量变化的最优等待时间)
    2. **约束奖励 ($R_{\text{constraint}}$)**: 基于障碍函数 (Barrier Function) 的硬安全约束。
        * 公式: $-\beta e^{\alpha|x - L/U|}$ (越界时指数惩罚，安全区内为 0)
    3. **阶段适配奖励 ($R_{\text{stage}}$)**: 适配当前阶段的特殊需求。
        * **暂态期**: $-\lambda(\overline{|x''|}_W^2)$。**核心差异**: 重点惩罚**加速度波动**，而**容忍状态偏离**。允许激进的回稳操作。
        * **稳态期**: $-(\overline{|x'|}_W + \text{Var}_W(x))$。重点惩罚**变化率**和**方差**，鼓励平滑。

* **动态权重策略**:

| 阶段 | 权重调整逻辑 | 策略意图 |
| :--- | :--- | :--- |
| **Steady** | **提升 $w_1$, 降低 $w_3$** | **精准收敛**: 强化对目标的逼近，限制微小波动。 |
| **Transient** | **降低 $w_1$, 提升 $w_3$** | **趋势优先**: 降低对“当前偏差”的敏感度（容忍 $R_{target}$ 损失），全力优化“回稳平滑度”（$R_{stage}$），避免保守策略。 |
| **Collapse** | **大幅提升 $w_2$** | **安全兜底**: 强力惩罚越界行为。 |

---

## 2. MultiWalker 参考实现 (Reference Implementation)

作为框架的首个验证环境，MultiWalker 提供了核心组件的参考实现。

### 2.1 核心定义
*   **核心状态**: 抬杆夹角 $\theta$。
*   **动态目标**: $c(x) = \text{TerrainSlope} + 15^\circ$（随地形变化的动态平衡角度）。
*   **安全约束**: $\theta \in [10^\circ, 60^\circ]$。

### 2.2 实现细节
*   **Detector**: `TransientDetector` (`window_size=15`, `delta_steady=2.0`).
*   **Reward**: 采用了上述抽象框架的变体实现 `PhaseAdaptiveRewardShaper`。
    *   $R_{target}$: 隐含在 Forward Reward 和 Angle Penalty 中。
    *   $R_{constraint}$: 跌倒惩罚 (Fall Penalty)。
    *   $R_{stage}$:
        *   稳态权重: $(w_v, w_{var}, w_{trend}) = (0.4, 0.4, 0.2)$
        *   暂态权重: $(w_v, w_{var}, w_{trend}) = (0.2, 0.2, 0.6)$

---

## 3. MAPDN (电力调度) 迁移方案

**场景描述**: 模拟有源配电网电压控制。在光伏波动或线路故障下，控制储能和无功补偿装置维持母线电压稳定。

### 3.1 核心定义

* **核心状态 ($x$)**: 母线电压偏差 $\Delta V = V - V_{ref}$ (标幺值 pu)。
  * $V_{ref} = 1.0$ pu.
  * 安全范围: $[0.95, 1.05]$ pu.
* **时间尺度**: **1 Step = 5 秒**。属于分钟级/秒级控制（如变压器分接头、无功补偿），而非毫秒级逆变器控制。

### 3.2 组件设计

#### A. Observation Space Extension

在原始观测基础上，通过 `Override` 注入扩展维度：

1. **高阶状态**: $[V, \dot{V}, \ddot{V}]$ (归一化)。
2. **扰动标识**: `disturbance_type` (One-hot: None, LoadFluctuation, GeneratorTrip, LineTrip)。
3. **负荷预测**: 未来 N 步的负荷趋势 (可选)。

#### B. Transient Detector Config

* `window_size`: 10 (对应现实 **50秒**)。电力系统通常需要几十秒来确认电压是否稳定。
* `delta_steady`: $0.005$ pu/step (即 $0.001$ pu/s)。
* `delta_collapse`: $0.05$ pu/step (即 $0.01$ pu/s，电压快速跌落)。
* `jerk_threshold`: $0.002$ pu/step²。

#### C. Reward Design (Voltage Stability Strategy)

**策略调整**: 鉴于 MAPDN 原始环境已包含完善的障碍函数（处理电压越限惩罚），本方案**直接复用现有障碍函数**，仅叠加稳态/暂态奖励。

* **公式**:
    $$ R = R_{original}(includes\ barrier) + w_{stage} R_{stage} $$
  * $R_{original}$: MAPDN 原有奖励（含目标引导和越限惩罚）。
  * $R_{stage}$: `PhaseAdaptiveRewardShaper` (重点在于暂态期的趋势引导)。

* **权重配置**:
  * **稳态**: $w_{stage}=0.2$ (主要依赖原有 Reward 维持电压)。
  * **暂态**: $w_{stage}=0.5$ (提升趋势项权重，鼓励在原有 Reward 惩罚下仍积极寻找回稳路径)。

### 3.3 实施步骤

1. 创建 `customized_envs/mapdn_transient`。
2. 实现 `MAPDNTransientInterface` (继承 `MAPDNEnvInterface`)，重写 `get_obs`。
3. 配置 `TransientDetector` 参数。

---

## 4. SUMO (交通管控) 迁移方案

**场景描述**: 城市交通信号控制。在早晚高峰或交通事故下，动态调整红绿灯相位，防止死锁并最大化通行效率。

### 4.1 核心定义

* **核心状态 ($x$)**: 交叉口最大等待时间 $T_{max}$ (秒)。
* **时间尺度**: **1 Step = 3 分钟** (180s)。这是宏观调控步长。
* **动态目标 ($c(x)$)**: $T_{optimal}(Flow)$。目标值不是固定的 0，而是随当前流量变化的"理论最优通行时间"。
  * 低流量时 $T_{optimal} \approx 20s$。
  * 高流量时 $T_{optimal} \approx 60s$。
* **动态特性**: 慢动态，大惯性。3 分钟一步意味着无法进行秒级相位控制，而是调整配时方案。

### 4.2 组件设计

#### A. Observation Space Extension

1. **高阶状态**: $[T_{max}, \dot{T}_{max}]$。
2. **交通流状态**: `current_flow_rate` (归一化流量)。
3. **相位状态**: `current_phase_id` (虽然决策间隔大，但仍需知晓当前方案)。

#### B. Transient Detector Config (时间粒度适配)

由于 Step=3min 极大，传统窗口判稳面临挑战。

* **挑战**: `window_size=15` 意味着 45 分钟，无法及时捕捉交通流变化（早晚高峰可能仅持续 1-2 小时）。
* **方案 A (推荐)**: **降低仿真步长**。将决策间隔调整为 **30秒** 或 **1分钟**，以获得更细腻的控制颗粒度。
* **方案 B (维持 3min)**: 极大压缩窗口。
  * `window_size`: **3** (对应 9 分钟)。仅利用最近 3 个点判断趋势。
  * `delta_steady`: 10.0 s (3分钟内的平均等待时间波动)。
  * **注意**: 此方案下，二阶导数（加速度）的计算噪音会非常大，建议主要依赖一阶导数（趋势）。

#### C. Reward Design (Traffic Flow Strategy)

重点在于奖励“拥堵消散”。

* **公式**:
    $$ R = -(T_{max} - T_{optimal}) - w_{stage} R_{trend} $$
* **策略**:
  * **稳态 (低流量)**: 强力惩罚 $T_{max}$ 的方差，避免信号灯频繁切换导致的车辆走走停停。
  * **暂态 (高峰/事故)**: 此时 $T_{max}$ 必然升高。**关键奖励项**是 $\dot{T}_{max} < 0$ (队列正在缩短)。只要队列在缩短，给予正向激励，即使当前 $T_{max}$ 很高。

### 4.3 实施步骤

1. 创建 `customized_envs/sumo_transient`。
2. 实现 `SumoTransientInterface`。
3. 开发 **动态目标计算器** $T_{optimal}(Flow)$。
4. 定制 `TrafficTrendReward`。

---

## 5. Overcooked (服务运营) 迁移方案

**场景描述**: 模拟多智能体厨房协作。在突发订单潮（Lunch Rush）或设备故障（如锅起火）下，动态调整任务分配以维持出餐效率。

### 5.1 核心定义

*   **核心状态 ($x$)**: 订单平均等待时间 $T_{avg}$ 或 积压订单数 $N_{backlog}$。
*   **时间尺度**: **1 Step = 1 秒**。属于快节奏实时决策。
*   **动态目标 ($c(x)$)**: $T_{optimal}(OrderRate)$。
    *   低单量时 $T_{optimal} \approx \text{CookingTime}$。
    *   高单量时 $T_{optimal} \approx \text{CookingTime} + \text{QueueDelay}$。

### 5.2 组件设计

#### A. Observation Space Extension
1.  **高阶状态**: $[N_{backlog}, \dot{N}_{backlog}]$ (订单增长率)。
2.  **扰动标识**: `event_type` (Normal, RushHour, FireAccident, MachineFailure)。
3.  **环境状态**: `pot_status` (Empty/Cooking/Burning/Ready), `fire_spread_rate`.

#### B. Transient Detector Config
*   `window_size`: 20 (20秒)。厨房状态变化较快，但需过滤掉单个订单完成带来的抖动。
*   **判定逻辑**:
    *   **Collapse**: $N_{backlog} > 10$ (爆单) 或 `fire_area > threshold` (火势失控)。
    *   **Steady**: 订单产生速率 $\approx$ 完成速率，且 $N_{backlog}$ 稳定。
    *   **Transient**: 突发 Rush Hour 导致 $N_{backlog}$ 激增，或火灾导致停工。

#### C. Reward Design (Service Strategy)
重点在于**压力下的恢复能力**。

*   **公式**:
    $$ R = R_{delivery} + w_{barrier} R_{fire} + w_{stage} R_{stage} $$
    *   $R_{delivery}$: 原有出餐奖励（目标奖励）。
    *   $R_{fire}$: 障碍函数，火势越大惩罚呈指数增长。
    *   $R_{stage}$:
        *   **稳态**: 惩罚空闲时间 (Idle Penalty)，追求极致效率。
        *   **暂态 (Rush/Fire)**: 暂时容忍订单积压，**重奖危机处理行为** (如灭火、清理积压)，即奖励 $\dot{N}_{backlog} < 0$ 或 $\dot{Area}_{fire} < 0$ 的趋势。

### 5.3 实施步骤
1.  创建 `customized_envs/overcooked_transient`。
2.  扩展 `OvercookedInterface`，计算订单积压的一阶/二阶导数。
3.  实现 `KitchenCrisisReward`。

---

## 6. 实施路线图 (Implementation Roadmap)

本方案将利用 MMARL 框架的 `CustomizedEnv` + `Override` 机制，实现**零侵入式**扩展。

### Phase 1: 基础设施 (Infrastructure)

* **Task 1.1**: 将 `TransientDetector` 和 `PhaseAdaptiveRewardShaper` 提取为通用组件（目前在 multiwalker 下）。
  * 位置建议: `mmarl/framework/core/components/transient/`
* **Task 1.2**: 定义通用的 `TransientEnvConfig` 基类。

### Phase 2: MAPDN 迁移 (Power Grid)

* **Task 2.1**: 创建 `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient`。
* **Task 2.2**: 实现 `MAPDNTransientInterface`，注入三阶导数观测。
* **Task 2.3**: 配置 `exp_config.py`，设定电力系统专用参数。

### Phase 3: SUMO 迁移 (Traffic)

* **Task 3.1**: 创建 `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_transient`。
* **Task 3.2**: 开发 `TrafficFlowEstimator` 用于计算动态目标 $T_{optimal}$。
* **Task 3.3**: 实现周期性滤波的 `SumoTransientDetector`。

### Phase 4: Overcooked 迁移 (Service)

* **Task 4.1**: 创建 `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient`。
* **Task 4.2**: 扩展 `OvercookedInterface`，计算订单积压的导数。
* **Task 4.3**: 实现 `KitchenCrisisReward`。

### Phase 5: 验证与调优 (Evaluation)

* **Task 5.1**: 在 MAPDN 上进行负荷阶跃测试，验证电压恢复速度。
* **Task 5.2**: 在 SUMO 上进行早晚高峰测试，验证队列消散效率。
* **Task 5.3**: 在 Overcooked 上进行 Rush Hour 测试，验证危机恢复能力。
* **Task 5.4**: 对比 Baseline (纯稳态奖励)，输出消融实验报告。
