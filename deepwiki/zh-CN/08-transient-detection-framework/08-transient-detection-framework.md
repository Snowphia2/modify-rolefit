# 瞬态检测框架

<details>
<summary>相关源文件</summary>

以下文件被用作生成此 wiki 页面时的上下文：

- [packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py)
- [packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/early_stop_metric.py](/packages/MMARL/mmarl/framework/envs/mapdn/mmarl/metrics/early_stop_metric.py)
- [packages/MMARL/mmarl/framework/envs/sumo/mmarl/metrics/base_metric.py](/packages/MMARL/mmarl/framework/envs/sumo/mmarl/metrics/base_metric.py)
- [packages/MMARL/mmarl/framework/tools/checkpoint_eval.py](/packages/MMARL/mmarl/framework/tools/checkpoint_eval.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/exp_config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/mw_transient_reward_env.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/mw_transient_reward_env.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/config.py)
- [packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py)
- [sources/new_arch/eval_runs/260108/terrain_comparison/eval.py](/sources/new_arch/eval_runs/260108/terrain_comparison/eval.py)
- [sources/new_arch/eval_runs/260109/mapdn_baseline/eval.py](/sources/new_arch/eval_runs/260109/mapdn_baseline/eval.py)
- [sources/new_arch/eval_runs/checkpoints.py](/sources/new_arch/eval_runs/checkpoints.py)
- [sources/new_arch/runs/260107/transient_continuous_phase2/eval_single_disturbance_config.py](/sources/new_arch/runs/260107/transient_continuous_phase2/eval_single_disturbance_config.py)
- [sources/new_arch/runs/260112/split_outage_curriculum/run_all.sh](/sources/new_arch/runs/260112/split_outage_curriculum/run_all.sh)
- [sources/new_arch/runs/260112/split_weight_curriculum/config_phase_reward.py](/sources/new_arch/runs/260112/split_weight_curriculum/config_phase_reward.py)
- [sources/new_arch/runs/260113/mapdn_transient_curriculum/config_phase.py](/sources/new_arch/runs/260113/mapdn_transient_curriculum/config_phase.py)
- [sources/new_arch/runs/260113/mapdn_transient_curriculum/phase_sweep.yaml](/sources/new_arch/runs/260113/mapdn_transient_curriculum/phase_sweep.yaml)
- [sources/new_arch/runs/260113/mapdn_transient_curriculum/run_all.sh](/sources/new_arch/runs/260113/mapdn_transient_curriculum/run_all.sh)
- [sources/new_arch/runs/260116/variable_n_curriculum/run.sh](/sources/new_arch/runs/260116/variable_n_curriculum/run.sh)

</details>



## 概述

瞬态检测框架为经历动态扰动的多智能体强化学习环境提供基于阶段的观测扩展与奖励塑形。系统由三个核心组件组成：

1. **`TransientDetectorConfig`**：基于窗口的阶段分类器（STEADY/TRANSIENT/COLLAPSE）
2. **`PhaseAdaptiveRewardConfig`**：依赖阶段的奖励权重配置文件
3. **扩展后的观测空间**：扰动指示器 + 速度/加速度 + 阶段编码

该框架在三种环境类型中实现：
- **MultiWalker**：包裹角度稳定性（携带包裹任务）
- **MAPDN**：电压控制（电网管理）
- **SUMO**：队列长度管理（交通控制）

**关键实现模式：**
```
Environment → _update_dynamics() → TransientDetector.classify() → 
system_phase_code → Extended Observation → PhaseAdaptiveRewardShaper.compute()
```

**来源：**
- [/packages/MMARL/mmarl/framework/core/components/transient.py#L1](/packages/MMARL/mmarl/framework/core/components/transient.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1)

## 核心组件架构

### 瞬态检测数据流

```mermaid
graph TB
    subgraph "MultiWalkerEnv"
        pkg_angle["self.package.angle"]
        angle_hist["self.angle_history<br/>list[float]"]
        vel_hist["self.velocity_history<br/>list[float]"]
        phase_code["self.system_phase_code<br/>int (0/1/2)"]
    end
    
    subgraph "_update_dynamics()"
        read_vel["pkg.angularVelocity"]
        calc_acc["(vel - prev_vel) / dt"]
        append_hist["angle_history.append()"]
    end
    
    subgraph "TransientPhaseMetric.after_step()"
        extract["angle_history[-W:]"]
        classify["detector.classify()"]
        set_phase["env.system_phase_code = phase"]
    end
    
    subgraph "BipedalWalker.get_observation()"
        base_obs["super().get_observation()<br/>24 dims"]
        weight_norm["env.package_weight / 2.0"]
        outage_hot["env.outage_status.astype(float)"]
        vel_norm["clip(vel / 2π, -1, 1)"]
        acc_norm["clip(acc / 4π, -1, 1)"]
        concat["concatenate([base, weight,<br/>outage, vel, acc, phase])"]
    end
    
    subgraph "PhaseAdaptiveRewardShaper.compute()"
        get_weights["_get_phase_weights(phase)"]
        calc_vel["mean(velocity_history)"]
        calc_var["var(angle_history)"]
        calc_trend["_compute_trend()"]
        blend["w1*vel + w2*var + w3*trend"]
    end
    
    pkg_angle --> angle_hist
    read_vel --> calc_acc
    calc_acc --> append_hist
    append_hist --> angle_hist
    append_hist --> vel_hist
    
    angle_hist --> extract
    extract --> classify
    classify --> set_phase
    set_phase --> phase_code
    
    base_obs --> concat
    weight_norm --> concat
    outage_hot --> concat
    vel_norm --> concat
    acc_norm --> concat
    phase_code --> concat
    
    phase_code --> get_weights
    vel_hist --> calc_vel
    angle_hist --> calc_var
    angle_hist --> calc_trend
    get_weights --> blend
    calc_vel --> blend
    calc_var --> blend
    calc_trend --> blend
```

**关键方法与状态变量：**

| 组件 | 方法/变量 | 类型 | 目的 |
|-----------|----------------|------|---------|
| `MultiWalkerEnv` | `self.angle_history` | `list[float]` | 滑动窗口缓冲区（最多 20 步） |
| `MultiWalkerEnv` | `self.velocity_history` | `list[float]` | 角速度缓冲区 |
| `MultiWalkerEnv` | `self.system_phase_code` | `int` | 当前阶段（0/1/2） |
| `MultiWalkerEnv` | `_update_dynamics()` | method | 计算导数并更新缓冲区 |
| `BipedalWalker` | `get_observation()` | method | 使用瞬态信息扩展基础观测 |
| `TransientPhaseMetric` | `after_step()` | method | 调用检测器并设置阶段编码 |
| `PhaseAdaptiveRewardShaper` | `compute()` | method | 计算阶段自适应奖励 |

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L341](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L341)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L23](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L23)

### Hook 集成生命周期

```mermaid
sequenceDiagram
    participant Runner as HARL Runner
    participant Env as MultiWalkerEnv
    participant Walker as BipedalWalker
    participant Metric as TransientPhaseMetric
    participant Shaper as PhaseAdaptiveRewardShaper
    
    Note over Runner,Shaper: Episode Start
    Runner->>Env: reset()
    Env->>Env: self.angle_history.clear()
    Env->>Env: self.velocity_history.clear()
    Env->>Env: self.system_phase_code = 0
    Env->>Metric: on_reset(transition)
    
    Note over Runner,Shaper: Step Execution Loop
    loop Each Step
        Runner->>Env: step(action, agent_id, is_last)
        Env->>Env: world.Step() [Box2D physics]
        
        alt is_last
            Env->>Env: scroll_subroutine()
            Env->>Env: _update_dynamics()
            Note right of Env: package_angle_velocity = pkg.angularVelocity<br/>package_angle_acceleration = (vel - prev_vel) / dt<br/>angle_history.append(pkg.angle)<br/>velocity_history.append(vel)
            
            Env->>Env: _compute_observations()
            loop For each walker
                Env->>Walker: get_observation()
                Walker->>Walker: base_obs = super().get_observation()
                Walker->>Env: Read env.system_phase_code
                Walker->>Env: Read env.package_weight, env.outage_status
                Walker->>Walker: Concatenate extended dims
                Walker-->>Env: Return obs (31+N+4 dims)
            end
            
            Env->>Env: _compute_extra_rewards()
            Env->>Shaper: compute(phase, angle_hist, vel_hist)
            Shaper->>Shaper: _get_phase_weights(phase)
            Shaper->>Shaper: Calculate velocity, variance, trend
            Shaper-->>Env: Return shaped_reward
            
            Env->>Metric: after_step(transition)
            Metric->>Metric: Extract angle_history[-W:]
            Metric->>Metric: detector.classify(angles)
            Metric->>Env: env.system_phase_code = phase
        end
    end
    
    Note over Runner,Shaper: Episode End
    Runner->>Metric: on_episode_end(episode_stats)
    Metric->>Metric: Aggregate phase statistics
```

**Hook 执行顺序：**

| 顺序 | Hook | 所有者 | 方法 | 目的 |
|-------|------|-------|--------|---------|
| 1 | `on_reset` | `EnhancedMMARLEnv` | 调用所有指标/事件 | 清除 episode 状态 |
| 2 | `before_step` | 剧本/事件 | 应用扰动 | 注入瞬态条件 |
| 3 | (physics) | `Box2D.b2World` | `Step()` | 模拟 1/50 秒 |
| 4 | `_update_dynamics` | `MultiWalkerEnv` | 更新缓冲区 | 计算 x'、x'' |
| 5 | `after_step` | `TransientPhaseMetric` | `detector.classify()` | 更新阶段编码 |
| 6 | `get_observation` | `BipedalWalker` | 扩展观测 | 添加瞬态信息 |
| 7 | `_compute_extra_rewards` | `MultiWalkerEnv` | 调用塑形器 | 计算塑形后的奖励 |
| 8 | `on_episode_end` | 指标 | 聚合统计 | 收集 episode 指标 |

**来源：**- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L212](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L212)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L297](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L297)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50)

## 阶段分类算法

`TransientDetector.classify()` 方法实现了一个基于窗口的阶段分类器，用于分析状态变量的导数。该算法使用三条检测准则：

**分类实现：**

```
Input: history (list[float]) - last W observations
Output: phase_code (int) - 0=STEADY, 1=TRANSIENT, 2=COLLAPSE

1. Compute derivatives:
   velocity = (history[-1] - history[0]) / (len(history) - 1)
   acceleration = (history[-1] - 2*history[-2] + history[-3]) / dt²

2. Check COLLAPSE conditions:
   IF any(history < safe_range[0] OR history > safe_range[1]):
       RETURN 2  # Out of bounds
   IF abs(velocity) > delta_collapse:
       RETURN 2  # Rapid divergence
   IF velocity * acceleration > 0:  # Same sign = diverging
       RETURN 2  # Accelerating away

3. Check STEADY conditions:
   IF abs(velocity) <= delta_steady:
       IF velocity * acceleration <= 0:  # Opposite signs = converging
           RETURN 0  # Stable and converging

4. Otherwise:
   RETURN 1  # TRANSIENT (converging but not stable)
```

**阶段状态机：**

```mermaid
stateDiagram-v2
    [*] --> STEADY
    
    STEADY --> STEADY: "abs(v) ≤ δ_steady<br/>v·a ≤ 0"
    STEADY --> TRANSIENT: "abs(v) > δ_steady<br/>v·a ≤ 0"
    STEADY --> COLLAPSE: "x ∉ safe_range OR<br/>abs(v) > δ_collapse OR<br/>v·a > 0"
    
    TRANSIENT --> STEADY: "abs(v) ≤ δ_steady<br/>v·a ≤ 0"
    TRANSIENT --> TRANSIENT: "abs(v) > δ_steady<br/>v·a ≤ 0"
    TRANSIENT --> COLLAPSE: "x ∉ safe_range OR<br/>abs(v) > δ_collapse OR<br/>v·a > 0"
    
    COLLAPSE --> TRANSIENT: "x ∈ safe_range AND<br/>abs(v) ≤ δ_collapse AND<br/>v·a ≤ 0"
    COLLAPSE --> COLLAPSE: "Otherwise"
    COLLAPSE --> [*]: "Episode termination"
```

**参数调优关系：**

| 参数 | 公式 | MultiWalker | MAPDN | SUMO |
|-----------|---------|-------------|-------|------|
| `window_size` | `2-4 × control_period` | 15 步（0.3s） | 10 步（50s） | 20 步（100s） |
| `delta_steady` | `0.5-1% × range / step` | 0.02 rad/step | 0.005 pu/step | 2 veh/step |
| `delta_collapse` | `5-10 × delta_steady` | 0.1 rad/step | 0.05 pu/step | 10 veh/step |
| `jerk_threshold` | `delta_collapse / window` | 0.01 rad/step² | 0.002 pu/step² | 0.5 veh/step² |
| `safe_range` | `nominal ± margin` | (-π/4, π/4) | (0.95, 1.05) pu | (0, capacity) |

**来源：**
- [/packages/MMARL/mmarl/framework/core/components/transient.py#L1](/packages/MMARL/mmarl/framework/core/components/transient.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50)

## 配置数据类

### TransientDetectorConfig 结构

`TransientDetectorConfig` 是一个用于配置阶段分类器的数据类。它通过 `MetricSpec.params` 传递给 `TransientPhaseMetric`。

**数据类定义：**
```python
@dataclass
class TransientDetectorConfig:
    window_size: int          # Sliding window length
    delta_steady: float       # Velocity threshold (steady → transient)
    delta_collapse: float     # Velocity threshold (transient → collapse)
    jerk_threshold: float     # Acceleration change rate threshold
    safe_range: tuple[float, float]  # (min, max) operational bounds
```

**按环境划分的工厂函数：**

| 环境 | 工厂函数 | 文件位置 |
|-------------|------------------|---------------|
| MultiWalker | `get_multiwalker_detector_config()` | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15) |
| MAPDN | `get_mapdn_detector_config()` | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54) |
| SUMO | （在配置中内联） | [/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/exp_config.py) |

**特定于环境的配置：**

```mermaid
graph TB
    subgraph "TransientDetectorConfig"
        base["@dataclass<br/>window_size: int<br/>delta_steady: float<br/>delta_collapse: float<br/>jerk_threshold: float<br/>safe_range: tuple"]
    end
    
    subgraph "MultiWalker"
        mw_cfg["window_size=15<br/>delta_steady=0.02<br/>delta_collapse=0.1<br/>jerk_threshold=0.01<br/>safe_range=(-π/4, π/4)"]
        mw_var["Tracked: package.angle<br/>Unit: radians<br/>Step: 0.02s (50Hz)"]
    end
    
    subgraph "MAPDN"
        mapdn_cfg["window_size=10<br/>delta_steady=0.005<br/>delta_collapse=0.05<br/>jerk_threshold=0.002<br/>safe_range=(0.95, 1.05)"]
        mapdn_var["Tracked: voltage magnitude<br/>Unit: per-unit (pu)<br/>Step: 5s"]
    end
    
    subgraph "SUMO"
        sumo_cfg["window_size=20<br/>delta_steady=2.0<br/>delta_collapse=10.0<br/>jerk_threshold=0.5<br/>safe_range=(0, capacity)"]
        sumo_var["Tracked: queue_length<br/>Unit: vehicles<br/>Step: 5s"]
    end
    
    base --> mw_cfg
    base --> mapdn_cfg
    base --> sumo_cfg
    mw_cfg --> mw_var
    mapdn_cfg --> mapdn_var
    sumo_cfg --> sumo_var
```

**在环境配置中的用法：**

```python
# In TransientEnvConfig.__post_init__()
self.metric_cfgs = [
    MetricSpec(
        name="transient_phase",
        impl_id="multiwalker.transient_phase",
        params=get_multiwalker_detector_config(),  # Returns TransientDetectorConfig
    ),
]
```

**来源：**
- [/packages/MMARL/mmarl/framework/core/components/transient.py#L1](/packages/MMARL/mmarl/framework/core/components/transient.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54)

### PhaseAdaptiveRewardConfig 结构

`PhaseAdaptiveRewardConfig` 定义了特定阶段的奖励权重和归一化尺度。它通过 `env_args["custom"]["reward_config"]` 传递给 `PhaseAdaptiveRewardShaper`。

**数据类定义：**
```python
@dataclass
class PhaseAdaptiveRewardConfig:
    # Phase-specific weights (used by _get_phase_weights())
    steady_velocity_weight: float      # Penalize mean velocity in STEADY
    steady_variance_weight: float      # Penalize angle variance in STEADY
    transient_trend_weight: float      # Reward recovery trend in TRANSIENT
    collapse_penalty: float            # Fixed penalty in COLLAPSE
    
    # Normalization scales (used in compute())
    velocity_scale: float              # Normalize velocity term
    variance_scale: float              # Normalize variance term
    trend_scale: float                 # Normalize trend term
    global_scale: float                # Overall shaped reward scale
```

**阶段相关的权重计算：**

```mermaid
graph TB
    subgraph "PhaseAdaptiveRewardShaper._get_phase_weights()"
        phase_input["phase: int (0/1/2)"]
        
        steady_weights["phase == 0<br/>velocity_weight=0.5<br/>variance_weight=0.3<br/>trend_weight=0.2"]
        
        transient_weights["phase == 1<br/>velocity_weight=0.2<br/>variance_weight=0.3<br/>trend_weight=0.5"]
        
        collapse_penalty["phase == 2<br/>return collapse_penalty<br/>(-50.0)"]
    end
    
    subgraph "PhaseAdaptiveRewardShaper.compute()"
        calc_velocity["velocity_term = -mean(vel_hist) / velocity_scale"]
        calc_variance["variance_term = -var(angle_hist) / variance_scale"]
        calc_trend["trend_term = -_compute_trend() / trend_scale"]
        
        blend["shaped_reward = w1*vel + w2*var + w3*trend"]
        scale["final_reward = shaped_reward * global_scale"]
    end
    
    phase_input --> steady_weights
    phase_input --> transient_weights
    phase_input --> collapse_penalty
    
    steady_weights --> calc_velocity
    transient_weights --> calc_velocity
    calc_velocity --> blend
    calc_variance --> blend
    calc_trend --> blend
    blend --> scale
```

**默认参数值：**

| 参数 | MultiWalker | MAPDN | SUMO | 用途 |
|-----------|-------------|-------|------|---------|
| `steady_velocity_weight` | 0.5 | 0.4 | 0.4 | 在 STEADY 中惩罚振荡 |
| `steady_variance_weight` | 0.3 | 0.4 | 0.3 | 在 STEADY 中惩罚离散度 |
| `transient_trend_weight` | 0.5 | 0.6 | 0.6 | 在 TRANSIENT 中奖励恢复 |
| `collapse_penalty` | -50.0 | -100.0 | -80.0 | 在 COLLAPSE 中的固定惩罚 |
| `velocity_scale` | 2.0 | 0.01 | 5.0 | 归一化速度单位 |
| `variance_scale` | 0.1 | 0.001 | 2.0 | 归一化方差单位 |
| `trend_scale` | 1.0 | 0.0001 | 1.0 | 归一化趋势单位 |
| `global_scale` | 1.0 | 0.5 | 1.0 | 整体塑形奖励尺度 |

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/config.py#L10](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/config.py#L10)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L74](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L74)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L13](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L13)

## 特定于环境的实现

### 跨环境实现矩阵

| 方面 | MultiWalker | MAPDN | SUMO |
|--------|-------------|-------|------|
| **跟踪变量** | `self.package.angle` | `root_env.v_pu[agent_idx]` | `intersection.queue_length` |
| **状态更新方法** | `_update_dynamics()` | 接口钩子 | 事件系统 |
| **历史缓冲区** | `angle_history`、`velocity_history` | `voltage_history`、`dv_history` | `queue_history` |
| **阶段设置器** | `TransientPhaseMetric.after_step()` | `TransientPhaseMetric.after_step()` | 基于事件 |
| **观测扩展** | `BipedalWalker.get_observation()` | `MapdnTransientInterface._extend_obs()` | `SumoEnvInterface._extend_obs()` |
| **新增观测维度** | +1 weight、+N outage、+3（vel/acc/phase） | +3（voltage/dv/phase） | +3（t_max/dt_max/phase） |
| **最终观测大小** | 31 + 1 + N + 3 = 35+N | 41 + 3 = 44 | 80 + 3 = 83 |
| **奖励塑形方法** | `_compute_extra_rewards()` | `_compute_transient_reward()` | 事件奖励修饰器 |
| **窗口大小** | 15 步（0.3s） | 10 步（50s） | 20 步（100s） |
| **稳态增量** | 0.02 rad/step | 0.005 pu/step | 2.0 veh/step |
| **崩溃增量** | 0.1 rad/step | 0.05 pu/step | 10.0 veh/step |
| **安全范围** | (-π/4, π/4) | (0.95, 1.05) pu | (0, capacity) |
| **扰动事件** | `PackageWeightChange`、`WalkerOutage` | `LoadAddEvent`、Agent Outage | `TrafficSurgeEvent`、`LaneCloseEvent` |
| **课程剧本** | `CurriculumPlaybook` | `MapdnCurriculumPlaybook` | `SumoCurriculumPlaybook` |
| **评估网格剧本** | `TransientGridPlaybook` | `MapdnGridPlaybook` | `SumoGridPlaybook` |

**关键方法签名：**

```python
# MultiWalker
class MultiWalkerEnv(MultiWalkerEnvBase):
    def _update_dynamics(self) -> None: ...
    def _compute_extra_rewards(self) -> float: ...
    
class BipedalWalker:
    def get_observation(self) -> list[float]: ...  # 31+N+4 dims

# MAPDN
class MapdnTransientInterface(MapdnEnvInterface):
    def _extend_observations(self, obs: np.ndarray) -> np.ndarray: ...
    def _compute_transient_reward(self) -> float: ...

# SUMO
class SumoEnvInterface:
    def _update_transient_state(self) -> None: ...
    def _extend_observations(self, obs: dict) -> dict: ...
```

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L151](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L151)- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/overrides/interface.py](/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/overrides/interface.py)

### 按环境划分的代码入口点

```mermaid
graph TB
    subgraph "MultiWalker Transient"
        MW_ENV[MultiWalkerEnv<br/>mw_transient_env.py:151-383]
        MW_WALKER[BipedalWalker<br/>mw_transient_env.py:45-149]
        MW_CONFIG[TransientEnvConfig<br/>exp_config.py:48-153]
        MW_METRIC[TransientPhaseMetric<br/>metrics.py]
        MW_PLAYBOOK[CurriculumPlaybook<br/>curriculum_playbook.py]
    end
    
    subgraph "MAPDN Transient"
        MAPDN_INTERFACE[MapdnTransientInterface<br/>interface.py]
        MAPDN_CONFIG[MapdnTransientEnvConfig<br/>exp_config.py:106-192]
        MAPDN_PLAYBOOK[LoadAddGridPlaybook<br/>load_add_grid_playbook.py]
        MAPDN_EVENT[LoadAddEvent<br/>events.py]
    end
    
    subgraph "SUMO Curriculum"
        SUMO_CONFIG[SumoCurriculumEnvConfig<br/>exp_config.py]
        SUMO_PLAYBOOK[SumoCurriculumPlaybook<br/>playbooks.py]
        SUMO_EVENTS[TrafficSurgeEvent<br/>LaneCloseEvent<br/>events.py]
    end
    
    subgraph "Shared Components"
        DETECTOR[TransientDetectorConfig<br/>framework/core/components/transient.py]
        REWARD_CFG[PhaseAdaptiveRewardConfig<br/>framework/core/components/transient.py]
        SHAPER[PhaseAdaptiveRewardShaper<br/>phase_adaptive_reward.py]
    end
    
    MW_CONFIG --> DETECTOR
    MW_CONFIG --> REWARD_CFG
    MAPDN_CONFIG --> DETECTOR
    MAPDN_CONFIG --> REWARD_CFG
    
    MW_ENV --> SHAPER
    MAPDN_INTERFACE --> SHAPER
    
    MW_ENV --> MW_METRIC
    MW_CONFIG --> MW_PLAYBOOK
    MAPDN_CONFIG --> MAPDN_PLAYBOOK
    MAPDN_PLAYBOOK --> MAPDN_EVENT
    SUMO_CONFIG --> SUMO_PLAYBOOK
    SUMO_PLAYBOOK --> SUMO_EVENTS
```

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L1)

## 扩展观测实现

瞬态框架通过在特定环境的 agent/walker 类中覆写 `get_observation()` 来扩展观测。该扩展由 `baseline_compatible_obs` 标志控制。

### MultiWalker 观测扩展

**观测构建流程：**

```mermaid
graph TB
    subgraph "BipedalWalker.get_observation()"
        check_compat["if env.baseline_compatible_obs:<br/>return super().get_observation()"]
        
        base_obs["base_obs = super().get_observation()<br/>24 dims: hull, joints, LIDAR"]
        
        weight_norm["weight_norm = env.package_weight / 2.0"]
        outage_hot["outage_one_hot = env.outage_status.astype(float)"]
        vel_norm["vel_norm = clip(env.pkg_angle_velocity / 2π, -1, 1)"]
        acc_norm["acc_norm = clip(env.pkg_angle_acceleration / 4π, -1, 1)"]
        phase["phase = float(env.system_phase_code)"]
        
        concat["obs = concatenate([<br/>base_obs (24),<br/>weight_norm (1),<br/>outage_one_hot (N),<br/>vel_norm (1),<br/>acc_norm (1),<br/>phase (1)])<br/>Total: 28 + N dims"]
    end
    
    subgraph "MultiWalkerEnv.scroll_subroutine()"
        neighbor_info["Add neighbor info:<br/>left_neighbor (2),<br/>right_neighbor (2),<br/>package_relative (3)<br/>Total: +7 dims"]
        
        final_obs["Final observation:<br/>31 + 1 + N + 3 = 35 + N dims"]
    end
    
    check_compat -->|False| base_obs
    base_obs --> weight_norm
    weight_norm --> outage_hot
    outage_hot --> vel_norm
    vel_norm --> acc_norm
    acc_norm --> phase
    phase --> concat
    concat --> neighbor_info
    neighbor_info --> final_obs
```

**观测维度拆解：**

| 索引范围 | 大小 | 组件 | 来源变量 | 归一化 |
|-------------|------|-----------|-----------------|---------------|
| [0-13] | 14 | Walker 状态 | Hull 角度、速度、关节 | 原生 env |
| [14-23] | 10 | LIDAR | 距离传感器 | 原生 env |
| [24-25] | 2 | 左侧邻居 | 相对 x、y 位置 | ± position_noise |
| [26-27] | 2 | 右侧邻居 | 相对 x、y 位置 | ± position_noise |
| [28-30] | 3 | 包裹 | 相对 x、y、角度 | ± angle_noise |
| **[31]** | **1** | **包裹重量** | `env.package_weight` | `/ 2.0`（0.5-2.0 → 0.25-1.0） |
| **[32-34]** | **N** | **停运状态** | `env.outage_status` | one-hot 编码 |
| **[35]** | **1** | **角速度** | `env.package_angle_velocity` | `clip(v/2π, -1, 1)` |
| **[36]** | **1** | **角加速度** | `env.package_angle_acceleration` | `clip(a/4π, -1, 1)` |
| **[37]** | **1** | **系统阶段** | `env.system_phase_code` | 原始 int（0/1/2） |

**基线兼容模式：**

当在配置中设置 `baseline_compatible_obs=True` 时，不会添加扩展维度，从而保持与在原始 31 维观测空间上训练的模型兼容。

```python
# Configuration example
@dataclass
class TransientEnvConfig(MultiWalkerEnvConfig):
    baseline_compatible_obs: bool = False  # Enable extensions
    
    def to_harl_env_args(self) -> dict:
        env_args = super().to_harl_env_args()
        env_args["custom"]["baseline_compatible_obs"] = self.baseline_compatible_obs
        return env_args
```

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L123](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L123)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48)

## 课程学习架构

瞬态框架使用 `PlaybookSpec` 和 `CurriculumPlaybook`，基于 `global_step` 实现分阶段的扰动引入。

### 课程剧本执行

```mermaid
sequenceDiagram
    participant Runner as HARL Runner
    participant Hook as EnhancedMMARLEnv
    participant Playbook as CurriculumPlaybook
    participant Event as DisturbanceEvent
    participant Env as Environment
    
    Note over Runner,Env: Training Loop (global_step increments)
    
    Runner->>Hook: step()
    Hook->>Playbook: before_step(transition)
    
    Playbook->>Playbook: Check stage:<br/>for stage in stages:<br/>  if start ≤ global_step < end:
    
    alt Stage 1: Baseline (0-20M)
        Playbook->>Playbook: No events configured<br/>Skip disturbance
    end
    
    alt Stage 2: Small (20M-30M)
        Playbook->>Playbook: if random() < trigger_prob (0.05):
        Playbook->>Event: Create event (type=WEIGHT_CHANGE)
        Playbook->>Event: event.on_reset() [Set weight scale]
        Event->>Env: env.package_weight = scale * base_weight
    end
    
    alt Stage 3: Large (30M-40M)
        Playbook->>Playbook: if random() < trigger_prob (0.05):
        Playbook->>Event: Create event (type=OUTAGE)
        Playbook->>Event: event.before_step() [Apply reduction]
        Event->>Env: env.outage_status[idx] = True<br/>env.outage_reduction[idx] = 0.8
    end
    
    Hook->>Env: Environment continues
```

**课程配置结构：**

```python
# In TransientEnvConfig.__post_init__()
self.playbook_specs = [
    PlaybookSpec(
        name="curriculum_learning",
        impl_id="custom.transient.curriculum",
        params=CurriculumPlaybookParams(
            stages=[
                CurriculumStageParams(
                    start_step=20_000_000,
                    end_step=30_000_000,
                    event_type=EventType.WEIGHT_CHANGE,
                    trigger_prob=0.05,  # 5% per step
                ),
                CurriculumStageParams(
                    start_step=30_000_000,
                    end_step=40_000_000,
                    event_type=EventType.OUTAGE,
                    trigger_prob=0.05,
                ),
            ],
        ),
    ),
]
```

**训练阶段推进：**

| 环境 | 阶段 1：基线 | 阶段 2：小扰动 | 阶段 3：大扰动 | 阶段 4：智能体失效 |
|-------------|-------------------|----------------------------|----------------------------|------------------------|
| **MultiWalker** | 0-20M steps<br/>无事件 | 20M-30M steps<br/>`PackageWeightChange`<br/>scale ∈ [0.5, 1.5] | 30M-40M steps<br/>`WalkerOutage`<br/>reduction = 80% | N/A |
| **MAPDN** | 0-1M steps<br/>无事件 | 1M-1.5M steps<br/>`LoadAddEvent`<br/>add ∈ [0.0, 0.5] Mvar | 1.5M-2M steps<br/>`LoadAddEvent`<br/>add ∈ [0.5, 1.0] Mvar | 2M-3.2M steps<br/>智能体停运<br/>6 个智能体 × 200k |
| **SUMO** | 0-5M steps<br/>无事件 | 5M-7.5M steps<br/>`TrafficSurgeEvent`<br/>intensity ∈ [1.2, 1.5] | 7.5M-10M steps<br/>`TrafficSurgeEvent`<br/>+ `LaneCloseEvent` | N/A |

**触发概率计算：**

`trigger_prob` 参数控制扰动的期望频率：
- `trigger_prob = 0.05`：每步约 5% 概率
- 事件之间的期望 episode 数：`1 / (trigger_prob × steps_per_episode)`
- 示例：`1 / (0.05 × 1000) = 0.02` ≈ 每 50 个 episode 发生 1 次事件

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L73](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L73)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L92](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L92)

## 评估网格架构

瞬态框架使用基于 rank 的参数分配进行系统化测试。每个并行环境（`n_eval_rollout_threads`）会根据其 rank 被分配一个唯一的参数组合。

### 网格剧本 rank 分配

```mermaid
graph TB
    subgraph "EvalRunner Configuration"
        eval_threads["n_eval_rollout_threads=16<br/>(16 parallel environments)"]
        eval_episodes["eval_episodes=16<br/>(1 episode per rank)"]
    end
    
    subgraph "TransientGridPlaybook.on_reset()"
        get_rank["rank = transition.env.rank<br/>episode_count = transition.episode_count"]
        
        compute_idx["param_idx = (rank * M + episode_count) % N<br/>M = episodes per rank<br/>N = total param combinations"]
        
        get_params["params = grid.get_by_index(param_idx)"]
        
        apply["Apply disturbance params:<br/>weight_scale / outage_idx"]
    end
    
    subgraph "Parameter Grid (N=10)"
        p0["Rank 0: Weight scale=L (1.5)"]
        p1["Rank 1: Weight scale=S (0.5)"]
        p2["Rank 2: Weight scale=NL (2.0)"]
        p3["Rank 3: Weight scale=NS (0.3)"]
        p4["Rank 4: Outage walker 0, scale=L"]
        p5["Rank 5: Outage walker 0, scale=S"]
        p6["Rank 6: Outage walker 1, scale=L"]
        p7["Rank 7: Outage walker 1, scale=S"]
        p8["Rank 8: Outage walker 2, scale=L"]
        p9["Rank 9: Outage walker 2, scale=S"]
    end
    
    subgraph "RankGroupedMetric"
        group_small["small group: ranks [0,1]"]
        group_large["large group: ranks [2,3,4]"]
        compute_stats["Compute separate statistics<br/>for each group"]
    end
    
    eval_threads --> get_rank
    eval_episodes --> get_rank
    get_rank --> compute_idx
    compute_idx --> get_params
    get_params --> apply
    
    apply --> p0
    apply --> p1
    apply --> p2
    apply --> p3
    apply --> p4
    apply --> p5
    apply --> p6
    apply --> p7
    apply --> p8
    apply --> p9
    
    p0 --> group_small
    p1 --> group_small
    p2 --> group_large
    p3 --> group_large
    p4 --> group_large
```

**网格参数规格说明：**

```python
# In TransientEvalEnvConfig.__post_init__()
self.eval_playbook_specs = [
    PlaybookSpec(
        name="transient_grid",
        impl_id="custom.transient.grid",
        params=TransientGridParams(
            weight_scales=["L", "S", "NL", "NS"],  # 4 combinations
            outage_walker_indices=[0, 1, 2],       # 3 walkers
            outage_scales=["L", "S"],              # 2 scales per walker
            trigger_step=500,                       # Disturbance starts at step 500
        ),
    ),
]
```

**参数网格映射：**

| Rank | 参数类型 | 配置 | trigger_step | 持续时间 |
|------|---------------|---------------|--------------|----------|
| 0 | Weight | scale="L" (1.5×) | 500 | 直到 episode 结束 |
| 1 | Weight | scale="S" (0.5×) | 500 | 直到 episode 结束 |
| 2 | Weight | scale="NL" (2.0×) | 500 | 直到 episode 结束 |
| 3 | Weight | scale="NS" (0.3×) | 500 | 直到 episode 结束 |
| 4 | Outage | walker=0, scale="L" (80%) | 500 | 直到 episode 结束 |
| 5 | Outage | walker=0, scale="S" (50%) | 500 | 直到 episode 结束 |
| 6 | Outage | walker=1, scale="L" (80%) | 500 | 直到 episode 结束 |
| 7 | Outage | walker=1, scale="S" (50%) | 500 | 直到 episode 结束 |
| 8 | Outage | walker=2, scale="L" (80%) | 500 | 直到 episode 结束 |
| 9 | Outage | walker=2, scale="S" (50%) | 500 | 直到 episode 结束 |

**MAPDN 网格配置（16 组）：**

| Rank | 扰动类型 | 参数 | 窗口 |
|------|------------------|-----------|--------|
| 0-9 | `LoadAddEvent` | add_value ∈ [0.0, 1.0]（10 步） | [50, 150] |
| 10-15 | Agent Outage | agent_idx ∈ [0, 5], reduction=0.8 | [50, 150] |

**分组指标采集：**

```python
# In MapdnTransientEvalEnvConfig.__post_init__()
rank_groups = [
    RankGroup(name="small", ranks=[0, 1, 2, 3, 4]),
    RankGroup(name="large", ranks=[5, 6, 7, 8, 9]),
]
grouped_params = RankGroupedMetricParams(
    groups=rank_groups,
    include_overall=True,  # Also compute overall statistics
)

# Apply grouping to specific metrics
self.metric_cfgs = [
    MetricSpec(
        name="voltage_deviation",
        impl_id="mapdn.voltage_deviation",
        grouped_params=grouped_params,  # Separate stats for small/large
    ),
]
```

**来源：**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/transient_grid_playbook.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/transient_grid_playbook.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L199](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L199)- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py#L1)

## 关键设计模式

### 模式 1：通过覆写扩展观测

瞬态框架通过在特定环境的 walker/agent 类中覆写 `get_observation()` 方法来扩展观测：

```
BaseWalker.get_observation() → 24 dims
  ↓ override
TransientWalker.get_observation() → 24 + extensions
  ↓ append in scroll_subroutine()
Final observation → 31 + extensions
```

**实现：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60)

### 模式 2：阶段感知的奖励混合

奖励由多个来源组成，并基于检测到的阶段进行混合：

```
base_reward = environment.compute_reward()
shaped_reward = shaper.compute(phase, history)
total_reward = base_reward + global_scale × shaped_reward
```

**实现：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L36](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L36)

### 模式 3：课程阶段推进

课程剧本基于全局训练步数以概率方式触发事件：

```
for stage in stages:
    if stage.start_step ≤ global_step < stage.end_step:
        if random() < stage.trigger_prob:
            apply_event(stage.event_type)
```

**实现：** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py)

## 文件结构与入口点

### 配置与覆写模块位置

| Environment | 配置类 | 覆写配置 | 关键入口点 |
|-------------|--------------|-----------------|------------------|
| **MultiWalker 瞬态** | `TransientEnvRunConfig` | `MultiWalkerTransientOverrideConfig` | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L316](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L316) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1) |
| **MultiWalker 瞬态 Reward** | `TransientRewardEnvRunConfig` |（复用 MultiWalker 覆写）| [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/exp_config.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/exp_config.py#L1) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/mw_transient_reward_env.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/mw_transient_reward_env.py#L1) |
| **MAPDN 瞬态** | `MapdnTransientConfig` | `MapdnTransientOverrideConfig` | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L364](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L364) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/__init__.py#L1) |
| **MAPDN 瞬态 课程** | `MapdnTransientCurriculumConfig` | `MapdnTransientCurriculumOverrideConfig` | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L1) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1) |

### 关键类与方法参考

| 组件 | 文件路径 | 关键类/方法 |
|-----------|-----------|---------------------|
| **阶段检测** | `mmarl/framework/core/components/transient.py` | `TransientDetectorConfig`, `PhaseAdaptiveRewardConfig` |
| **MW 环境扩展** | `multiwalker_transient/overrides/mw_transient_env.py` | `MultiWalkerEnv._update_dynamics()`, `BipedalWalker.get_observation()` |
| **MW 阶段指标** | `multiwalker_transient/overrides/metrics.py` | `TransientPhaseMetric.after_step()` |
| **MW 奖励整形器** | `multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py` | `PhaseAdaptiveRewardShaper.compute()` |
| **MW 课程** | `multiwalker_transient/overrides/curriculum_playbook.py` | `CurriculumPlaybook.before_step()` |
| **MW 网格评估** | `multiwalker_transient/overrides/transient_grid_playbook.py` | `TransientGridPlaybook.on_reset()` |
| **MAPDN 接口** | `mapdn_transient/overrides/interface.py` | `MapdnTransientInterface._extend_observations()` |
| **MAPDN 课程** | `mapdn_transient_curriculum/overrides/mapdn_curriculum_playbook.py` | `MapdnCurriculumPlaybook.before_step()` |
| **MAPDN 网格评估** | `mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py` | `MapdnGridPlaybook.on_reset()` |

### Checkpoint 注册表条目

| Checkpoint 规范 | Algorithm | Environment | 配置特性 |
|-----------------|-----------|-------------|-----------------|
| `TRANSIENT_REWARD_BEST` | MAPPO | MultiWalker 瞬态 | `extended_obs=True`, `phase_reward=True` |
| `FIXED_HYPER_EXT_OBS_PHASE_REWARD` | MAPPO | MultiWalker 瞬态 Reward | 固定超参数，完整扩展 |
| `MAPDN_PHASE_REWARD` | MAPPO | MAPDN 瞬态 | `transient_reward=True`, `extended_obs=True` |
| `MAPDN_CURRICULUM_0115_STAB` | MAPPO | MAPDN 课程 | STAB（阶段自适应），课程训练 |
| `SUMO_CURRICULUM_0116_PHASE_REWARD` | MAPPO | SUMO 课程 | `extended_obs=True`, `transient_reward=True` |

**Checkpoint 规范示例：**

```python
# In checkpoints.py
MAPDN_CURRICULUM_0115_STAB = TrainedCheckpointSpec(
    name="mapdn_curriculum_0115_stab",
    path="/root/proj/2512-mmarl/mmarl_models/mapdn_curriculum_0115_stab/models",
    module_path="sources.new_arch.runs.260113.mapdn_transient_curriculum.config_phase",
    default_overrides=[
        "eval_env_cfg.extended_obs_enabled=True"
    ],  # ext_obs=True, transient_reward=True
)
```

**来源：**
- [/sources/new_arch/eval_runs/checkpoints.py#L730](/sources/new_arch/eval_runs/checkpoints.py#L730)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1)

## 迁移检查清单

要将瞬态框架适配到新环境，请遵循以下步骤：

1. **识别被跟踪变量**：选择一个能反映系统稳定性的状态变量（例如：角度、电压、温度）

2. **配置检测器参数**：
   - 基于环境时间步长与期望响应时间选择 `window_size`
   - 通过离线分析校准 `delta_steady`、`delta_collapse`、`jerk_threshold`
   - 基于运行约束定义 `safe_range`

3. **扩展观测空间**：
   - 添加扰动类型指示器（重量、停机、浪涌等）
   - 包含被跟踪变量的速度与加速度
   - 追加 `system_phase_code`（0/1/2）

4. **配置奖励整形器**：
   - 定义阶段特定的权重配置（w1、w2、w3）
   - 调整奖励组件的归一化尺度
   - 设置 `global_scale` 以平衡整形奖励与基础奖励

5. **实现课程**：
   - 定义带有步数范围的训练阶段
   - 为扰动创建事件类型
   - 设置触发概率（通常为 0.04-0.05）

6. **创建评估网格**：
   - 设计用于系统化测试的参数组合
   - 实现基于 rank 的分配逻辑
   - 配置带分组的指标采集

**详细迁移指南：** 请参见 [Migration Guide](#8.5)

**来源：**
- [/sources/new_arch/docs/transient_migration_plan.md#L1](/sources/new_arch/docs/transient_migration_plan.md#L1)

---