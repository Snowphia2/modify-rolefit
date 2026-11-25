# Transient Detection Framework

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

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



## Overview

The Transient Detection Framework provides phase-based observation extension and reward shaping for multi-agent reinforcement learning environments experiencing dynamic disturbances. The system consists of three core components:

1. **`TransientDetectorConfig`**: Window-based phase classifier (STEADY/TRANSIENT/COLLAPSE)
2. **`PhaseAdaptiveRewardConfig`**: Phase-dependent reward weight profiles
3. **Extended observation spaces**: Disturbance indicators + velocity/acceleration + phase code

The framework is implemented across three environment types:
- **MultiWalker**: Package angle stability (package carrying task)
- **MAPDN**: Voltage control (power grid management)
- **SUMO**: Queue length management (traffic control)

**Key Implementation Pattern:**
```
Environment → _update_dynamics() → TransientDetector.classify() → 
system_phase_code → Extended Observation → PhaseAdaptiveRewardShaper.compute()
```

**Sources:**
- [/packages/MMARL/mmarl/framework/core/components/transient.py#L1](/packages/MMARL/mmarl/framework/core/components/transient.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1)

## Core Component Architecture

### Transient Detection Data Flow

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

**Key Methods and State Variables:**

| Component | Method/Variable | Type | Purpose |
|-----------|----------------|------|---------|
| `MultiWalkerEnv` | `self.angle_history` | `list[float]` | Sliding window buffer (max 20 steps) |
| `MultiWalkerEnv` | `self.velocity_history` | `list[float]` | Angular velocity buffer |
| `MultiWalkerEnv` | `self.system_phase_code` | `int` | Current phase (0/1/2) |
| `MultiWalkerEnv` | `_update_dynamics()` | method | Computes derivatives and updates buffers |
| `BipedalWalker` | `get_observation()` | method | Extends base obs with transient info |
| `TransientPhaseMetric` | `after_step()` | method | Calls detector and sets phase code |
| `PhaseAdaptiveRewardShaper` | `compute()` | method | Calculates phase-adaptive reward |

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L341](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L341)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L23](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L23)

### Hook Integration Lifecycle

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

**Hook Execution Order:**

| Order | Hook | Owner | Method | Purpose |
|-------|------|-------|--------|---------|
| 1 | `on_reset` | `EnhancedMMARLEnv` | Calls all metrics/events | Clear episode state |
| 2 | `before_step` | Playbooks/Events | Apply disturbances | Inject transient conditions |
| 3 | (physics) | `Box2D.b2World` | `Step()` | Simulate 1/50 second |
| 4 | `_update_dynamics` | `MultiWalkerEnv` | Update buffers | Compute x', x'' |
| 5 | `after_step` | `TransientPhaseMetric` | `detector.classify()` | Update phase code |
| 6 | `get_observation` | `BipedalWalker` | Extend obs | Add transient info |
| 7 | `_compute_extra_rewards` | `MultiWalkerEnv` | Call shaper | Compute shaped reward |
| 8 | `on_episode_end` | Metrics | Aggregate stats | Collect episode metrics |

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L212](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L212)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L297](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L297)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50)

## Phase Classification Algorithm

The `TransientDetector.classify()` method implements a window-based phase classifier that analyzes state variable derivatives. The algorithm uses three detection criteria:

**Classification Implementation:**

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

**Phase State Machine:**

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

**Parameter Tuning Relationships:**

| Parameter | Formula | MultiWalker | MAPDN | SUMO |
|-----------|---------|-------------|-------|------|
| `window_size` | `2-4 × control_period` | 15 steps (0.3s) | 10 steps (50s) | 20 steps (100s) |
| `delta_steady` | `0.5-1% × range / step` | 0.02 rad/step | 0.005 pu/step | 2 veh/step |
| `delta_collapse` | `5-10 × delta_steady` | 0.1 rad/step | 0.05 pu/step | 10 veh/step |
| `jerk_threshold` | `delta_collapse / window` | 0.01 rad/step² | 0.002 pu/step² | 0.5 veh/step² |
| `safe_range` | `nominal ± margin` | (-π/4, π/4) | (0.95, 1.05) pu | (0, capacity) |

**Sources:**
- [/packages/MMARL/mmarl/framework/core/components/transient.py#L1](/packages/MMARL/mmarl/framework/core/components/transient.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L50)

## Configuration Dataclasses

### TransientDetectorConfig Structure

The `TransientDetectorConfig` is a dataclass that configures the phase classifier. It is passed to `TransientPhaseMetric` via `MetricSpec.params`.

**Dataclass Definition:**
```python
@dataclass
class TransientDetectorConfig:
    window_size: int          # Sliding window length
    delta_steady: float       # Velocity threshold (steady → transient)
    delta_collapse: float     # Velocity threshold (transient → collapse)
    jerk_threshold: float     # Acceleration change rate threshold
    safe_range: tuple[float, float]  # (min, max) operational bounds
```

**Factory Functions by Environment:**

| Environment | Factory Function | File Location |
|-------------|------------------|---------------|
| MultiWalker | `get_multiwalker_detector_config()` | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15) |
| MAPDN | `get_mapdn_detector_config()` | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54) |
| SUMO | (inline in config) | [/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/exp_config.py](/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/exp_config.py) |

**Environment-Specific Configurations:**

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

**Usage in Environment Configuration:**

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

**Sources:**
- [/packages/MMARL/mmarl/framework/core/components/transient.py#L1](/packages/MMARL/mmarl/framework/core/components/transient.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py#L15)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L54)

### PhaseAdaptiveRewardConfig Structure

The `PhaseAdaptiveRewardConfig` defines phase-specific reward weights and normalization scales. It is passed to `PhaseAdaptiveRewardShaper` via `env_args["custom"]["reward_config"]`.

**Dataclass Definition:**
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

**Phase-Dependent Weight Calculation:**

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

**Default Parameter Values:**

| Parameter | MultiWalker | MAPDN | SUMO | Purpose |
|-----------|-------------|-------|------|---------|
| `steady_velocity_weight` | 0.5 | 0.4 | 0.4 | Penalize oscillation in STEADY |
| `steady_variance_weight` | 0.3 | 0.4 | 0.3 | Penalize spread in STEADY |
| `transient_trend_weight` | 0.5 | 0.6 | 0.6 | Reward recovery in TRANSIENT |
| `collapse_penalty` | -50.0 | -100.0 | -80.0 | Fixed penalty in COLLAPSE |
| `velocity_scale` | 2.0 | 0.01 | 5.0 | Normalize velocity units |
| `variance_scale` | 0.1 | 0.001 | 2.0 | Normalize variance units |
| `trend_scale` | 1.0 | 0.0001 | 1.0 | Normalize trend units |
| `global_scale` | 1.0 | 0.5 | 1.0 | Overall shaped reward scale |

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/config.py#L10](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/config.py#L10)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L74](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L74)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L13](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L13)

## Environment-Specific Implementations

### Cross-Environment Implementation Matrix

| Aspect | MultiWalker | MAPDN | SUMO |
|--------|-------------|-------|------|
| **Tracked Variable** | `self.package.angle` | `root_env.v_pu[agent_idx]` | `intersection.queue_length` |
| **State Update Method** | `_update_dynamics()` | Interface hooks | Event system |
| **History Buffers** | `angle_history`, `velocity_history` | `voltage_history`, `dv_history` | `queue_history` |
| **Phase Setter** | `TransientPhaseMetric.after_step()` | `TransientPhaseMetric.after_step()` | Event-based |
| **Observation Extension** | `BipedalWalker.get_observation()` | `MapdnTransientInterface._extend_obs()` | `SumoEnvInterface._extend_obs()` |
| **Added Observation Dims** | +1 weight, +N outage, +3 (vel/acc/phase) | +3 (voltage/dv/phase) | +3 (t_max/dt_max/phase) |
| **Final Observation Size** | 31 + 1 + N + 3 = 35+N | 41 + 3 = 44 | 80 + 3 = 83 |
| **Reward Shaping Method** | `_compute_extra_rewards()` | `_compute_transient_reward()` | Event reward modifier |
| **Window Size** | 15 steps (0.3s) | 10 steps (50s) | 20 steps (100s) |
| **Delta Steady** | 0.02 rad/step | 0.005 pu/step | 2.0 veh/step |
| **Delta Collapse** | 0.1 rad/step | 0.05 pu/step | 10.0 veh/step |
| **Safe Range** | (-π/4, π/4) | (0.95, 1.05) pu | (0, capacity) |
| **Disturbance Events** | `PackageWeightChange`, `WalkerOutage` | `LoadAddEvent`, Agent Outage | `TrafficSurgeEvent`, `LaneCloseEvent` |
| **Curriculum Playbook** | `CurriculumPlaybook` | `MapdnCurriculumPlaybook` | `SumoCurriculumPlaybook` |
| **Eval Grid Playbook** | `TransientGridPlaybook` | `MapdnGridPlaybook` | `SumoGridPlaybook` |

**Key Method Signatures:**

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

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L151](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L151)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/interface.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/overrides/interface.py](/packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/overrides/interface.py)

### Code Entry Points by Environment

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

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L1)

## Extended Observation Implementation

The transient framework extends observations by overriding `get_observation()` in environment-specific agent/walker classes. The extension is controlled by the `baseline_compatible_obs` flag.

### MultiWalker Observation Extension

**Observation Construction Flow:**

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

**Observation Dimension Breakdown:**

| Index Range | Size | Component | Source Variable | Normalization |
|-------------|------|-----------|-----------------|---------------|
| [0-13] | 14 | Walker state | Hull angle, velocities, joints | Native env |
| [14-23] | 10 | LIDAR | Distance sensors | Native env |
| [24-25] | 2 | Left neighbor | Relative x, y position | ± position_noise |
| [26-27] | 2 | Right neighbor | Relative x, y position | ± position_noise |
| [28-30] | 3 | Package | Relative x, y, angle | ± angle_noise |
| **[31]** | **1** | **Package weight** | `env.package_weight` | `/ 2.0` (0.5-2.0 → 0.25-1.0) |
| **[32-34]** | **N** | **Outage status** | `env.outage_status` | one-hot encoding |
| **[35]** | **1** | **Angular velocity** | `env.package_angle_velocity` | `clip(v/2π, -1, 1)` |
| **[36]** | **1** | **Angular acceleration** | `env.package_angle_acceleration` | `clip(a/4π, -1, 1)` |
| **[37]** | **1** | **System phase** | `env.system_phase_code` | Raw int (0/1/2) |

**Baseline Compatibility Mode:**

When `baseline_compatible_obs=True` is set in config, the extended dimensions are NOT added, maintaining compatibility with models trained on the original 31-dimensional observation space.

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

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L123](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L123)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48)

## Curriculum Learning Architecture

The transient framework uses `PlaybookSpec` and `CurriculumPlaybook` to implement staged disturbance introduction based on `global_step`.

### Curriculum Playbook Execution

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

**Curriculum Configuration Structure:**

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

**Training Stage Progression:**

| Environment | Stage 1: Baseline | Stage 2: Small Disturbance | Stage 3: Large Disturbance | Stage 4: Agent Failure |
|-------------|-------------------|----------------------------|----------------------------|------------------------|
| **MultiWalker** | 0-20M steps<br/>No events | 20M-30M steps<br/>`PackageWeightChange`<br/>scale ∈ [0.5, 1.5] | 30M-40M steps<br/>`WalkerOutage`<br/>reduction = 80% | N/A |
| **MAPDN** | 0-1M steps<br/>No events | 1M-1.5M steps<br/>`LoadAddEvent`<br/>add ∈ [0.0, 0.5] Mvar | 1.5M-2M steps<br/>`LoadAddEvent`<br/>add ∈ [0.5, 1.0] Mvar | 2M-3.2M steps<br/>Agent outage<br/>6 agents × 200k |
| **SUMO** | 0-5M steps<br/>No events | 5M-7.5M steps<br/>`TrafficSurgeEvent`<br/>intensity ∈ [1.2, 1.5] | 7.5M-10M steps<br/>`TrafficSurgeEvent`<br/>+ `LaneCloseEvent` | N/A |

**Trigger Probability Calculation:**

The `trigger_prob` parameter controls the expected frequency of disturbances:
- `trigger_prob = 0.05`: ~5% chance per step
- Expected episodes between events: `1 / (trigger_prob × steps_per_episode)`
- Example: `1 / (0.05 × 1000) = 0.02` ≈ 1 event per 50 episodes

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L73](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L73)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L92](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L92)

## Evaluation Grid Architecture

The transient framework uses rank-based parameter assignment for systematic testing. Each parallel environment (`n_eval_rollout_threads`) is assigned a unique parameter combination based on its rank.

### Grid Playbook Rank Assignment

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

**Grid Parameter Specification:**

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

**Parameter Grid Mapping:**

| Rank | Parameter Type | Configuration | trigger_step | Duration |
|------|---------------|---------------|--------------|----------|
| 0 | Weight | scale="L" (1.5×) | 500 | Until episode end |
| 1 | Weight | scale="S" (0.5×) | 500 | Until episode end |
| 2 | Weight | scale="NL" (2.0×) | 500 | Until episode end |
| 3 | Weight | scale="NS" (0.3×) | 500 | Until episode end |
| 4 | Outage | walker=0, scale="L" (80%) | 500 | Until episode end |
| 5 | Outage | walker=0, scale="S" (50%) | 500 | Until episode end |
| 6 | Outage | walker=1, scale="L" (80%) | 500 | Until episode end |
| 7 | Outage | walker=1, scale="S" (50%) | 500 | Until episode end |
| 8 | Outage | walker=2, scale="L" (80%) | 500 | Until episode end |
| 9 | Outage | walker=2, scale="S" (50%) | 500 | Until episode end |

**MAPDN Grid Configuration (16 Groups):**

| Rank | Disturbance Type | Parameter | Window |
|------|------------------|-----------|--------|
| 0-9 | `LoadAddEvent` | add_value ∈ [0.0, 1.0] (10 steps) | [50, 150] |
| 10-15 | Agent Outage | agent_idx ∈ [0, 5], reduction=0.8 | [50, 150] |

**Grouped Metric Collection:**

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

**Sources:**
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/transient_grid_playbook.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/transient_grid_playbook.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L199](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L199)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py#L1)

## Key Design Patterns

### Pattern 1: Observation Extension via Override

The transient framework extends observations by overriding the `get_observation()` method in environment-specific walker/agent classes:

```
BaseWalker.get_observation() → 24 dims
  ↓ override
TransientWalker.get_observation() → 24 + extensions
  ↓ append in scroll_subroutine()
Final observation → 31 + extensions
```

**Implementation:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L60)

### Pattern 2: Phase-Aware Reward Blending

Rewards are composed from multiple sources and blended based on detected phase:

```
base_reward = environment.compute_reward()
shaped_reward = shaper.compute(phase, history)
total_reward = base_reward + global_scale × shaped_reward
```

**Implementation:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L36](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L36)

### Pattern 3: Curriculum Stage Progression

Curriculum playbooks trigger events probabilistically based on global training step:

```
for stage in stages:
    if stage.start_step ≤ global_step < stage.end_step:
        if random() < stage.trigger_prob:
            apply_event(stage.event_type)
```

**Implementation:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/curriculum_playbook.py)

## File Structure and Entry Points

### Configuration and Override Module Locations

| Environment | Config Class | Override Config | Key Entry Points |
|-------------|--------------|-----------------|------------------|
| **MultiWalker Transient** | `TransientEnvRunConfig` | `MultiWalkerTransientOverrideConfig` | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L316](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L316) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1) |
| **MultiWalker Transient Reward** | `TransientRewardEnvRunConfig` | (Reuses MultiWalker overrides) | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/exp_config.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/exp_config.py#L1) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/mw_transient_reward_env.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/mw_transient_reward_env.py#L1) |
| **MAPDN Transient** | `MapdnTransientConfig` | `MapdnTransientOverrideConfig` | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L364](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py#L364) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/overrides/__init__.py#L1) |
| **MAPDN Transient Curriculum** | `MapdnTransientCurriculumConfig` | `MapdnTransientCurriculumOverrideConfig` | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py#L1) |
| | | | [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1) |

### Key Class and Method Reference

| Component | File Path | Key Classes/Methods |
|-----------|-----------|---------------------|
| **Phase Detection** | `mmarl/framework/core/components/transient.py` | `TransientDetectorConfig`, `PhaseAdaptiveRewardConfig` |
| **MW Env Extension** | `multiwalker_transient/overrides/mw_transient_env.py` | `MultiWalkerEnv._update_dynamics()`, `BipedalWalker.get_observation()` |
| **MW Phase Metric** | `multiwalker_transient/overrides/metrics.py` | `TransientPhaseMetric.after_step()` |
| **MW Reward Shaper** | `multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py` | `PhaseAdaptiveRewardShaper.compute()` |
| **MW Curriculum** | `multiwalker_transient/overrides/curriculum_playbook.py` | `CurriculumPlaybook.before_step()` |
| **MW Grid Eval** | `multiwalker_transient/overrides/transient_grid_playbook.py` | `TransientGridPlaybook.on_reset()` |
| **MAPDN Interface** | `mapdn_transient/overrides/interface.py` | `MapdnTransientInterface._extend_observations()` |
| **MAPDN Curriculum** | `mapdn_transient_curriculum/overrides/mapdn_curriculum_playbook.py` | `MapdnCurriculumPlaybook.before_step()` |
| **MAPDN Grid Eval** | `mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py` | `MapdnGridPlaybook.on_reset()` |

### Checkpoint Registry Entries

| Checkpoint Spec | Algorithm | Environment | Config Features |
|-----------------|-----------|-------------|-----------------|
| `TRANSIENT_REWARD_BEST` | MAPPO | MultiWalker Transient | `extended_obs=True`, `phase_reward=True` |
| `FIXED_HYPER_EXT_OBS_PHASE_REWARD` | MAPPO | MultiWalker Transient Reward | Fixed hyperparameters, full extensions |
| `MAPDN_PHASE_REWARD` | MAPPO | MAPDN Transient | `transient_reward=True`, `extended_obs=True` |
| `MAPDN_CURRICULUM_0115_STAB` | MAPPO | MAPDN Curriculum | STAB (phase-adaptive), curriculum trained |
| `SUMO_CURRICULUM_0116_PHASE_REWARD` | MAPPO | SUMO Curriculum | `extended_obs=True`, `transient_reward=True` |

**Checkpoint Specification Example:**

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

**Sources:**
- [/sources/new_arch/eval_runs/checkpoints.py#L730](/sources/new_arch/eval_runs/checkpoints.py#L730)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/__init__.py#L1)
- [/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1](/packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/__init__.py#L1)

## Migration Checklist

To adapt the transient framework to a new environment, follow these steps:

1. **Identify Tracked Variable**: Select a state variable that reflects system stability (e.g., angle, voltage, temperature)

2. **Configure Detector Parameters**:
   - Choose `window_size` based on environment timestep and desired response time
   - Calibrate `delta_steady`, `delta_collapse`, `jerk_threshold` through offline analysis
   - Define `safe_range` based on operational constraints

3. **Extend Observation Space**:
   - Add disturbance type indicators (weight, outage, surge, etc.)
   - Include velocity and acceleration of tracked variable
   - Append `system_phase_code` (0/1/2)

4. **Configure Reward Shaper**:
   - Define phase-specific weight profiles (w1, w2, w3)
   - Tune normalization scales for reward components
   - Set `global_scale` to balance shaped vs. base reward

5. **Implement Curriculum**:
   - Define training stages with step ranges
   - Create event types for disturbances
   - Set trigger probabilities (typically 0.04-0.05)

6. **Create Evaluation Grid**:
   - Design parameter combinations for systematic testing
   - Implement rank-based assignment logic
   - Configure metrics collection with grouping

**Detailed Migration Guide:** See [Migration Guide](#8.5)

**Sources:**
- [/sources/new_arch/docs/transient_migration_plan.md#L1](/sources/new_arch/docs/transient_migration_plan.md#L1)

---

