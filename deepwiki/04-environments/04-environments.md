# Environments

<details>
<summary>Relevant source files</summary>

The following files were used as context for generating this wiki page:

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



This page provides an overview of the supported multi-agent environments in the MMARL framework, including their domain-specific characteristics, cooperative tasks, and control objectives. For implementation details of the base environment integration layer, see [Environment Interface System](#2.5). For environment enhancement capabilities (events, metrics, playbooks), see [Extension Mechanisms](#5).

---

## Overview of Supported Environments

The MMARL framework supports four cooperative multi-agent environments from different domains. Each environment presents unique coordination challenges and control objectives:

| Environment | Domain | Agents | Task | Key Challenge |
|------------|--------|--------|------|---------------|
| **MultiWalker** | Robotics | 3 bipedal walkers | Carry package across terrain | Physical coordination, load balancing |
| **MAPDN** | Power Systems | 6-33 generators | Voltage control in distribution network | Reactive power dispatch, voltage stability |
| **SUMO** | Traffic Control | 4-16 intersections | Minimize vehicle waiting time | Traffic flow optimization, congestion management |
| **Overcooked** | Service Operations | 2 agents | Prepare and deliver orders | Task allocation, spatial coordination |

**Sources:** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1), [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L44](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L44)

---

## Environment Integration Architecture

The following diagram illustrates how environments integrate with the MMARL framework through a three-layer wrapping architecture:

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

**Key Components:**

- **`EnhancedMMARLEnv`**: Provides hook system for events, playbooks, and metrics without modifying base environment code
- **Interface Layer**: Wraps third-party libraries to provide consistent API (`step()`, `reset()`, `observation_space`, `action_space`)
- **HARL Layer**: Converts environment to HARL-compatible format with vectorized observations and global state
- **Base Layer**: Original environment implementations (PettingZoo, pandapower, SUMO TraCI)

**Sources:** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L158](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L158), [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L99](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L99)

---

## Environment-Specific Implementations

### MultiWalker (PettingZoo)

**Core Classes:**
- **`MultiWalkerEnv`** ([/multiwalker_base.py](/multiwalker_base.py)): Box2D physics simulation with bipedal walkers
- **`raw_env`** ([/multiwalker.py#L158](/multiwalker.py#L158)): AEC environment wrapper implementing PettingZoo API
- **`parallel_env`** ([/multiwalker.py#L460](/multiwalker.py#L460)): Parallel wrapper for simultaneous action execution
- **`BipedalWalker`** ([/multiwalker_base.py](/multiwalker_base.py)): Individual walker agent with 4 joint actuators

**Observation Space (31 dimensions):**
- Indices 0-13: Walker state (hull angle/velocity, joint angles/speeds, ground contact)
- Indices 14-23: LIDAR sensor readings
- Indices 24-27: Neighbor relative positions (noisy)
- Indices 28-30: Package relative position and angle (noisy)

**Action Space:** Continuous 4D vector (hip/knee joint forces for each leg), range `[-1, 1]`

**Transient Extensions:**
- **`TransientMultiWalkerEnv`** ([/mw_transient_env.py#L149](/mw_transient_env.py#L149)): Extends observation space with package weight, outage status, angular velocity/acceleration, system phase
- Extended observation: 35 + N dimensions (N = number of walkers)

**Sources:** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L1), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L43](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L43)

---

### MAPDN (Power Distribution Network)

**Core Classes:**
- **`VoltageControl`** ([/voltage_control_env.py#L44](/voltage_control_env.py#L44)): pandapower-based voltage control simulator
- **`MapdnWrapperEnv`** ([/mapdn_env.py#L99](/mapdn_env.py#L99)): Wraps `VoltageControl` to provide dict-based observation API
- **`MapdnHARLEnv`** ([/mapdn_env.py#L208](/mapdn_env.py#L208)): HARL-compatible wrapper with event support

**Three-Layer Architecture:**
```
VoltageControl (pandapower) 
    ↓
MapdnWrapperEnv (dict API)
    ↓
MapdnHARLEnv (HARL format + events)
```

**Control Modes:**
- **Distributed** (mode="distributed"): Each generator is an independent agent (n_agents = n_generators)
- **Decentralised** (mode="decentralised"): Agents control generator zones (n_agents = n_zones - 1)

**State Space Components** (configurable via `state_space` list):
- `"demand"`: Active/reactive power demand at buses
- `"pv"`: PV generator active power output
- `"reactive"`: Reactive power setpoints (actions)
- `"vm_pu"`: Bus voltage magnitudes (per unit)
- `"va_degree"`: Bus voltage angles (degrees)

**Action Space:** Continuous 1D per agent, reactive power setpoint in range `[action_bias - action_scale, action_bias + action_scale]`

**Reward Function:**
```python
reward = -voltage_barrier_loss * voltage_weight 
         - q_loss * q_weight 
         - line_loss * line_weight (optional)
         - dv_dq * dq_dv_weight (optional)
```

**Transient Extensions:**
- **`MapdnTransientInterface`**: Adds voltage derivative observations for transient detection
- **`LoadChangeEventManager`** ([/load_change.py#L15](/load_change.py#L15)): Implements load disturbances with configurable multipliers

**Sources:** [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20), [/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L44](/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L44)

---

### SUMO (Traffic Control)

**Core Classes:**
- **`SumoEnvInterface`**: TraCI wrapper for SUMO traffic simulator
- **`SumoLogger`**: Collects traffic-specific metrics (waiting times, congestion levels)

**Control Objective:** Minimize vehicle waiting times at intersections through adaptive traffic signal control

**Observation Space:** Traffic state including vehicle positions, speeds, queue lengths

**Action Space:** Traffic light phase selections

**Note:** Full implementation details are in the SUMO package (not fully documented in provided files).

---

### Overcooked (Service Operations)

**Core Classes:**
- **`OvercookedInterface`**: Grid-world environment for collaborative cooking tasks
- Layout management for different kitchen configurations

**Task:** Coordinate to prepare orders (chop ingredients, cook, plate, deliver) within time limits

**Observation Space:** Agent positions, ingredient states, order queue

**Action Space:** Discrete movement and interaction actions

**Note:** Full implementation details are in the Overcooked package (not fully documented in provided files).

---

## Observation and Action Space Summary

The following diagram maps environment configurations to observation/action space dimensions:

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

**Observation Space Dimensions:**

| Environment | Base Dimensions | Transient Extensions | Notes |
|------------|-----------------|----------------------|-------|
| MultiWalker | 31 per agent | +4+N (weight, outage, velocity, accel, phase) | N = number of walkers |
| MAPDN Distributed | Variable (depends on `state_space`) | +voltage derivatives | Padded to max length across agents |
| MAPDN Decentralised | Variable (depends on `state_space`) | +voltage derivatives | Zone-based observations |
| SUMO | Variable | — | Traffic state |
| Overcooked | Variable | — | Grid world state |

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L122](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L122), [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L111](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L111)

---

## Control Objectives and Reward Structures

### MultiWalker Reward Function

**Base Reward Components:**
1. **Forward Progress:** `forward_reward * Δx_package * 130 / SCALE` (default `forward_reward=1.0`)
2. **Walker Shaping:** `-5.0 * |head_angle|` (encourages horizontal head orientation)
3. **Fall Penalty:** `fall_reward` (default `-10.0`) per fallen walker
4. **Termination Penalty:** `terminate_reward` (default `-100.0`) if package falls or goes off-left edge

**Transient Reward Extensions:**
- **Phase-Adaptive Reward** ([/phase_adaptive_reward.py#L13](/phase_adaptive_reward.py#L13)): Adjusts reward based on system phase (steady/transient/collapse)
  - **Steady Phase:** Penalizes angular velocity variance and mean
  - **Transient Phase:** Encourages convergence trend (negative ω·α)
  - **Collapse Phase:** Strong penalty (`-50.0` by default)

**Sources:** [/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L25](/packages/HARL/harl/envs/pettingzoo_mw/walker/multiwalker/multiwalker.py#L25), [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L31](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_reward/overrides/reward/phase_adaptive_reward.py#L31)

---

### MAPDN Reward Function

**Voltage Barrier Loss:**
```python
voltage_loss = voltage_barrier(|v - v_nominal|)
```
Supported barrier types: `"l1"`, `"l2"`, `"bowl"`, `"courant_beltrami"`, `"bump"`

**Reactive Power Loss:**
```python
q_loss = mean(|q_mvar|)
```

**Total Reward:**
```python
reward = -(voltage_weight * voltage_loss + q_weight * q_loss)
```

**Additional Penalties:**
- `-200.0` if power flow fails to converge
- Line loss and voltage derivative penalties (optional)

**Sources:** [/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L89](/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L89)

---

## Environment Configuration Classes

The following diagram shows the configuration hierarchy for environment setup:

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

**Configuration Pattern:**
1. Base config defines common parameters (scenario, max_cycles)
2. Environment-specific configs add domain parameters (e.g., `voltage_barrier_type` for MAPDN)
3. Transient configs extend with observation space flags and terrain parameters
4. `to_harl_env_args()` method converts to HARL-compatible dict format

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L48), [/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20](/packages/HARL/harl/envs/mapdn/mapdn_env.py#L20)

---

## Disturbance and Event Systems

Environments support dynamic disturbances through the event system (see [Events and Playbooks](#5.2) for details):

### MultiWalker Disturbances

**Event Types:**
- **`PackageWeightChange`**: Modifies `package_weight` multiplier (range 0.5-2.0)
- **`WalkerOutage`**: Reduces walker action effectiveness by `reduction_factor` (range 0.3-0.7)

**Implementation:** Applied in `step()` method before action execution ([/mw_transient_env.py#L294](/mw_transient_env.py#L294))

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L294](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/mw_transient_env.py#L294)

---

### MAPDN Disturbances

**Event Types:**
- **`LoadChangeEvent`**: Multiplies load reactive power by configurable factor
- **`PvStopEvent`**: Sets specific generator actions to zero (simulates PV outage)

**Implementation:** 
- `LoadChangeEventManager` ([/load_change.py#L15](/load_change.py#L15)) modifies `powergrid.load["q_mvar"]`
- PV stop logic in `VoltageControl.step()` ([/voltage_control_env.py#L225](/voltage_control_env.py#L225))

**Random Triggers:**
- Probability-based activation during training
- Configurable duration windows

**Sources:** [/packages/HARL/harl/envs/mapdn/events/load_change.py#L15](/packages/HARL/harl/envs/mapdn/events/load_change.py#L15), [/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L225](/packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py#L225)

---

## Curriculum Learning Integration

Environments support staged training through curriculum playbooks (see [Curriculum Learning](#5.3) for details):

**MultiWalker Curriculum:**
- **Stage 1 (0-20M steps):** Baseline training without disturbances
- **Stage 2 (20M-30M steps):** Introduce weight changes (5% trigger probability)
- **Stage 3 (30M-40M steps):** Add walker outages (5% trigger probability)

**MAPDN Curriculum:**
- **Stage 1:** Baseline voltage control
- **Stage 2:** Small load variations
- **Stage 3:** Large load disturbances and PV outages

**Configuration:** Defined in `CurriculumPlaybookParams` with `stages` list specifying `start_step`, `end_step`, `event_type`, and `trigger_prob`.

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L86](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L86)

---

## Evaluation Grid Configurations

For systematic evaluation, environments support parameter grid testing through `TransientGridPlaybook`:

**MultiWalker Evaluation Grid:**
- **Weight Scales:** 4 variants (L=large, S=small, NL=no-load, NS=no-small)
- **Outage Configurations:** 3 walkers × 2 scales = 6 combinations
- **Total Scenarios:** 10 single-disturbance configurations

**MAPDN Evaluation Grid:**
- **Load Multipliers:** 10 groups spanning 0.2-2.0 range
- **Outage Configurations:** Per-zone PV outages

**Implementation:** `TransientGridParams` defines grid parameters, `TransientGridPlaybook.get_events()` generates event specifications for each evaluation episode.

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L195](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/exp_config.py#L195)

---

## Environment-Specific Metrics

Each environment collects domain-specific metrics through the metric system (see [Metrics System](#5.1)):

| Environment | Key Metrics | Implementation |
|------------|-------------|----------------|
| MultiWalker | `package_angle`, `package_velocity`, `forward_progress`, `walker_falls`, `transient_phase` | `PettingZooMWLogger`, `TransientPhaseMetric` |
| MAPDN | `voltage_deviation`, `line_loss`, `q_loss`, `solvable_ratio` | `MAPDNLogger` |
| SUMO | `waiting_times`, `congestion_level`, `throughput` | `SumoLogger` |
| Overcooked | `order_completion_rate`, `coordination_efficiency` | `OvercookedLogger` |

**Transient Phase Detection:** `TransientPhaseMetric` classifies system state as steady/transient/collapse based on sliding window analysis of angular dynamics (see [Transient Detection Framework](#8)).

**Sources:** [/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py](/packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient/overrides/metrics.py) (not fully shown in files)

---

