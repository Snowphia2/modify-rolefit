# Hook 与组件体系

MMARL 的组件系统由 Event / Playbook / Metric 组成，统一由 `MMARLEnvInterfaceWithPluginsBase` 管理，Hook 逻辑在 `step/reset` 中自动注入。

## 核心组件

- **Event**：注入“事件”，对环境产生即时扰动。
- **Playbook**：组合多个事件并可覆写配置，形成场景脚本。
- **Metric**：在运行中自动采集指标，支持 step 与 episode 级统计。

## StepTransition（类型安全）

Metric 接收 `StepTransition`，直接访问 `transition.env.root_env` 获取底层信息，避免依赖 `infos`。

## Hook 顺序

### step() 顺序

```mermaid
flowchart LR
    A[Event.before_step] --> B[Playbook.before_step]
    B --> C[核心 step]
    C --> D[Event.after_step]
    D --> E[Playbook.after_step]
    E --> F[Metric.step]
```

### reset() 顺序

```mermaid
flowchart LR
    A[Event.on_reset] --> B[Playbook.on_reset]
    B --> C[核心 reset]
    C --> D[Metric.reset]
```

## 设计要点

- **消除特殊情况**：Event/Playbook/Metric 为空时自然跳过。
- **解耦**：Metric 不依赖 env 的 infos 填充。
- **类型安全**：环境特定基类（如 MultiWalkerBaseMetric）统一类型签名。

## 典型扩展路径（环境特定基类）

- `framework/envs/<env>/mmarl/events/base_event.py`
- `framework/envs/<env>/mmarl/metrics/base_metric.py`
- `framework/envs/<env>/mmarl/playbooks/base_playbook.py`

这些基类用于把“环境特定类型”集中定义，避免每个 Metric 重复类型检查。
