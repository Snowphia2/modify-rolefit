# MMARL 框架核心概述

> **多智能体强化学习的脚本化场景实验框架**

MMARL 是一个为多智能体强化学习（MMARL）实验提供**脚本化场景能力**的框架，让研究者可以轻松构建复杂的测试场景、收集指标数据，并确保实验的完全可复现性。

## 🎯 核心特性

- **🎬 Event 系统** - 在环境运行中注入动态事件（如"第 N 步改变摩擦系数"）
- **📚 Playbook 系统** - 组合多个事件，形成完整的测试场景
- **📊 Metric 系统** - 自动收集和统计环境运行数据
- **🔧 CustomizedEnv 架构** - 一个类管理所有组件，一行代码运行实验
- **🔄 Override 机制** - 在不修改框架代码的前提下扩展功能
- **📸 快照机制** - 自动创建完整快照，确保实验可复现
- **⚙️ Hydra 配置** - 强大的嵌套配置系统，支持命令行覆盖

## 🔮 设计哲学

1. **消除特殊情况** - 让边界情况自然融入常规逻辑
2. **一个类一行调用** - CustomizedEnv 统一管理，一行运行
3. **配置即代码** - 使用 dataclass，而非 dict
4. **类型安全** - 完整的类型注解和 IDE 支持
5. **解耦设计** - Metric 直接从 root_env 获取数据
6. **开闭原则** - 通过 Override 扩展，不修改框架
7. **可复现性** - 快照机制确保实验完全可复现
8. **简洁性** - 极简的运行配置，强大的功能

> "好代码就是不需要例外的代码。" —— Linus Torvalds

## 📦 库结构

本项目包含两个独立的 Python 包：

### 1. MMARL（核心框架）

位于 `packages/MMARL/`，提供框架的核心功能。

### 2. MMARL_custom（用户实验层）

位于 `packages/MMARL_custom/`，包含具体的实验配置。

**设计理念**：

- **MMARL** 是稳定的核心框架，提供抽象层和基础设施
- **MMARL_custom** 是用户实验层，包含具体实验配置，变化频繁
- 分离设计让框架升级不影响用户实验

## 📁 目录结构

### 框架层

```text
mmarl/framework/
├── core/                           # 核心抽象层
│   ├── env/
│   │   ├── base_mmarl_env_interface.py  # MMARLEnv 基类
│   │   ├── enhanced_env.py              # EnhancedMMARLEnv（Hook 功能）
│   │   ├── interface_factory.py         # 接口工厂基类
│   │   ├── events/                      # 事件系统
│   │   ├── metrics/                     # 指标系统
│   │   └── playbooks/                   # 剧本系统
│   ├── customized_env.py          # BaseCustomizedEnv 基类
│   ├── hydra_config.py             # HydraRunConfig 基类
│   ├── snapshot.py                 # SnapshotManager 快照管理
│   ├── configs.py                  # 配置类抽象
│   └── entrypoint_base.py          # 入口点基类
└── envs/multiwalker/               # MultiWalker 环境实现
    ├── harl/                       # 核心接口实现
    └── mmarl/                      # MMARL 扩展（events/metrics/playbooks）
```

### 实验层（MMARL_custom）

```text
packages/MMARL_custom/
└── mmarl_custom/
    └── customized_envs/            # CustomizedEnv 定义
        ├── gamma999/               # 基础 CustomizedEnv（无 override）
        │   ├── __init__.py         # Gamma999Env 类
        │   ├── exp_config.py       # Gamma999Config 配置
        │   └── entrypoint.py       # 三个 Entrypoint 类
        └── disturb_env/            # 带 Override 的 CustomizedEnv
            ├── __init__.py         # DisturbEnv 类
            ├── exp_config.py       # DisturbEnvConfig 配置
            ├── entrypoint.py       # 三个 Entrypoint 类（启用 override）
            └── overrides/          # Override 模块目录
                ├── __init__.py     # OverrideConfig 配置类
                └── ...             # 自定义组件

sources/new_arch/
├── runs/                           # 运行配置
│   └── YYMMDD/
│       └── {exp_name}/
│           └── config.py           # Hydra 入口（极简）
└── results/                        # 实验结果（含快照）
    └── YYMMDD/
        └── {timestamp}/
            └── {mode}/
                ├── customized_env_snapshot/  # 定制环境快照
                ├── config_snapshot.py        # 配置快照
                └── result/                   # 实验结果
```

## 核心类关系

### 环境层（底层）

```text
ExperimentConfig
    ↓
BaseEntrypoint
    ↓
BaseInterfaceFactory
    ↓
┌─────────────────────────────────────────────────────┐
│  MMARLMultiWalkerEnv                                │
│    = MultiWalkerEnvInterface + EnhancedMMARLEnv     │
│                     ↓                               │
│               MMARLEnv (核心环境抽象)               │
└─────────────────────────────────────────────────────┘
```

**MRO**: `MMARLMultiWalkerEnv -> MultiWalkerEnvInterface -> EnhancedMMARLEnv -> MMARLEnv`

### CustomizedEnv 层（顶层）

```text
HydraRunConfig (Hydra 配置)
    ↓ to_experiment()
ExperimentConfig
    ↓
BaseCustomizedEnv
    ├── get_entrypoints() → EntrypointBundle
    │   ├── train: BaseTrainEntrypoint
    │   ├── eval: BaseEvalEntrypoint
    │   └── render: BaseRenderEntrypoint
    └── run(cfg) → SnapshotManager → Entrypoint.run()
```

**设计亮点**：

- `BaseCustomizedEnv` 统一管理所有组件（Entrypoints、Config）
- `HydraRunConfig` 提供 `to_experiment()` 默认实现，子类只需声明类变量
- `SnapshotManager` 自动创建快照，确保实验可复现
- `EntrypointBundle` 容器模式管理三个模式的 Entrypoint

## Hook 执行流程

**step()**: Event.before_step → Playbook.before_step → 核心 step → Event.after_step → Playbook.after_step → Metric.step

**reset()**: 核心 reset → Event.on_reset → Playbook.on_reset → Metric.reset

## 配置流转（关键边界点）

### Hydra 配置到 ExperimentConfig

```text
Hydra (命令行参数)
    ↓
RunConfig (dataclass, 继承 HydraRunConfig)
    ↓ Gamma999Env.run(cfg)
cfg.to_experiment()  →  ExperimentConfig (强类型)
    ↓
Entrypoint.run()
```

**关键转换点**：

- `HydraRunConfig.to_experiment()`：根据 mode 选择 Train/Eval 配置类，构建 ExperimentConfig
- 子类只需声明类变量（`_train_algo_cfg_cls`、`_eval_algo_cfg_cls`、`_env_id`、`_algo_id`），无需覆写方法

### ExperimentConfig 到环境参数

```text
ExperimentConfig (强类型)
    ↓ BaseEntrypoint._to_harl_config()
env_cfg.to_harl_env_args()  →  dict (上层边界)
    ↓
BaseInterfaceFactory._extract_mmarl_args()  →  Config (转换点)
    ↓
MMARL 内部全程强类型 Config
    ↓
cfg.to_harl_env_args()  →  dict (下层边界，传给 PettingZoo)
```

**原则**：MMARL 内部全程使用强类型 Config，只在边界处转换为 dict。

## 运行流程

```text
1. Hydra 解析命令行参数
   ↓
2. 创建 RunConfig 对象（继承 HydraRunConfig）
   ↓
3. 调用 CustomizedEnv.run(cfg)
   ├── 推断 config.py 路径（调用栈查找）
   ├── 推断 results 和 logs 目录
   ├── 创建 SnapshotManager
   │   ├── 复制 customized_env 目录到 results
   │   ├── 复制 config.py 到 results
   │   └── 创建 logs → results 符号链接
   ├── 获取 Entrypoint（根据 mode）
   ├── 转换配置：cfg.to_experiment() → ExperimentConfig
   └── 运行 Entrypoint.run()
```

**设计亮点**：

- **路径自动推断**：通过调用栈查找 config.py，自动推导 results 和 logs 目录
- **快照机制**：运行前自动创建快照，确保实验可复现
- **一行调用**：`CustomizedEnv.run(cfg)` 封装所有逻辑

## 相关 Rule 文件

以下几个文件可以在你需要的时候读取：
它们位于：.cursor/skills/\*

- `@mmarl-components` - Event/Playbook/Metric 组件详解（底层组件系统）
- `@mmarl-usage` - 使用示例和最佳实践（包含 CustomizedEnv 使用指南）
- `@mmarl-patterns` - 好品味 vs 坏品味设计对比（包含新架构设计模式）

# 项目执行规则

每次生成完所有代码后、或者用户表示满意要 commit 时，向用户提问是否需要生成一份执行情况总结，如果要，那么放在.ai/yyMMDD/hhmm-{some-name}.md。some-name 最好用中文。
