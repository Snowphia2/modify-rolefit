# MMARL

> 多智能体强化学习的脚本化场景实验框架

## 核心特性

- **🎬 Event 系统** - 在环境运行中注入动态事件
- **📚 Playbook 系统** - 组合多个事件，形成完整测试场景
- **📊 Metric 系统** - 自动收集和统计环境运行数据
- **🔧 CustomizedEnv 架构** - 一个类管理所有组件，一行代码运行实验
- **🔄 Override 机制** - 不修改框架代码即可扩展功能
- **📸 快照机制** - 自动创建完整快照，确保实验可复现

## 快速开始

```bash
uv python install 3.11
uv sync

# 训练
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config

# 评估
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=eval

# 渲染
uv run -m sources.new_arch.runs.251225.baseline_gamma999.config mode=render
```

## 目录结构

```text
packages/
├── MMARL/                              # 核心框架（稳定层）
│   └── mmarl/framework/
│       ├── core/                       # 核心抽象
│       │   ├── customized_env.py       # BaseCustomizedEnv 基类
│       │   ├── hydra_config.py         # HydraRunConfig 配置
│       │   └── env/                    # 环境抽象（events/metrics/playbooks）
│       └── envs/multiwalker/           # MultiWalker 实现
└── MMARL_custom/                       # 用户实验层（变化频繁）
    └── mmarl_custom/customized_envs/   # CustomizedEnv 定义

sources/new_arch/
├── runs/YYMMDD/{exp_name}/config.py    # 运行配置（极简）
└── results/YYMMDD/{timestamp}/{mode}/  # 实验结果（含快照）
```

## 创建新实验

### 1. 创建 CustomizedEnv

```python
# customized_envs/my_exp/__init__.py
class MyExp(BaseCustomizedEnv):
    default_config_cls = MyExpConfig
    
    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        return EntrypointBundle(train=..., eval=..., render=...)
```

### 2. 创建运行配置

```python
# runs/251225/my_exp/config.py
@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MyExp.run(cfg)  # 一行调用
```

### 3. 命令行覆盖参数

```bash
uv run -m ... env_cfg.max_cycles=1000 algo_cfg.algo.gamma=0.99
```

## 添加新环境

```text
# 1. 实现环境接口
framework/envs/some_env/harl/some_env_interface.py
  └── 继承 MMARLEnvInterfaceBase

# 2. 实现环境配置
framework/envs/some_env/mmarl/config.py
  └── 继承 BaseEnvConfig

# 3. 实现带 hook 的环境
framework/envs/some_env/mmarl/mmarl_some_env.py
  └── 继承 SomeEnvInterface + MMARLEnvInterfaceBaseInterfaceWithPluginsBase

# 4. 注册环境
framework/core/env/env_id.py
  └── 在 EnvId 枚举中添加
```

## 详细文档

- `.cursor/rules/mmarl-core.mdc` - 框架核心概述
- `.cursor/rules/mmarl-components.mdc` - Event/Playbook/Metric 组件详解
- `.cursor/rules/mmarl-usage.mdc` - 使用指南和最佳实践
- `.cursor/rules/mmarl-patterns.mdc` - 设计模式（好品味 vs 坏品味）

## 设计哲学

> "好代码就是不需要例外的代码。" —— Linus Torvalds

- **消除特殊情况** - 让边界情况自然融入常规逻辑
- **配置即代码** - 使用 dataclass，而非 dict
- **解耦设计** - Metric 直接从 root_env 获取数据
- **开闭原则** - 通过 Override 扩展，不修改框架
