<!-- c430929f-a512-4c59-8ee6-34c71a4cdc82 b3e29454-1efb-412f-979b-a5f70c9dada9 -->
# 重构：使用 EnhancedMMARLEnv 替代 Mixin 模式

## 问题

当前使用 Mixin 模式（EventMixin、PlaybookMixin、MetricMixin）通过 `**kwargs` 传递参数，导致：

- `MMARLEnv.__init__()` 收到意外参数报错
- 需要 `MIXIN_CONFIG_KEYS` 清理参数，心智负担重
- MRO 复杂，难以理解

## 解决方案

创建 `EnhancedMMARLEnv` 组合类，内置 Event/Playbook/Metric 功能，替代 Mixin 模式。

```
                    MMARLEnv (抽象基类)
                         ↑
         ┌───────────────┴───────────────┐
         │                               │
MultiWalkerEnvInterface          EnhancedMMARLEnv
(harl类，对接root_env)           (组合类，内置 hook)
         │                               │
         └───────────────┬───────────────┘
                         ↓
              MMARLMultiWalkerEnv (多继承)
```

## 实现步骤

### 1. 创建 EnhancedMMARLEnv

文件：[`packages/MMARL/mmarl/framework/core/env/enhanced_env.py`](packages/MMARL/mmarl/framework/core/env/enhanced_env.py)（新建）

- 继承 `MMARLEnv`
- 内置 `_events`、`_playbooks`、`_metrics` 属性
- 实现 `step()` 和 `reset()` 的 hook 逻辑
- `__init__` 只接受 `playbook_specs` 和 `metric_cfgs`，不调用 `super().__init__()`

### 2. 修改 MMARLMultiWalkerEnv

文件：[`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py`](packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py)

- 改为多继承：`class MMARLMultiWalkerEnv(MultiWalkerEnvInterface, EnhancedMMARLEnv)`
- `__init__` 显式调用两个父类的 `__init__`
- 删除对 Mixin 的依赖

### 3. 修改 interface_factory.py 中的 OverriddenMMARLEnv

文件：[`packages/MMARL/mmarl/framework/core/env/interface_factory.py`](packages/MMARL/mmarl/framework/core/env/interface_factory.py)

- `OverriddenMMARLEnv` 改为多继承 `resolved_interface_cls` 和 `EnhancedMMARLEnv`
- 显式调用两个父类的 `__init__`

### 4. 清理旧代码

- 删除 `MMARLEnvMixinBase` 类（[`base_mmarl_env_interface.py`](packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py)）
- 删除 `MIXIN_CONFIG_KEYS` 常量
- 删除 Mixin 文件：
  - [`events/mixin.py`](packages/MMARL/mmarl/framework/core/env/events/mixin.py)
  - [`playbooks/mixin.py`](packages/MMARL/mmarl/framework/core/env/playbooks/mixin.py)
  - [`metrics/mixin.py`](packages/MMARL/mmarl/framework/core/env/metrics/mixin.py)
- 更新 `__init__.py` 导出

### 5. 更新 env_wrapper.py

文件：[`packages/MMARL/mmarl/framework/core/env/env_wrapper.py`](packages/MMARL/mmarl/framework/core/env/env_wrapper.py)

- `HookedMMARLEnv` 改为继承 `EnhancedMMARLEnv`（如果还需要保留）
- 或直接删除，因为 `EnhancedMMARLEnv` 已经提供了相同功能

## 优势

- 不需要 `**kwargs` 传递参数
- 不需要清理参数的逻辑
- 继承关系清晰，MRO 简单
- `EnhancedMMARLEnv` 可复用于任何新环境

### To-dos

- [ ] 创建 EnhancedMMARLEnv 组合类
- [ ] 修改 MMARLMultiWalkerEnv 为多继承模式
- [ ] 修改 interface_factory.py 中的 OverriddenMMARLEnv
- [ ] 删除 Mixin 相关代码和文件
- [ ] 更新或删除 env_wrapper.py