<!-- 9d5b7adf-760b-4bbb-bf73-d9be3204376b 10545d0c-97b6-42f4-b3a2-e4d979638969 -->
# 核心架构重构：Config 系统嵌套化与算法配置基类实现

## 目标

1.  将 `MultiWalkerEnvConfig` 重构为嵌套结构 `DisturbConfig`。
2.  重构 `BaseAlgoConfig` 为嵌套 dataclass 结构，并实现 `BaseMAPPOAlgoConfig` 等算法配置基类，提供默认的 `asdict` 字典转换。
3.  清理 `BaseInterfaceFactory` 的硬编码。

## 修改计划

### 1. 核心配置系统升级 (Core Config Upgrade)

**文件**: [`packages/MMARL/mmarl/framework/core/configs.py`](packages/MMARL/mmarl/framework/core/configs.py)

- **定义嵌套配置类**:
    - `SeedConfig`: `seed_specify`, `seed`
    - `DeviceConfig`: `cuda`, `cuda_deterministic`, `torch_threads`
    - `TrainConfig`: `n_rollout_threads`, `num_env_steps`, `episode_length` 等
    - `EvalConfig`: `use_eval`, `eval_episodes` 等
    - `RenderConfig`: `use_render`, `render_episodes`
    - `ModelConfig`: `hidden_sizes`, `activation_func` 等
    - `AlgoParamConfig`: `ppo_epoch`, `critic_epoch` 等
    - `LoggerConfig`: `log_dir`
- **重构 `BaseAlgoConfig`**:
    - 移除扁平字段。
    - 使用上述嵌套 Config 作为字段类型。
    - 实现默认 `to_harl_algo_args` (使用 `dataclasses.asdict`)。
- **升级 `BaseEnvConfig`**:
    - 实现默认 `to_harl_env_args` (使用 `dataclasses.asdict`)。

### 2. 实现算法配置基类 (Algorithm Config Implementation)

**文件**: [`packages/MMARL/mmarl/framework/core/algo_configs.py`](packages/MMARL/mmarl/framework/core/algo_configs.py) (新增)

- **创建算法配置基类**:
    - `BaseMAPPOAlgoConfig`: 继承 `BaseAlgoConfig`，填充 MAPPO 默认参数。
    - `BaseHAPPOAlgoConfig`: 继承 `BaseAlgoConfig`，填充 HAPPO 默认参数。
    - `BaseHASACAlgoConfig`: 继承 `BaseAlgoConfig`，填充 HASAC 默认参数。

### 3. MultiWalker 环境配置重构 (MultiWalker Config Refactoring)

**文件**: [`packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/config.py`](packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/config.py)

- **定义扰动配置类**:
    - `DisturbItemConfig`: `disturb_enabled`, `obs_enabled`
    - `DisturbConfig`: `friction`, `motor`, `package_mass` 等子项。
- **重构 `MultiWalkerEnvConfig`**:
    - 使用 `disturbs: DisturbConfig` 替代扁平字段。
    - **Override `to_harl_env_args`**: 虽然基类提供了 `asdict`，但 MultiWalker 需要将 `disturbs` 放入 `custom` 字典中以适配底层环境，因此需要手动实现适配逻辑。

### 4. 迁移转换逻辑 (Migration of Conversion Logic)

**文件**: [`packages/MMARL/mmarl/framework/core/env/env_id.py`](packages/MMARL/mmarl/framework/core/env/env_id.py)

- **重写 `MultiWalkerInterfaceFactory._dict_to_config`**:
    - 适配新的嵌套结构，处理从 HARL `env_args` 到 `MultiWalkerEnvConfig` 的映射。

### 5. 清理基类 (Base Class Cleanup)

**文件**: [`packages/MMARL/mmarl/framework/core/env/interface_factory.py`](packages/MMARL/mmarl/framework/core/env/interface_factory.py)

- **净化 `BaseInterfaceFactory._dict_to_config`**:
    - 移除针对 MultiWalker 的硬编码逻辑。

### To-dos

- [ ] 在 configs.py 中定义嵌套 Config 类，重构 BaseAlgoConfig，实现默认 asdict 转换
- [ ] 创建 algo_configs.py，实现 BaseMAPPOAlgoConfig 等基类
- [ ] 在 config.py 中嵌套化 MultiWalkerEnvConfig 并 override to_harl_env_args
- [ ] 在 env_id.py 中更新 MultiWalkerInterfaceFactory._dict_to_config
- [ ] 清理 interface_factory.py 中的 MultiWalker 特定代码