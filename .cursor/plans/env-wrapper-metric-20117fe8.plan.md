<!-- 20117fe8-4da6-4e05-a221-0bf73eab2408 6b4d3d5a-b099-4f64-b0de-2d34a3b30b91 -->
# 重新命名环境层次结构

## 当前层次结构（从下到上）

1. **root_env** - 底层实际运行模拟的层（如 all_multiwalkers_united）
2. **surface_env** - RL库兼容层（如 pettingzoo 的 aec_to_parallel_wrapper）
3. **BaseMMARLEnvInterface** - MMARL标准化接口，可以被用于HARL对接
4. **EventfulEnvWrapper/HookManager** - 添加了event/metric/playbook功能的包装层

## 命名方案

### 方案：使用描述性名称 + 层次后缀

**从下到上的命名：**

1. **`simulator_env`** (原 root_env)

- 含义：底层模拟器环境
- 理由：直接表达这是运行物理模拟的底层环境

2. **`library_env`** (原 surface_env)

- 含义：RL库兼容层环境
- 理由：表达这是为了兼容RL库（pettingzoo等）的适配层

3. **`MMARLStandardEnv`** (原 BaseMMARLEnvInterface)

- 含义：MMARL标准化环境接口
- 理由：明确这是MMARL框架的标准化接口层

4. **`MMARLEnv`** (原 EventfulEnvWrapper/HookManager)

- 含义：完整的MMARL环境（带hook功能）
- 理由：这是最终使用的环境，包含所有功能

### 备选方案（如果觉得名字太长）

如果觉得 `MMARLStandardEnv` 太长，可以考虑：

- `MMARLBaseEnv` - 更简洁，但可能不够明确
- `StandardMMARLEnv` - 强调标准化

## 实现步骤

### 1. 重命名 BaseMMARLEnvInterface

- 文件：`packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py`
- 类名：`BaseMMARLEnvInterface` → `MMARLStandardEnv`
- 属性：`root_env` → `simulator_env`, `surface_env` → `library_env`

### 2. 重命名 EventfulEnvWrapper

- 文件：`packages/MMARL/mmarl/framework/core/env/env_wrapper.py` → `mmarl_env.py`
- 类名：`EventfulEnvWrapper` → `MMARLEnv`
- 属性：`_base_env` → `_standard_env`（内部引用）

### 3. 更新所有引用

- 更新所有导入和使用这些类的地方
- 更新所有访问 `root_env` 和 `surface_env` 的地方

### 4. 更新文档和注释

- 更新所有相关文档
- 更新代码注释，说明层次关系

## 命名对比表

| 层次 | 旧名称 | 新名称 | 说明 |
|------|--------|--------|------|
| L0 | root_env | simulator_env | 底层模拟器 |
| L1 | surface_env | library_env | RL库兼容层 |
| L2 | BaseMMARLEnvInterface | MMARLStandardEnv | MMARL标准化接口 |
| L3 | EventfulEnvWrapper | MMARLEnv | 完整MMARL环境 |

## 设计要点

- **层次清晰**：从 simulator → library → standard → full，逐层向上
- **语义明确**：每个名字都能直接表达其作用
- **易于理解**：新开发者能一眼看出层次关系

### To-dos

- [ ] 重命名 BaseMMARLEnvInterface → MMARLStandardEnv，root_env → simulator_env，surface_env → library_env
- [ ] 重命名 EventfulEnvWrapper → MMARLEnv，文件改名为 mmarl_env.py
- [ ] 更新所有引用旧名称的地方
- [ ] 更新文档和注释，说明新的层次结构