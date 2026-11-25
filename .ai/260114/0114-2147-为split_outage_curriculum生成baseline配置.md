# 为 split_outage_curriculum 生成 baseline 配置

**执行时间**: 2026-01-14 21:47  
**任务**: 在 `sources/new_arch/runs/260112/split_outage_curriculum` 目录下生成 5 个 baseline 配置文件

## 📋 任务概述

参考 `sources/new_arch/runs/260112/split_weight_curriculum` 目录中的 baseline 文件，为 `split_outage_curriculum` 生成对应的 baseline 配置文件。

## ✅ 完成的工作

### 1. 生成的文件

在 `sources/new_arch/runs/260112/split_outage_curriculum/` 目录下创建了 5 个 baseline 配置文件：

| 文件 | 算法 | 训练步数 | 说明 |
|------|------|----------|------|
| `happo_baseline.py` | HAPPO | 40M | 学习率 0.00015（用户修改为 0.00015） |
| `hasac_baseline.py` | HASAC | 40M | Off-policy 算法，使用 SAC 参数 |
| `mappo_baseline.py` | MAPPO | 40M | 共享参数，固定顺序 |
| `maddpg_baseline.py` | MADDPG | 40M | 对照组算法 |
| `adv_marl_baseline.py` | ADV_MARL (MAPPO) | 30M | 使用 MAPPO 算法，clip_param=0.05 |

### 2. 关键改动

#### 配置类切换
- **从**: `SplitWeightRunConfig` / `SplitWeightEnvConfig`
- **到**: `SplitOutageRunConfig` / `SplitOutageEnvConfig`

#### 训练步数调整
- **HAPPO/HASAC/MAPPO/MADDPG**: 从 30M 增加到 **40M** 步
  - 原因：`SplitOutageEnvConfig` 的课程学习阶段延伸到 40M 步
  - Outage 阶段在 30M-40M，需要完整覆盖
- **ADV_MARL**: 保持 **30M** 步
  - 原因：ADV_MARL 原本是 20M 步，适当增加到 30M 以覆盖 Weight 阶段

#### 超参数继承
- 所有算法配置继承自 `split_weight_curriculum` 的 handpicked 超参数
- 保持算法特性不变，只切换环境配置

### 3. 课程学习阶段

`SplitOutageEnvConfig` 的课程学习策略：
- **阶段 1** (0-20M)：无扰动
- **阶段 2** (20M-25M)：Small Weight (0.2~1.0)
- **阶段 3** (25M-30M)：Large Weight (1.0~2.0)
- **阶段 4** (30M-33M)：Outage Walker 0
- **阶段 5** (33M-36M)：Outage Walker 1
- **阶段 6** (36M-39M)：Outage Walker 2
- **阶段 7** (39M-40M)：随机 Outage

## 📝 代码质量检查

### ✅ 通过项
- ✅ 所有文件使用正确的配置类（`SplitOutageRunConfig` / `SplitOutageEnvConfig`）
- ✅ 导入语句正确
- ✅ 类型注解完整
- ✅ 注释清晰，说明超参数来源
- ✅ 代码结构一致，遵循项目规范

### ⚠️ 注意事项
- `happo_baseline.py` 中注释仍说"比 MAPPO 小 10 倍"，但实际 `lr=0.00015` 比 `lr=0.001` 小约 6.67 倍
  - 这是用户修改后的值，已保持原样
  - 如需更新注释，可后续修改

## 🔄 Git 提交

**Commit**: `2dd7f07`  
**Message**: `feat: 为 split_outage_curriculum 添加 5 个 baseline 配置文件`

**变更统计**:
- 5 个新文件
- 455 行新增代码

## 📊 文件对比

### 与 split_weight_curriculum 的差异

| 项目 | split_weight_curriculum | split_outage_curriculum |
|------|------------------------|------------------------|
| 配置类 | `SplitWeightRunConfig` | `SplitOutageRunConfig` |
| 环境配置 | `SplitWeightEnvConfig` | `SplitOutageEnvConfig` |
| 课程阶段 | Weight 扰动 (20M-30M) + Outage (30M-40M) | Weight (20M-30M) + 分阶段 Outage (30M-40M) |
| 训练步数 | 30M (大部分算法) | 40M (大部分算法) |

## 🎯 后续建议

1. **验证配置**: 运行一个 baseline 确保配置正确
2. **更新注释**: 如需要，更新 `happo_baseline.py` 中的注释以反映实际的学习率比例
3. **文档**: 如需，可在目录下添加 README 说明各 baseline 的用途

## 📚 相关文件

- 参考目录: `sources/new_arch/runs/260112/split_weight_curriculum/`
- 配置定义: `packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/exp_config.py`
- 环境实现: `packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/__init__.py`
