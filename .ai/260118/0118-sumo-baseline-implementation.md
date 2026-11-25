# SUMO Multi-Scale Baseline 实现总结

**日期**: 2026-01-18  
**任务**: 为 SUMO Multi-Scale 创建 baseline 配置和批量训练脚本

## 实现概述

成功为 SUMO Multi-Scale 实验创建了 baseline 配置（关闭扩展观测和暂态奖励），并实现了 tmux 批量训练脚本，支持 6 个实验（主实验 3 个 + baseline 3 个）并行运行。

## 核心设计

### 1. 配置开关机制

利用现有的两个布尔开关实现 baseline：

```python
# 主实验
extended_obs_enabled: bool = True   # 扩展观测空间
transient_reward_enabled: bool = True  # 暂态奖励整形

# Baseline
extended_obs_enabled: bool = False  # 使用原始观测
transient_reward_enabled: bool = False  # 使用原始 pressure reward
```

这些开关通过 `env_args["_mmarl_transient"]` 传递到 `SumoTransientInterface`，在环境初始化时决定是否启用扩展功能。

### 2. Baseline vs 主实验对比

| 特性 | 主实验 | Baseline |
|-----|--------|----------|
| 场景规模 | 2x2 / 3x3 / 4x4 | 2x2 / 3x3 / 4x4 (相同) |
| 课程学习 | ✓ (Surge + LaneClose) | ✓ (相同) |
| 扩展观测 | ✓ (等待时间、导数、阶段) | ✗ (原始观测) |
| 暂态奖励 | ✓ (自适应奖励整形) | ✗ (原始 pressure) |
| 算法 | MAPPO | MAPPO (相同) |
| 训练步数 | 2M | 2M (相同) |
| Wandb 分组 | "baseline" (主实验) | "baseline" (baseline) |

### 3. tmux 批量训练脚本

`run.sh` 脚本功能：
- **启动 6 个实验**：每个实验运行在独立的 tmux 会话中
- **状态监控**：查看所有实验运行状态
- **日志管理**：所有输出重定向到 `logs/<exp_name>.log`
- **会话管理**：支持连接、分离、停止单个或所有实验

## 文件清单

### 新增文件（8 个）

#### Baseline 运行配置（3 个）
- `sources/new_arch/runs/260118/sumo_2x2_baseline/config.py`
- `sources/new_arch/runs/260118/sumo_3x3_baseline/config.py`
- `sources/new_arch/runs/260118/sumo_4x4_baseline/config.py`

#### 批量训练脚本（1 个）
- `sources/new_arch/runs/260118/run.sh` - tmux 批量训练脚本（可执行）

#### 验证脚本（1 个）
- `sources/new_arch/runs/260118/test_baseline.py` - baseline 配置验证脚本

#### 文档（1 个）
- `.ai/260118/0118-sumo-baseline-implementation.md` - 实现总结

### 修改文件（1 个）
- `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_multi_scale/README.md` - 添加 baseline 使用说明

## 验证测试结果

运行 `test_baseline.py` 的验证结果：

✅ **测试 1**: Baseline 配置关闭扩展功能 - 所有 3 个场景配置正确  
✅ **测试 2**: Baseline 与主实验配置对比 - 差异正确  
✅ **测试 3**: Baseline 配置转换为 ExperimentConfig - 转换成功  
✅ **测试 4**: 配置开关传递到 env_args - 正确传递  

```
================================================================================
✅ 所有测试通过！
================================================================================

Baseline 配置验证成功！
```

### 关键验证点

1. **扩展功能正确关闭**：
   - `extended_obs_enabled = False`
   - `transient_reward_enabled = False`

2. **课程学习保留**：
   - 2x2: 6 个阶段（2 Surge + 4 LaneClose）
   - 3x3: 11 个阶段（2 Surge + 9 LaneClose）
   - 4x4: 6 个阶段（2 Surge + 4 LaneClose）

3. **配置开关正确传递**：
   - `env_args["_mmarl_transient"]["reward_enabled"] = False`
   - `env_args["_mmarl_transient"]["extended_obs_enabled"] = False`

## 使用方式

### 快速开始

```bash
# 1. 验证配置
cd /root/proj/2512-mmarl
uv run python sources/new_arch/runs/260118/test_baseline.py

# 2. 启动所有实验
cd sources/new_arch/runs/260118
./run.sh start

# 3. 查看状态
./run.sh status

# 4. 监控日志
tail -f logs/sumo_2x2.log
tail -f logs/sumo_2x2_baseline.log
```

### tmux 会话管理

```bash
# 查看所有 tmux 会话
tmux ls

# 连接到特定会话
tmux attach -t sumo_multi_scale_sumo_2x2
tmux attach -t sumo_multi_scale_sumo_2x2_baseline

# 在 tmux 中：
#   - Ctrl+B, D: 分离会话（实验继续运行）
#   - Ctrl+C: 停止当前实验

# 停止所有实验
./run.sh stop
```

### 单独运行实验

```bash
# 主实验
uv run python sources/new_arch/runs/260118/sumo_2x2/config.py
uv run python sources/new_arch/runs/260118/sumo_3x3/config.py
uv run python sources/new_arch/runs/260118/sumo_4x4/config.py

# Baseline
uv run python sources/new_arch/runs/260118/sumo_2x2_baseline/config.py
uv run python sources/new_arch/runs/260118/sumo_3x3_baseline/config.py
uv run python sources/new_arch/runs/260118/sumo_4x4_baseline/config.py
```

## 6 个实验对比表

| 实验名称 | 场景规模 | 扩展观测 | 暂态奖励 | Wandb Group | Wandb Tags |
|---------|---------|---------|---------|-------------|------------|
| sumo_2x2 | 2x2 (4节点) | ✓ | ✓ | baseline | [multi-scale, 2x2, sumo] |
| sumo_3x3 | 3x3 (9节点) | ✓ | ✓ | baseline | [multi-scale, 3x3, sumo] |
| sumo_4x4 | 4x4 (16节点) | ✓ | ✓ | baseline | [multi-scale, 4x4, sumo] |
| sumo_2x2_baseline | 2x2 (4节点) | ✗ | ✗ | baseline | [baseline, 2x2, sumo] |
| sumo_3x3_baseline | 3x3 (9节点) | ✗ | ✗ | baseline | [baseline, 3x3, sumo] |
| sumo_4x4_baseline | 4x4 (16节点) | ✗ | ✗ | baseline | [baseline, 4x4, sumo] |

## 技术亮点

### 1. 零代码重复
- Baseline 完全复用主实验的 CustomizedEnv
- 通过配置开关实现功能差异
- 无需创建新的 Interface 或 Override

### 2. 配置开关设计
```python
# 在 exp_config.py 中定义
extended_obs_enabled: bool = True
transient_reward_enabled: bool = True

# 在 to_harl_env_args() 中传递
env_args["_mmarl_transient"] = {
    "reward_enabled": self.transient_reward_enabled,
    "extended_obs_enabled": self.extended_obs_enabled,
}

# 在 interface.py 中使用
if self._transient_reward_enabled:
    # 应用暂态奖励整形
    
if self._extended_obs_enabled:
    # 扩展观测空间
```

### 3. tmux 会话管理
- **并行运行**：6 个实验同时训练，充分利用资源
- **独立监控**：每个实验独立会话，可单独查看日志
- **持久化**：断开 SSH 后实验继续运行
- **易管理**：统一的启动、停止、状态查询接口

### 4. 完整的验证覆盖
- 配置正确性验证
- 主实验 vs Baseline 对比验证
- 配置转换验证
- env_args 传递验证

## 实验设计理念

### Baseline 的定义

在本实验中，baseline 的定义：
1. **相同的场景**：使用相同的 2x2/3x3/4x4 场景
2. **相同的课程学习**：使用相同的 Playbook 和扰动策略
3. **原始的观测和奖励**：关闭所有增强功能

这样的设计确保：
- **公平对比**：唯一的差异是观测和奖励，其他条件完全相同
- **有效性验证**：可以清晰地评估扩展观测和暂态奖励的效果

### 为什么保留课程学习？

Baseline 保留课程学习 Playbook 的原因：
1. **对照组设计**：主实验和 baseline 面对相同的环境挑战
2. **真实性**：评估增强功能在复杂场景（有扰动）下的效果
3. **公平性**：两组实验的难度相同，只有方法不同

## 预期实验结果

基于设计，预期实验结果：

### 主实验（扩展观测 + 暂态奖励）优势
- **更快收敛**：暂态奖励提供更强的学习信号
- **更好的暂态性能**：扩展观测包含阶段信息，智能体能识别暂态
- **更稳定的训练**：自适应奖励减少训练波动

### Baseline（原始观测 + 原始奖励）挑战
- **盲目应对**：无法识别系统处于稳态还是暂态
- **奖励稀疏**：原始 pressure reward 变化缓慢
- **泛化困难**：缺少阶段信息，难以适应不同强度的扰动

## 统计数据

- **新增文件**: 8 个（3 个 baseline 配置，1 个 run.sh，1 个测试，1 个总结）
- **修改文件**: 1 个（README）
- **实验数量**: 6 个（主实验 3 个 + baseline 3 个）
- **场景规模**: 3 种（2x2/3x3/4x4）
- **智能体总数**: 29 个（4+9+16）
- **训练步数**: 每个实验 2M 步
- **测试覆盖**: 4 个测试场景，全部通过

## 下一步

训练完成后的分析：
1. **性能对比**：主实验 vs Baseline 在不同场景的性能差异
2. **收敛速度**：学习曲线对比
3. **暂态应对**：在扰动期间的表现对比
4. **泛化能力**：在评估网格中的表现对比

可视化分析：
- Wandb 中按 group 和 tags 过滤
- 绘制学习曲线对比图
- 分析暂态检测准确率
- 对比不同规模场景的性能差异
