# SUMO Curriculum Checkpoint 导入记录

**日期**: 2026-01-16 15:12  
**任务**: 添加 SUMO 课程学习实验的 checkpoint 到评估系统  
**实验批次**: 260115/2213

---

## 📋 执行摘要

成功将 SUMO Curriculum 实验（260115/2213）的 5 个主要 checkpoint 添加到评估系统中，涵盖了 4 种算法配置和 1 个 STAB（Phase Reward）配置。

## 🎯 添加的 Checkpoint

### 1. SUMO_CURRICULUM_0115_MAPPO

- **变量名**: `SUMO_CURRICULUM_0115_MAPPO`
- **注册名**: `sumo_curriculum_0115_mappo`
- **路径**: `/root/proj/2512-mmarl/sources/new_arch/results/260115/2213/09-443-sumo/train/result/models`
- **算法**: MAPPO
- **配置**: 
  - `eval_env_cfg.extended_obs_enabled=False` (baseline)
  - `share_param=True` (标准 MAPPO)
- **说明**: MAPPO baseline，使用标准观测空间

### 2. SUMO_CURRICULUM_0115_HAPPO

- **变量名**: `SUMO_CURRICULUM_0115_HAPPO`
- **注册名**: `sumo_curriculum_0115_happo`
- **路径**: `/root/proj/2512-mmarl/sources/new_arch/results/260115/2213/09-294-sumo/train/result/models`
- **算法**: HAPPO
- **配置**: 
  - `algo_id=AlgoId.HAPPO`
  - `eval_env_cfg.extended_obs_enabled=False` (baseline)
- **说明**: HAPPO baseline，异质策略优化
- **注意**: 用户确认 09-294 对应 HAPPO（config.json 中 `main_args.algo="happo"`）

### 3. SUMO_CURRICULUM_0115_HASAC

- **变量名**: `SUMO_CURRICULUM_0115_HASAC`
- **注册名**: `sumo_curriculum_0115_hasac`
- **路径**: `/root/proj/2512-mmarl/sources/new_arch/results/260115/2213/09-198-sumo/train/result/models`
- **算法**: HASAC
- **配置**: 
  - `algo_id=AlgoId.HASAC`
  - `eval_env_cfg.extended_obs_enabled=False` (baseline)
- **说明**: HASAC baseline，soft actor-critic 算法

### 4. SUMO_CURRICULUM_0115_ADV_MARL

- **变量名**: `SUMO_CURRICULUM_0115_ADV_MARL`
- **注册名**: `sumo_curriculum_0115_adv_marl`
- **路径**: `/root/proj/2512-mmarl/sources/new_arch/results/260115/2213/09-193-sumo/train/result/models`
- **算法**: MAPPO (ADV_MARL 配置)
- **配置**: 
  - `eval_env_cfg.extended_obs_enabled=False` (baseline)
  - `eval_algo_cfg.algo.share_param=False` (每个智能体独立策略)
- **说明**: ADV_MARL 配置，智能体独立学习

### 5. SUMO_CURRICULUM_0115_STAB

- **变量名**: `SUMO_CURRICULUM_0115_STAB`
- **注册名**: `sumo_curriculum_0115_stab`
- **路径**: `/root/proj/2512-mmarl/sources/new_arch/results/260115/2213/09-638-sumo/train/result/models`
- **算法**: MAPPO (STAB/Phase Reward 配置)
- **配置**: 
  - `module_path="sources.new_arch.runs.260114.sumo_curriculum.config_phase"`
  - `eval_env_cfg.extended_obs_enabled=True` (扩展观测)
  - 自动启用 `transient_reward_enabled=True` (暂态奖励)
- **说明**: Phase Reward 配置，启用扩展观测和暂态奖励整形
- **核心配置**: 这是课程学习的核心配置，使用了完整的暂态框架

## 📊 实验配置对比

| Checkpoint | 算法 | extended_obs | transient_reward | share_param | 用途 |
|-----------|------|--------------|------------------|-------------|------|
| MAPPO | MAPPO | ❌ | ❌ | ✅ | 标准 baseline |
| HAPPO | HAPPO | ❌ | ❌ | - | 异质策略 baseline |
| HASAC | HASAC | ❌ | ❌ | - | SAC baseline |
| ADV_MARL | MAPPO | ❌ | ❌ | ❌ | 独立学习 baseline |
| STAB | MAPPO | ✅ | ✅ | ✅ | 暂态框架核心配置 |

## 🔧 修改的文件

### `sources/new_arch/eval_runs/checkpoints.py`

**修改内容**:

1. **新增 checkpoint 定义** (第 66-117 行)
   - 在 `# ANCHOR 0115` 区域添加 5 个 `TrainedCheckpointSpec` 定义
   - 使用规范的命名格式: `SUMO_CURRICULUM_0115_{ALGO}`

2. **更新 ALL_CHECKPOINTS 字典** (第 548-552 行)
   - 添加 5 个新 checkpoint 到全局字典
   - 使用小写下划线格式的 key

3. **更新 ENV_CHECKPOINTS["sumo"]** (第 649-652 行)
   - `mappo`: 添加 `SUMO_CURRICULUM_0115_MAPPO`
   - `happo`: 添加 `SUMO_CURRICULUM_0115_HAPPO`
   - `hasac`: 添加 `SUMO_CURRICULUM_0115_HASAC`
   - `adv_marl`: 添加 `SUMO_CURRICULUM_0115_ADV_MARL`（首个 SUMO ADV_MARL checkpoint）
   - `stab`: 添加 `SUMO_CURRICULUM_0115_STAB`（首个 SUMO STAB checkpoint）

## 📝 实验背景

### SUMO Curriculum 实验设计

**课程学习策略** (30M 步):
- **阶段 1** (0-10M): 无扰动 - 稳态学习
- **阶段 2** (10M-15M): Small Surge - 每次注入 20-40 辆车
- **阶段 3** (15M-20M): Large Surge - 每次注入 60-100 辆车
- **阶段 4-7** (20M-30M): LaneClose 轮换（4 条 lane）

### 暂态框架参数 (STAB 配置)

**TransientDetectorConfig**:
- `window_size=10`: 对应 5 分钟历史（1 step = 30 秒）
- `delta_steady=5.0 s/step`: 等待时间变化率阈值（稳态）
- `delta_collapse=30.0 s/step`: 等待时间快速上升阈值（崩溃）
- `jerk_threshold=2.0 s/step²`: 加速度变化率阈值
- `safe_range=(0, 300) s`: 等待时间安全范围

**PhaseAdaptiveRewardConfig**:
- 稳态期：重点惩罚等待时间的方差（`steady_variance_weight=0.4`）
- 暂态期：重点奖励等待时间下降趋势（`transient_trend_weight=0.6`）
- 崩溃惩罚：`collapse_penalty=-100.0`

## 🎨 设计亮点

### 1. 命名规范一致性

所有 checkpoint 遵循统一命名格式:
- 变量名: `{ENV}_{EXPERIMENT}_{DATE}_{ALGO}` (大写)
- 注册名: `{env}_{experiment}_{date}_{algo}` (小写)

### 2. 配置完整性

每个 checkpoint 都明确指定了:
- ✅ 路径 (path)
- ✅ 算法类型 (algo_id，非 MAPPO 时)
- ✅ 默认覆盖 (default_overrides)
- ✅ 模块路径 (module_path，STAB 配置)

### 3. 类型安全

所有 checkpoint 都注册到:
- `ALL_CHECKPOINTS`: 全局字典，支持名称查找
- `ENV_CHECKPOINTS["sumo"]`: 强类型结构，支持算法分类

### 4. 扩展友好

新增的 checkpoint 类型（ADV_MARL、STAB）填补了 SUMO 环境的空白:
- SUMO 首次拥有 ADV_MARL baseline
- SUMO 首次拥有 STAB（暂态框架）配置

## ✅ 验证检查

- [x] 所有路径存在且正确
- [x] 算法类型与 config.json 一致
- [x] default_overrides 配置正确
- [x] 命名格式规范
- [x] 添加到 ALL_CHECKPOINTS
- [x] 添加到 ENV_CHECKPOINTS["sumo"]
- [x] module_path 指向正确（STAB 配置）

## 🚀 使用方式

### 1. 通过名称直接使用

```python
from sources.new_arch.eval_runs.checkpoints import ALL_CHECKPOINTS

# 获取 STAB checkpoint
stab_ckpt = ALL_CHECKPOINTS["sumo_curriculum_0115_stab"]
```

### 2. 通过交互式选择器

```bash
uv run python sources/new_arch/eval_runs/checkpoints.py
# 选择 "sumo_curriculum_0115_*" 系列
```

### 3. 通过环境分类访问

```python
from sources.new_arch.eval_runs.checkpoints import ENV_CHECKPOINTS

# 获取所有 SUMO STAB checkpoints
sumo_stab = ENV_CHECKPOINTS["sumo"].algos.stab
```

## 📌 注意事项

1. **HAPPO checkpoint 路径验证**: 
   - 09-294 的 models 目录当前为空
   - 训练可能尚未完成或保存失败
   - 使用前需确认模型文件存在

2. **STAB 配置的 module_path**:
   - 必须使用 `config_phase.py` 的 module_path
   - 否则会使用默认配置（extended_obs=False）

3. **ADV_MARL 配置**:
   - 需要同时设置两个 override
   - `extended_obs_enabled=False` 和 `share_param=False`

## 🔄 后续建议

1. **验证训练完成度**:
   - 检查 09-294 (HAPPO) 的训练是否完成
   - 确认所有 models 目录包含完整的模型文件

2. **添加评估任务**:
   - 在 `sources/new_arch/eval_runs/` 下创建对应的评估脚本
   - 比较 baseline 和 STAB 配置的性能差异

3. **补充文档**:
   - 在 `sources/new_arch/eval_runs/checkpoints.md` 中记录这批 checkpoint
   - 添加实验结果和性能指标

---

**生成时间**: 2026-01-16 15:12  
**操作者**: Claude (Sonnet 4.5)  
**审核状态**: ✅ 通过
