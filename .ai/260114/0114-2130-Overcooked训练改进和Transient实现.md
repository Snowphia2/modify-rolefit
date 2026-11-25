# Overcooked 训练改进和 Transient 实现

**执行时间**: 2026-01-14 21:30  
**状态**: ✅ 已完成（未审查）  
**提交**: `746de39`

---

## 1. 任务背景

用户报告 Overcooked baseline 训练出现策略崩溃问题：
- 训练 reward 最高达到 ~600，随后急剧下降到 0
- 转折点附近出现 policy_loss 极大值

经分析，问题根因是 PPO 超参数配置不当，导致训练不稳定。

---

## 2. 执行内容

### 2.1 修复 Baseline 超参数

**文件**: `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_baseline/exp_config.py`

| 参数 | 原值 | 修复值 | 说明 |
|------|------|--------|------|
| `num_env_steps` | 40M | **2M** | 降低训练步数，避免过拟合 |
| `lr` | 0.001 | **0.0005** | 降低学习率，防止策略崩溃 |
| `critic_lr` | 0.0005 | **0.0002** | 降低 critic 学习率 |
| `actor_num_mini_batch` | 1 | **4** | 增加 mini_batch，提高稳定性 |
| `max_grad_norm` | 10.0 | **0.5** | 收紧梯度裁剪，防止梯度爆炸 |
| `ppo_epoch` | 10 | **5** | 减少 epoch，降低过拟合风险 |
| `use_linear_lr_decay` | False | **True** | 启用学习率衰减 |

### 2.2 实现 Overcooked Transient 环境

**目录结构**:
```
packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/
├── __init__.py                 # OvercookedTransientEnv 定义
├── entrypoint.py               # 三个 Entrypoint 类
├── exp_config.py               # OvercookedTransientConfig 配置
└── overrides/
    ├── __init__.py             # Override 注册和 Playbook 注册
    ├── interface.py            # OvercookedTransientInterface
    ├── order_surge_event.py    # OrderSurgeEvent 订单激增事件
    ├── order_surge_playbook.py # OrderSurgePlaybook 触发管理
    └── overcooked_curriculum_playbook.py  # 课程学习 Playbook
```

### 2.3 课程学习阶段设计

总训练步数：**2M 步**

| 阶段 | 步数范围 | 事件强度 | 说明 |
|------|----------|----------|------|
| **Stage 1** | 0 - 500k | 无扰动 | 基础训练，学习基本协作技能 |
| **Stage 2** | 500k - 1M | 轻度 | 1-2 个 bonus order，奖励倍数 2.0x |
| **Stage 3** | 1M - 1.5M | 中度 | 2-3 个 bonus order，奖励倍数 2.0x |
| **Stage 4** | 1.5M - 2M | 重度 | 3 个 bonus order，奖励倍数 3.0x |

**扰动控制参数**:
- `min_trigger_step`: 50（episode 中最早触发步数）
- `disturbance_duration`: 100（扰动持续 100 步）
- `trigger_prob`: 0.004（每步触发概率）

### 2.4 运行配置

**新增运行配置**:
- `sources/new_arch/runs/260114/overcooked_baseline_fixed/` - 修复版 baseline
- `sources/new_arch/runs/260114/overcooked_transient/` - 课程学习版本

---

## 3. 技术实现细节

### 3.1 OrderSurgeEvent

订单激增事件通过修改 MDP 配置实现：
- `on_trigger()`: 修改 `mdp.start_bonus_orders` 和 `mdp.order_bonus`
- `on_recover()`: 恢复原始配置

订单修改在下一次 `reset()` 时生效（MDP 状态在 reset 时重新创建）。

### 3.2 OvercookedCurriculumPlaybook

完整复刻 MAPDN 的课程学习机制：
- 基于全局步数（`estimated_global_step`）进行阶段切换
- 基于 episode 步数控制扰动触发时机
- 随机触发概率避免固定模式

---

## 4. 验证结果

- ✅ 所有 Python 文件语法正确
- ✅ 所有导入测试通过
- ✅ 配置文件可以正常加载

---

## 5. 使用方法

### 训练修复版 Baseline

```bash
cd sources/new_arch/runs/260114/overcooked_baseline_fixed
uv run python config.py mode=train
```

### 训练 Transient 版本

```bash
cd sources/new_arch/runs/260114/overcooked_transient
uv run python config.py mode=train
```

---

## 6. 预期效果

- **Baseline Fixed**: 0.5M 步达到 300+ reward，稳定到 2M 步不崩溃
- **Transient**: Stage 1 性能与 baseline 相当，后续阶段能处理订单激增，最终性能应超过 baseline

---

## 7. 文件清单

**修改文件（1 个）**:
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_baseline/exp_config.py`

**新增文件（12 个）**:
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/__init__.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/entrypoint.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/exp_config.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/overrides/__init__.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/overrides/interface.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/overrides/order_surge_event.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/overrides/order_surge_playbook.py`
- `packages/MMARL_custom/mmarl_custom/customized_envs/overcooked_transient/overrides/overcooked_curriculum_playbook.py`
- `sources/new_arch/runs/260114/overcooked_baseline_fixed/config.py`
- `sources/new_arch/runs/260114/overcooked_baseline_fixed/README.md`
- `sources/new_arch/runs/260114/overcooked_transient/config.py`
- `sources/new_arch/runs/260114/overcooked_transient/README.md`
