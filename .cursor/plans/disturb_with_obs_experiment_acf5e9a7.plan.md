---
name: disturb_with_obs experiment
overview: 创建 disturb_with_obs 实验，包括：(1) 新的 MultiWalker 环境类（通过 override 机制），增加摩擦力和包裹质量的 observation；(2) 训练/评估 Playbooks，使用 Events 机制替代老版本 disturbance；(3) 参数网格测试和 Metrics。
todos:
  - id: create-env-class
    content: 创建 mw_obs_disturbance.py：自定义环境类（override 机制），增加摩擦力和包裹质量 observation
    status: pending
  - id: create-parameter-grid
    content: 复用 parameter_grid.py：参数网格工具（从 basin_of_attraction 复制）
    status: pending
  - id: create-train-playbook
    content: 创建 progressive_disturbance_playbook.py：训练用 Playbook，渐进式扰动（0-500 无扰动，500-1000 随机扰动）
    status: pending
  - id: create-eval-playbook
    content: 创建 disturbance_grid_playbook.py：评估用 Playbook，参数网格测试
    status: pending
  - id: create-metrics
    content: 创建 disturbance_performance_metric.py：扰动性能 Metric
    status: pending
  - id: create-summary
    content: 创建 disturbance_reward_summary.py：扰动-奖励报告生成
    status: pending
  - id: create-config
    content: 创建 exp_config.py：环境配置、算法配置、训练/评估实验配置 + Override 配置
    status: pending
  - id: create-entrypoints
    content: 创建 train.py 和 eval.py：训练和评估入口点
    status: pending
  - id: create-readme
    content: 创建 README.md：实验使用文档和配置说明
    status: pending
---

# disturb_with_obs 实验创建计划

## 核心目标

创建一个新的 MMARL 实验，测试智能体在观测到环境扰动（摩擦力、包裹质量）情况下的表现。

## 架构设计

### 1. 新环境类：增加扰动 Observation（Override 机制）

**位置**：`sources/demo_experiment/experiments/disturb_with_obs/overrides/mw_obs_disturbance.py`

**设计**：

- 继承自 `multiwalker_custom.MultiWalkerEnv` 和 `BipedalWalker`
- 在 `BipedalWalker.get_observation()` 中增加：
  - 地面摩擦力：`self.env.terrain[0].fixtures[0].friction`（参考 `mw_obs_fric.py:268`）
  - 包裹质量：`self.env.package.mass`（参考 `mw_obs_package_mass_stable.py:21`）
- 更新 `observation_space`：原始 24 + 4 + 3 = 31，新增 2 维 → 33 维
- 使用 `@override_candidate` 装饰器标记为可覆写候选
- 在实验配置中通过 `OverrideConfig` 启用

### 2. 训练 Playbook：随机扰动策略

**位置**：`sources/demo_experiment/experiments/disturb_with_obs/overrides/random_disturbance_playbook.py`

**设计**：

- **阶段 1（step 0-500）**：无扰动阶段
  - 让模型学习基本的行走技能
  - 每个 step 都跳过扰动检查
- **阶段 2（step 500-1000）**：随机扰动阶段
  - 每个 step 都有概率触发扰动
  - 触发概率（可配置）：
    - 摩擦力变化概率：5%（默认）
    - 包裹质量变化概率：5%（默认）
  - 扰动范围：
    - 摩擦力：1.5 ~ 3.5（原始值 2.5）
    - 包裹质量：0.5 ~ 1.5（原始值约 1.0）

**实现方式**：

```python
@dataclass
class RandomDisturbanceParams(BasePlaybookParams):
    warm_up_steps: int = 500  # 预热步数，之前不触发扰动
    friction_prob: float = 0.05  # 每 step 触发摩擦力变化的概率
    mass_prob: float = 0.05  # 每 step 触发质量变化的概率
    friction_range: tuple[float, float] = (1.5, 3.5)
    mass_range: tuple[float, float] = (0.5, 1.5)

class RandomDisturbancePlaybook(MultiWalkerBasePlaybook):
    def after_step(self, env, transition, ctx):
        current_step = ctx.get("step", 0)
        p = cast(RandomDisturbanceParams, self.params)
        
        # 阶段 1：预热阶段，不触发扰动
        if current_step < p.warm_up_steps:
            return
        
        # 阶段 2：随机扰动阶段
        # 检查是否触发摩擦力变化
        if random.random() < p.friction_prob:
            new_friction = random.uniform(*p.friction_range)
            # 直接修改环境
            for fixture in env.root_env.world.fixtures:
                if hasattr(fixture, "friction"):
                    fixture.friction = new_friction
        
        # 检查是否触发质量变化
        if random.random() < p.mass_prob:
            new_mass = random.uniform(*p.mass_range)
            # 直接修改包裹质量
            if hasattr(env.root_env.package, "mass"):
                env.root_env.package.mass = new_mass
```

### 3. 评估 Playbook：参数网格测试

**位置**：`sources/demo_experiment/experiments/disturb_with_obs/overrides/disturbance_grid_playbook.py`

**设计**：

- 类似 `BasinOfAttractionPlaybook`，使用参数网格
- 测试参数组合（笛卡尔积）：
  - 摩擦力：[1.5, 2.0, 2.5, 3.0, 3.5]
  - 包裹质量：[0.5, 0.75, 1.0, 1.25, 1.5]
  - 总组合数：5 × 5 = 25 个
- 在 step 50 时触发一次性扰动（给模型稳定后再测试）

### 4. Metrics 和 Summaries

**Metrics**：

- `EpisodeSuccessMetric`：记录 episode 成功情况（复用 basin_of_attraction）
- `DisturbancePerformanceMetric`：记录不同扰动参数下的 reward 和成功率

**Summaries**：

- `DisturbanceRewardSummary`：生成扰动参数与 reward 的关联报告（类似 `TerrainRewardSummary`）

### 5. 实验配置与 Override

**位置**：`sources/demo_experiment/experiments/disturb_with_obs/config_class/exp_config.py`

**关键配置**：

- **Override 配置**：注册自定义环境类
  ```python
  class DisturbWithObsOverrideConfig(OverrideConfig):
      def configure(self) -> None:
          from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import MultiWalkerEnv
          from ..overrides.mw_obs_disturbance import MultiWalkerEnvWithDisturbanceObs
          self.register(MultiWalkerEnv, MultiWalkerEnvWithDisturbanceObs)
  ```

- **环境配置**：
  - 算法：MAPPO
  - max_cycles：1000
  - scenario：`"custom"`
- **训练配置**：使用 `ProgressiveDisturbancePlaybook`
- **评估配置**：使用 `DisturbanceGridPlaybook` + 参数网格

## 文件结构

```
sources/demo_experiment/experiments/disturb_with_obs/
├── __init__.py
├── config_class/
│   ├── __init__.py
│   └── exp_config.py                           # 环境/算法/实验配置 + Override
├── train.py                                     # 训练入口点
├── eval.py                                      # 评估入口点
├── overrides/
│   ├── __init__.py
│   ├── mw_obs_disturbance.py                   # 自定义环境类（通过 override）
│   ├── random_disturbance_playbook.py          # 训练用：随机扰动
│   ├── disturbance_grid_playbook.py            # 评估用：参数网格测试
│   ├── parameter_grid.py                       # 参数网格工具（复用）
│   ├── disturbance_performance_metric.py       # 扰动性能 Metric
│   └── disturbance_reward_summary.py           # 扰动-奖励报告
└── README.md
```

## 关键技术点

### 1. Override 机制注册自定义环境

**好品味**：实验专用代码放在实验目录下，不污染框架代码。

```python
# exp_config.py
from mmarl.framework.core.override import OverrideConfig

class DisturbWithObsOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker_custom import MultiWalkerEnv
        from ..overrides.mw_obs_disturbance import MultiWalkerEnvWithDisturbanceObs
        self.register(MultiWalkerEnv, MultiWalkerEnvWithDisturbanceObs)

# 在实验配置中使用
experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=DisturbWithObsEnvConfig(),
    algo_id=AlgoId.MAPPO,
    algo_cfg=DisturbWithObsAlgoConfig(),
    override_cfg=DisturbWithObsOverrideConfig(),  # ✅ 启用 override
)
```

### 2. 渐进式扰动策略

**训练阶段划分**：

| 阶段 | Step 范围 | 策略 | 触发概率 |

|------|----------|------|---------|

| 基础学习 | 0-500 | 无扰动 | 0% |

| 鲁棒性训练 | 500-1000 | 每 step 随机扰动 | 摩擦力 5%，质量 5% |

**好品味**：

- 消除预先计划，每个 step 实时随机决策
- 可配置的概率阈值，灵活调整扰动频率
- 直接在 Playbook 中修改环境，无需 Events（更简洁）

### 3. 参数网格映射

参考 `ParameterGrid.get_params_by_rank()`：

- rank 0 → (friction=1.5, mass=0.5) @ step 50
- rank 1 → (friction=2.0, mass=0.5) @ step 50
- ...
- rank 24 → (friction=3.5, mass=1.5) @ step 50

## 配置对比表

| 参数 | 训练配置 | 评估配置 | 说明 |

|------|---------|---------|------|

| `scenario` | `"custom"` | `"custom"` | 使用自定义环境 |

| `max_cycles` | 1000 | 1000 | 显式设置（默认 500）|

| `override_cfg` | `DisturbWithObsOverrideConfig` | 同左 | 启用自定义环境类 |

| `playbook_specs` | `RandomDisturbance` | - | 训练时随机扰动（500 步后） |

| `eval_playbook_specs` | - | `DisturbanceGrid` | 评估时参数网格 |

| `metric_cfgs` | 默认 | EpisodeSuccess + DisturbancePerformance | 评估时记录详细数据 |

| `n_eval_rollout_threads` | - | 25 | 25 个并行环境，覆盖 25 个参数组合 |

| `eval_episodes` | - | 25 | 每个参数组合测试 1 次 |

## 实现顺序

1. ✅ 创建 `mw_obs_disturbance.py`：自定义环境类（override）
2. ✅ 创建 `parameter_grid.py`：参数网格工具（复用 basin_of_attraction）
3. ✅ 创建 `random_disturbance_playbook.py`：训练用 Playbook（随机扰动）
4. ✅ 创建 `disturbance_grid_playbook.py`：评估用 Playbook
5. ✅ 创建 `disturbance_performance_metric.py`：性能 Metric
6. ✅ 创建 `disturbance_reward_summary.py`：报告生成
7. ✅ 创建 `exp_config.py`：实验配置 + Override 配置
8. ✅ 创建 `train.py` 和 `eval.py`：入口点
9. ✅ 创建 `README.md`：使用文档

## 好品味设计

### ✅ 消除特殊情况

- Override 机制：实验专用代码在实验目录，不污染框架
- 渐进式扰动：统一使用 Events，只是触发时机不同
- ParameterGrid：自动处理 rank 映射，无需手动分支

### ✅ 类型安全

- 使用 dataclass 定义所有参数配置
- 完整的类型注解和 TYPE_CHECKING
- `@override_candidate` 装饰器确保类型正确

### ✅ 解耦设计

- Metric 直接从 `env.root_env` 获取数据，不依赖 `infos`
- Playbook 独立管理 Events，环境无感知
- Override 机制实现环境替换，上层代码无需修改

### ✅ 代码复用

- 复用 `ParameterGrid`、`EpisodeSuccessMetric`
- 参考 `BasinOfAttractionPlaybook` 的设计模式
- 渐进式扰动复用 Events 机制

### ✅ 实用主义

- 前 500 步无扰动：让模型先学会走路（解决真实问题）
- 后 500 步随机扰动：测试鲁棒性（避免过早失败）