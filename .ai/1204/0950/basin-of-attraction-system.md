# 吸引域测试系统设计文档

> **创建时间**: 2025-12-04  
> **状态**: 实验性功能（位于实验目录，待测试稳定后迁移回主线）  
> **位置**: `sources/demo_experiment/experiments/basin_of_attraction/`

---

## 一、系统概述

### 1.1 目标

吸引域（Basin of Attraction）测试系统用于评估 MultiWalker policy 在不同环境参数组合下的成功率，通过参数扫描生成成功率热力图，帮助理解 policy 的鲁棒性和性能边界。

### 1.2 核心能力

- **参数扫描**: 自动扫描角度 × 坡长的笛卡尔积组合
- **动态地形配置**: 根据 `rank` 自动切换测试参数，无需手动配置
- **成功判断**: 自动判断 episode 是否成功（完成 max_cycles 且无 walker fall）
- **数据收集**: 按参数组合统计成功率
- **结果可视化**: 生成热力图和统计摘要

### 1.3 设计哲学

**消除特殊情况，让参数扫描自然融入框架**：

- ✅ 使用 rank → 参数映射消除手动配置
- ✅ Episode 成功判断逻辑内置于 Metric，无需外部判断
- ✅ 参数网格自动生成，避免硬编码参数列表
- ✅ 动态地形配置在 reset 前自动应用，无需手动触发
- ✅ **通过继承扩展，而非修改底层代码（开闭原则）**

---

## 二、架构设计

### 2.1 目录结构

```
sources/demo_experiment/experiments/basin_of_attraction/
├── __init__.py
├── Entrypoint.py                    # 实验入口点
├── README.md                        # 使用说明
├── config_class/
│   ├── __init__.py
│   └── exp_config.py               # 实验配置（从 overrides 导入组件）
└── overrides/                       # ⭐ 所有新功能都在这里
    ├── __init__.py                 # 导出所有组件 + OverrideConfig 注册
    ├── parameter_grid.py           # 参数网格生成器
    ├── basin_of_attraction_playbook.py  # 吸引域测试 Playbook
    ├── episode_success_metric.py   # Episode 成功判断 Metric
    ├── basin_of_attraction_metric.py    # 吸引域汇总 Metric
    ├── basin_analyzer.py           # 结果分析工具
    └── custom_interface.py          # 自定义 Interface（通过 env_override 注入 DynamicTerrainMultiWalkerEnv）
```

### 2.2 为什么放在 `overrides/` 目录？

**渐进式开发策略**：

1. **实验性功能先写在实验目录**，避免污染主线代码
2. **测试稳定后迁移回主线**，成为框架的正式功能
3. **符合开闭原则**：通过继承和组合扩展，而非修改底层代码

### 2.3 Override 注册

**重要**：`overrides/__init__.py` 中必须定义 `ExperimentOverrideConfig` 类来注册 `BasinOfAttractionInterface`：

```python
class ExperimentOverrideConfig(OverrideConfig):
    def configure(self) -> None:
        # 注册自定义 Interface，通过 env_override 注入 DynamicTerrainMultiWalkerEnv
        self.register(MultiWalkerEnvInterface, BasinOfAttractionInterface)
```

这样框架会自动使用 `DynamicTerrainMultiWalkerEnv` 作为 `root_env`，支持动态地形配置。

### 2.4 数据流

```
VecEnv (rank: 0, 1, 2, ...)
  ↓
BaseInterfaceFactory.make_train_env()
  ↓
env.env_rank = rank  # 设置环境 rank
  ↓
EnhancedMMARLEnv.reset()
  ↓
ctx["env_rank"] = rank  # 传递到上下文
  ↓
BasinOfAttractionPlaybook.on_reset()
  ↓
ParameterGrid.get_params_by_rank(rank)  # rank → (angle, length)
  ↓
env.root_env.terrain_config = [...]  # 动态设置地形配置
  ↓
MultiWalkerEnv.reset()  # 使用新配置生成地形
  ↓
Episode 运行...
  ↓
EnhancedMMARLEnv.step()  # episode 结束时
  ↓
episode_stats = {
    "success": ...,
    "angle": ...,
    "slope_length": ...,
}
  ↓
EpisodeSuccessMetric.on_episode_end()  # 记录成功情况
BasinOfAttractionMetric.on_episode_end()  # 收集数据
```

---

## 三、核心组件详解

### 3.0 BasinOfAttractionInterface（环境接口 Override）

**文件**: `overrides/custom_interface.py`

**功能**: 通过 `env_override` 机制注入 `DynamicTerrainMultiWalkerEnv`，支持动态地形配置

**关键实现**:

```python
@override_candidate(MultiWalkerEnvInterface)
class BasinOfAttractionInterface(MultiWalkerEnvInterface):
    def _create_environments(self, cfg):
        args = cfg.to_harl_env_args()
        args["custom"]["env_override"] = DynamicTerrainMultiWalkerEnv
        return self._create_environments_with_args(args)
```

**注册方式**: 在 `overrides/__init__.py` 中定义 `ExperimentOverrideConfig` 并注册

**设计亮点**:

- ✅ 使用 `env_override` 机制，优先级最高，跳过所有 scenario 判断
- ✅ 注入 `DynamicTerrainMultiWalkerEnv`，支持动态地形配置
- ✅ 符合开闭原则：通过继承扩展，不修改底层代码

## 四、核心组件详解（续）

### 4.1 ParameterGrid（参数网格生成器）

**文件**: `overrides/parameter_grid.py`

**功能**: 生成角度 × 坡长的笛卡尔积，支持 rank → 参数映射

**关键方法**:

```python
def get_params_by_rank(self, rank: int) -> tuple[int, int]:
    """根据 rank 获取参数组合（循环映射）"""
    idx = rank % len(self.grid)
    return self.grid[idx]
```

**使用示例**:

```python
config = ParameterGridConfig(
    angles=[1, 3, 5],
    slope_lengths=[5, 10]
)
grid = ParameterGrid(config)
angle, length = grid.get_params_by_rank(0)  # (1, 5)
angle, length = grid.get_params_by_rank(1)  # (3, 5)
angle, length = grid.get_params_by_rank(3)  # (1, 10)
```

### 4.2 BasinOfAttractionPlaybook

**文件**: `overrides/basin_of_attraction_playbook.py`

**功能**: 根据 `env_rank` 动态设置地形配置，实现参数扫描

**关键实现**:

```python
def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
    """在 reset 时根据 rank 动态设置地形参数"""
    rank = ctx.get("env_rank", 0)
    angle, length = self._grid.get_params_by_rank(rank)
    
    # 动态修改底层环境的地形配置
    if env.root_env is not None:
        env.root_env.terrain_config = [
            {"type": "flat", "length": p.flat_before},
            {"type": "up", "length": length, "angle": angle},
            {"type": "flat", "length": p.flat_after},
        ]
    
    # 存储到 ctx，供 Metric 使用
    ctx["current_angle"] = angle
    ctx["current_slope_length"] = length
```

**设计亮点**:

- ✅ 在 `EnhancedMMARLEnv.reset()` 中被调用，在底层 `super().reset()` **之前**执行
- ✅ 可以修改 `env.root_env.terrain_config`，然后底层 reset 会使用新配置生成地形
- ✅ 将参数存储到 `ctx`，供 Metric 使用

### 4.3 EpisodeSuccessMetric

**文件**: `overrides/episode_success_metric.py`

**功能**: 记录每个 episode 的成功情况

**成功判断标准**:

- 完成 `max_cycles`（500 步）
- 无 walker fall

**数据记录**:

```python
{
    "success": bool,
    "angle": float,
    "slope_length": int,
    "step": int,
    "any_fall": bool,
}
```

### 4.4 BasinOfAttractionMetric

**文件**: `overrides/basin_of_attraction_metric.py`

**功能**: 按参数组合统计成功率

**结果格式**:

```python
{
    "angle_1_length_5": 0.95,
    "angle_1_length_7": 0.90,
    "angle_3_length_5": 0.85,
    ...
}
```

### 4.5 BasinOfAttractionAnalyzer

**文件**: `overrides/basin_analyzer.py`

**功能**: 结果分析和可视化

**主要方法**:

- `load_results(result_dict) -> pd.DataFrame`: 解析结果字典
- `plot_heatmap(df, save_path)`: 生成热力图
- `export_summary(df, save_path)`: 导出统计摘要

---

## 五、框架修改

### 5.1 Rank 传递机制

**修改文件**: `packages/MMARL/mmarl/framework/core/env/interface_factory.py`

**关键修改**:

```python
def _create_train_instance(
    self,
    env_cfg: "BaseEnvConfig",
    playbook_specs: list["PlaybookSpec"] | None = None,
    metric_cfgs: list["MetricSpec"] | None = None,
    env_rank: int = 0,  # ⭐ 新增参数
) -> "MMARLEnv":
    env = self._create_env_instance(env_cfg, playbook_specs, metric_cfgs)
    env.env_rank = env_rank  # ⭐ 设置环境 rank
    return env

def make_train_env(self, seed, n_threads, env_args):
    def get_env_fn(rank: int):
        def init_env():
            env = self._create_train_instance(..., env_rank=rank)  # ⭐ 传递 rank
            env.seed(seed + rank * 1000)
            return env
        return init_env
    return self._wrap_vec_env(get_env_fn, n_threads)
```

### 5.2 MMARLEnv 添加 env_rank 属性

**修改文件**: `packages/MMARL/mmarl/framework/core/env/base_mmarl_env_interface.py`

```python
class MMARLEnv(ABC):
    # ...
    env_rank: int = 0  # ⭐ 环境在 VecEnv 中的 rank（用于参数扫描等场景）
```

### 5.3 EnhancedMMARLEnv 传递 rank 和构建 episode_stats

**修改文件**: `packages/MMARL/mmarl/framework/core/env/enhanced_env.py`

**关键修改**:

```python
def reset(self) -> ResetReturnType:
    # on_reset hooks（在底层 reset 之前调用）
    ctx = {"step": 0, "env_rank": self.env_rank}  # ⭐ 传递 rank
    for playbook in self._playbooks:
        playbook.on_reset(self, ctx)
    # ...

def step(self, actions) -> StepReturnType:
    ctx = {"step": self.cur_step, "env_rank": self.env_rank}  # ⭐ 传递 rank
    # ...
    if any(result[3]):  # episode 结束
        # ⭐ 构建 episode_stats，包含参数信息和状态
        episode_stats = {
            "step": self.cur_step,
            "max_cycles": self.max_cycles,
            "dones": result[3],
            "angle": ctx.get("current_angle"),
            "slope_length": ctx.get("current_slope_length"),
            "any_fall": self._check_any_fall() if hasattr(self, "_check_any_fall") else False,
            "success": (self.cur_step == self.max_cycles) and (not any_fall),
        }
        for metric in self._metrics:
            metric.on_episode_end(episode_stats)
```

### 5.4 MMARLMultiWalkerEnv 添加 fall 检测

**修改文件**: `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/mmarl_multiwalker_env.py`

```python
def _check_any_fall(self) -> bool:
    """检测是否有 walker fall"""
    if self.root_env is not None and hasattr(self.root_env, "fallen_walkers"):
        return bool(any(self.root_env.fallen_walkers))
    return False
```

---

## 六、使用示例

### 6.1 基本使用

```python
from sources.demo_experiment.experiments.basin_of_attraction import Entrypoint

entrypoint = Entrypoint()
entrypoint.eval()  # 运行评估，自动扫描所有参数组合
```

### 6.2 配置参数扫描范围

**文件**: `config_class/exp_config.py`

```python
self.eval_playbook_specs = [
    PlaybookSpec(
        name="basin_test",
        impl_cls=BasinOfAttractionPlaybook,
        params=BasinOfAttractionParams(
            angles=list(range(1, 51, 2)),  # 1-49度，步长2（25个角度）
            slope_lengths=[5, 7, 10],      # 3种坡长
            flat_before=50,                 # 上坡前50步平地
            flat_after=100,                 # 上坡后100步平地
        ),
    ),
]
```

### 6.3 结果分析

```python
from sources.demo_experiment.experiments.basin_of_attraction.overrides import (
    BasinOfAttractionAnalyzer
)
from pathlib import Path

# 加载结果（从 Metric 的 result() 方法获取）
analyzer = BasinOfAttractionAnalyzer()
df = analyzer.load_results(result_dict)

# 生成热力图
analyzer.plot_heatmap(df, Path("basin_heatmap.png"))

# 导出统计摘要
analyzer.export_summary(df, Path("basin_summary.json"))
```

---

## 七、关键技术细节

### 7.1 Rank → 参数映射

**循环映射策略**:

- 如果 `rank` 超出参数组合总数，会循环映射到网格内
- 例如：75 个组合，rank=75 → idx=0，rank=76 → idx=1

**优势**:

- 支持任意数量的并行环境
- 自动覆盖所有参数组合（如果 `eval_episodes * n_eval_rollout_threads >= 75`）

### 7.2 动态地形配置时机

**关键**: `on_reset` 在底层 `super().reset()` **之前**执行

```python
# EnhancedMMARLEnv.reset() 的执行顺序：
1. ctx = {"step": 0, "env_rank": self.env_rank}
2. for playbook in self._playbooks:
       playbook.on_reset(self, ctx)  # ⭐ 在这里设置 terrain_config
3. result = super().reset()  # ⭐ 底层 reset 会使用新配置生成地形
```

### 7.3 Episode 成功判断

**成功条件**:

```python
success = (self.cur_step == self.max_cycles) and (not any_fall)
```

**判断位置**: `EnhancedMMARLEnv.step()` 中，episode 结束时

---

## 八、未来迁移计划

### 8.1 迁移条件

当以下条件满足时，可以考虑迁移回主线：

1. ✅ 功能经过充分测试，稳定可靠
2. ✅ 代码质量达到主线标准
3. ✅ 有多个实验需要使用此功能
4. ✅ 团队评审通过

### 8.2 迁移步骤

1. **移动到主线目录**:
   - `overrides/parameter_grid.py` → `packages/MMARL/mmarl/framework/core/env/playbooks/parameter_grid.py`
   - `overrides/basin_of_attraction_playbook.py` → `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/playbooks/basin_of_attraction_playbook.py`
   - `overrides/episode_success_metric.py` → `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/episode_success_metric.py`
   - `overrides/basin_of_attraction_metric.py` → `packages/MMARL/mmarl/framework/envs/multiwalker/mmarl/metrics/basin_of_attraction_metric.py`
   - `overrides/basin_analyzer.py` → `packages/MMARL/mmarl/framework/tools/basin_analyzer.py`

2. **更新导入路径**:
   - 更新 `__init__.py` 文件导出
   - 更新实验配置的导入路径

3. **更新文档**:
   - 更新框架文档
   - 更新使用示例

---

## 九、设计原则总结

### 9.1 好品味（Good Taste）

- ✅ **消除特殊情况**: rank → 参数映射消除手动配置
- ✅ **结构设计**: 边界情况自然融入常规逻辑
- ✅ **简洁执念**: 函数短小，只做一件事

### 9.2 开闭原则

- ✅ **通过继承扩展**: `DynamicTerrainMultiWalkerEnv` 继承 `MultiWalkerEnv`
- ✅ **不修改底层代码**: 所有新功能都在实验目录
- ✅ **组合优于继承**: Playbook + Metric 组合实现功能

### 9.3 类型安全

- ✅ **使用 dataclass**: 所有配置都是强类型
- ✅ **完整类型注解**: 所有函数都有类型提示
- ✅ **环境特定基类**: `MultiWalkerBasePlaybook`, `MultiWalkerBaseMetric`

---

## 十、常见问题

### Q1: 为什么参数扫描需要这么多并行环境？

**A**: 每个 `rank` 对应一个参数组合。如果参数组合总数是 75，建议设置 `eval_episodes * n_eval_rollout_threads >= 75` 以确保覆盖所有组合。

### Q2: 如何自定义参数扫描范围？

**A**: 修改 `BasinOfAttractionParams`:

```python
params=BasinOfAttractionParams(
    angles=[10, 20, 30],      # 自定义角度列表
    slope_lengths=[5, 10, 15], # 自定义坡长列表
)
```

### Q3: 如何判断 episode 是否成功？

**A**: 成功条件在 `EnhancedMMARLEnv.step()` 中自动计算：

- 完成 `max_cycles`
- 无 walker fall

### Q4: 如何获取结果数据？

**A**: 从 `BasinOfAttractionMetric.result()` 获取统计结果，或从 `EpisodeSuccessMetric.get_episode_data()` 获取详细数据。

---

## 十一、参考资料

- **计划文档**: `.cursor/plans/-f5acc094.plan.md`
- **实验目录**: `sources/demo_experiment/experiments/basin_of_attraction/`
- **框架核心**: `packages/MMARL/mmarl/framework/core/`
- **MultiWalker 实现**: `packages/MMARL/mmarl/framework/envs/multiwalker/`

---

**文档版本**: v1.0  
**最后更新**: 2025-12-04  
**维护者**: MMARL 团队
