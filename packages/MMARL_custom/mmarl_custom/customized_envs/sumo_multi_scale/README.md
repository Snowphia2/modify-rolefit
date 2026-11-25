# SUMO Multi-Scale CustomizedEnv

支持 2x2、3x3、4x4 三种场景规模的 SUMO 交通信号控制实验环境。

## 核心特性

1. **统一的 CustomizedEnv**：避免代码重复，三个场景共享同一套实现
2. **参数自动适配**：场景文件、扰动强度、lane_id 根据规模自动调整
3. **灵活切换**：支持配置文件和命令行参数动态切换场景
4. **易于扩展**：添加新场景只需在注册表添加配置

## 场景规模对比

| 场景 | 节点数 | 场景文件 | Surge 范围 | Lane 数量 | 课程阶段数 |
|-----|-------|---------|-----------|----------|----------|
| **2x2** | 4 | 2x2grid | 10-30 辆 | 4 | 6 (2 Surge + 4 LaneClose) |
| **3x3** | 9 | 3x3grid | 20-60 辆 | 9 | 11 (2 Surge + 9 LaneClose) |
| **4x4** | 16 | RESCO/grid4x4 | 40-120 辆 | 4 | 6 (2 Surge + 4 LaneClose) |

## 使用方式

### 方式 1：使用预配置的运行脚本

```bash
# 小场景（2x2，4 节点）
uv run python sources/new_arch/runs/260118/sumo_2x2/config.py

# 中场景（3x3，9 节点）
uv run python sources/new_arch/runs/260118/sumo_3x3/config.py

# 大场景（4x4，16 节点）
uv run python sources/new_arch/runs/260118/sumo_4x4/config.py
```

### 方式 2：通过命令行参数切换场景

```bash
# 在任意配置文件中切换场景
uv run python sources/new_arch/runs/260118/sumo_4x4/config.py \
  env_cfg.scale=SMALL_2x2

uv run python sources/new_arch/runs/260118/sumo_4x4/config.py \
  env_cfg.scale=MEDIUM_3x3
```

### 方式 3：在代码中自定义

```python
from dataclasses import dataclass, field
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleConfig,
    SumoMultiScaleEnvConfig,
)
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import SumoSceneScale

@dataclass
class MyRunConfig(SumoMultiScaleConfig):
    mode: RunMode = RunMode.TRAIN
    
    # 覆盖场景规模
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(
            scale=SumoSceneScale.SMALL_2x2
        )
    )
```

## 课程学习策略

所有场景使用统一的 2M 步课程学习策略：

- **阶段 1 (0-600k)**：无扰动 - 稳态学习
- **阶段 2 (600k-950k)**：Small Surge - 较小流量激增
- **阶段 3 (950k-1.3M)**：Large Surge - 较大流量激增
- **阶段 4+ (1.3M-2M)**：LaneClose 轮换 - 根据 lane_ids 数量动态分配

每个场景的扰动强度会自动调整以适应场景规模。

## 评估配置

使用 Grid Playbook 进行全参数网格测试：
- **Surge 强度**：5 个等级（根据场景 surge 范围均匀分布）
- **LaneClose**：所有可用 lane（根据场景自动调整）
- **扰动窗口**：双窗口（200-700 步，1200-1700 步）
- **Episode 长度**：2000 步（适配双窗口扰动）

## 验证测试

运行配置验证脚本：

```bash
uv run python sources/new_arch/runs/260118/test_multi_scale.py
```

验证内容：
1. ✓ 场景配置注册表正确
2. ✓ 环境配置自动适配
3. ✓ 评估配置正确
4. ✓ 配置转换为 ExperimentConfig

## 架构设计

```
SumoSceneScale (枚举)
    ↓
SCALE_REGISTRY (配置注册表)
    ↓
SumoMultiScaleEnvConfig
    ├── 自动设置 net_file / route_file
    ├── 根据 scale 构建 Playbook
    │   ├── Surge 阶段（参数自适应）
    │   └── LaneClose 阶段（根据 lane_ids 数量动态分配）
    └── 配置 Metrics
```

## Lane ID 命名规则

不同场景的 lane 命名规则：

### 2x2 Grid
- 格式：`{h|v}{row}{col}_{lane_idx}`
- 示例：`h12_0`, `v12_0`（h=水平，v=垂直）

### 3x3 Grid
- 格式：`{junction_id}{E|W|N|S}i_{lane_idx}`
- 示例：`0Ei_0`, `4Si_0`（E/W/N/S=方向，i=incoming）

### 4x4 Grid
- 格式：`{from_junction}{to_junction}_{lane_idx}`
- 示例：`A0B0_1`, `A2B2_1`

## 复用组件

- **Interface**: `SumoTransientInterface`（来自 sumo_transient）
- **OverrideConfig**: `SumoTransientOverrideConfig`（来自 sumo_transient）
- **Playbook**: `SumoCurriculumPlaybook` 和 `SumoGridPlaybook`（来自 sumo_transient）
- **暂态框架**: 完整的暂态检测和奖励整形功能

## Baseline 配置

Baseline 使用相同的场景和课程学习 Playbook，但关闭扩展功能：
- `extended_obs_enabled=False` - 不扩展观测空间（不添加等待时间、导数、阶段信息）
- `transient_reward_enabled=False` - 不使用暂态奖励整形（仅使用原始 pressure reward）

### Baseline vs 主实验对比

| 特性 | 主实验 | Baseline |
|-----|--------|----------|
| 场景规模 | 2x2 / 3x3 / 4x4 | 2x2 / 3x3 / 4x4 |
| 课程学习 | ✓ (Surge + LaneClose) | ✓ (相同) |
| 扩展观测 | ✓ (等待时间、导数、阶段) | ✗ (原始观测) |
| 暂态奖励 | ✓ (自适应奖励整形) | ✗ (原始 pressure) |
| 算法 | MAPPO | MAPPO |
| 训练步数 | 2M | 2M |

### 运行 Baseline

```bash
# 单独运行 baseline
uv run python sources/new_arch/runs/260118/sumo_2x2_baseline/config.py
uv run python sources/new_arch/runs/260118/sumo_3x3_baseline/config.py
uv run python sources/new_arch/runs/260118/sumo_4x4_baseline/config.py

# 批量运行所有实验（主实验 3 个 + baseline 3 个）
cd sources/new_arch/runs/260118
./run.sh start
```

### 批量训练脚本

使用 `run.sh` 脚本可以在 tmux 会话中并行运行 6 个实验：

```bash
# 启动所有实验
./run.sh start

# 查看实验状态
./run.sh status

# 停止所有实验
./run.sh stop

# 查看帮助
./run.sh help
```

### 监控训练

```bash
# 查看所有实验状态
./run.sh status

# 查看特定实验日志
tail -f logs/sumo_2x2.log
tail -f logs/sumo_2x2_baseline.log

# 连接到 tmux 会话
tmux attach -t sumo_multi_scale_sumo_2x2
tmux attach -t sumo_multi_scale_sumo_2x2_baseline

# 在 tmux 中：
#   - Ctrl+B, D: 分离会话（实验继续运行）
#   - Ctrl+C: 停止当前实验
```

### 验证 Baseline 配置

```bash
# 运行验证脚本
uv run python sources/new_arch/runs/260118/test_baseline.py
```

## 扩展新场景

要添加新场景（如 cologne8），只需在 `SCALE_REGISTRY` 添加配置：

```python
SumoSceneScale.COLOGNE_8x8: ScaleSpecificConfig(
    net_file="packages/SUMO/sumo_rl/nets/RESCO/cologne8/cologne8.net.xml",
    route_file="packages/SUMO/sumo_rl/nets/RESCO/cologne8/cologne8.rou.xml",
    num_agents=8,
    lane_ids=["lane1", "lane2", ...],  # 根据实际场景填写
    surge_min=15,
    surge_max=50,
)
```

然后创建对应的运行配置文件即可。
