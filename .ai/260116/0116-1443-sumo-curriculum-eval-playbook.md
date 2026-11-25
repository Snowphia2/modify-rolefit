# SUMO Curriculum 评估分 Rank Playbook 配置

## 执行时间
2026-01-16 14:43

## 任务概述
为 SUMO Curriculum 环境配置测试时的分 rank playbook，并更新对应的评估脚本。

## 修改内容

### 1. 环境配置：添加 Eval Playbook
**文件**: `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/exp_config.py`

在 `SumoCurriculumEvalEnvConfig.__post_init__` 方法中添加了 `eval_playbook_specs` 配置：

```python
self.eval_playbook_specs = [
    PlaybookSpec(
        name="sumo_grid",
        impl_id="custom.sumo.grid",
        params=SumoGridParams(
            num_surge_groups=5,
            surge_min=20,  # 对应训练阶段 Small Surge 最小值
            surge_max=100,  # 对应训练阶段 Large Surge 最大值
            lane_ids=["A0B0_1", "A1B1_1", "A2B2_1", "A3B3_1"],  # 对应训练阶段 4-7
            windows=[
                DisturbanceWindow(trigger_step=200, restore_step=700),
                DisturbanceWindow(trigger_step=1200, restore_step=1700),
            ],
        ),
    ),
]
```

**设计说明**：
- **参数网格设计**：对应训练阶段的课程学习策略
  - 5 个流量激增强度（20-100 等步长），覆盖 Small Surge 20-40 和 Large Surge 60-100
  - 4 个车道关闭（A0B0_1, A1B1_1, A2B2_1, A3B3_1），对应训练阶段 4-7
- **双窗口扰动**：适配 `max_cycles=2000` 的评估环境
  - 窗口 1：trigger_step=200, restore_step=700
  - 窗口 2：trigger_step=1200, restore_step=1700
- **分 rank 机制**：每个 rank 会分配到不同的参数组合（共 9 组：5 个 Surge + 4 个 LaneClose）

### 2. 评估脚本：更新为 SUMO Curriculum
**文件**: `sources/new_arch/eval_runs/260113/sumo_baseline/eval.py`

**主要变更**：
1. **模块路径**：从 `sumo_transient.config` 改为 `sumo_curriculum.mappo_baseline`
2. **Checkpoints**：更新为 SUMO Curriculum 系列
   - `SUMO_CURRICULUM_0115_MAPPO`
   - `SUMO_CURRICULUM_0115_HAPPO`
   - `SUMO_CURRICULUM_0115_HASAC`
   - `SUMO_CURRICULUM_0115_ADV_MARL`
   - `SUMO_CURRICULUM_0115_STAB`
3. **评估参数**：
   - `eval_episodes=9`：覆盖所有参数组合（5 个 Surge + 4 个 LaneClose = 9 组）
   - `n_eval_rollout_threads=8`：8 个并行线程

**注释更新**：添加了详细的说明，解释 eval_playbook_specs 的自动应用机制。

## 设计原则

1. **消除特殊情况**：直接复用训练阶段的参数范围，无需额外配置
2. **一致性**：eval playbook 参数与训练阶段课程学习策略保持一致
3. **自动化**：eval_playbook_specs 自动应用到评估环境，无需手动覆盖

## 参考实现

- **参考文件**：`packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/exp_config.py:279-293`
- **实现模式**：与 mapdn_transient 的分 rank playbook 实现保持一致

## 测试建议

运行评估脚本：
```bash
cd sources/new_arch/eval_runs/260113/sumo_baseline
uv run -m eval
```

预期行为：
- 每个 rank 会分配到不同的参数组合（Surge 或 LaneClose）
- 共 9 个参数组合会被测试
- 双窗口扰动会在指定步数触发和恢复

## 相关文件

- 环境配置：`packages/MMARL_custom/mmarl_custom/customized_envs/sumo_curriculum/exp_config.py`
- 评估脚本：`sources/new_arch/eval_runs/260113/sumo_baseline/eval.py`
- Playbook 实现：`packages/MMARL_custom/mmarl_custom/customized_envs/sumo_transient/overrides/sumo_grid_playbook.py`
