---
name: c-import-checkpoint
description: 在 sources/new_arch/eval_runs/checkpoints.py 中添加新的训练 checkpoint
disable-model-invocation: true
---
# Add Checkpoint 命令

在 `sources/new_arch/eval_runs/checkpoints.py` 中添加新的训练 checkpoint。

## 必需信息

用户需要提供：

1. **模型路径**
2. **环境类型** - multiwalker / mapdn / sumo / overcooked
3. **是否需要 compatible_obs** - 是/否（决定 `default_overrides` 内容）
4. **算法类型**（可选）- 默认 MAPPO，其他需指定 algo_id（HAPPO/HASAC 等）

## 执行步骤

0. 查看都有哪些 checkpoint。

```bash
find {{用户提供的目录}} -type d -name "models" 2>/dev/null | head -5
```

1. 在 `checkpoints.py` 的 `# ANCHOR 0113` 区域添加新的 `TrainedCheckpointSpec`：

   - 变量名格式：`{ENV}_{ALGO}_{DATE}`（如 `MW_MAPPO_0113`）
   - name 字段：小写下划线格式（如 `mw_mappo_0113`）
   - path：用户提供的完整路径
   - default_overrides：自行推测
   - algo_id：非 MAPPO 时需指定（如 `algo_id=AlgoId.HAPPO`）
   - module_path：如果用户特意要求，才设定
2. 将新 checkpoint 添加到 `ALL_CHECKPOINTS` 字典

## 示例输入

```
添加 checkpoint，multiwalker，不要 compatible_obs
 (/path/to/models)...
```

## 示例输出

```python
MW_MAPPO_0113 = TrainedCheckpointSpec(
    name="mw_mappo_0113",
    path="/path/to/models",
    default_overrides=[],
)
```
