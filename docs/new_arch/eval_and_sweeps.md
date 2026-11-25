# eval_runs 与 sweeps

`eval_runs/` 与 `sweeps/` 是 new_arch 的两类“非标准训练入口”。

## eval_runs

- 目录结构与 `runs/` 类似。
- 用于评估-only 场景，通常绑定已训练的 checkpoint。

示例命令：

```bash
uv run -m sources.new_arch.eval_runs.260121.slope_terrain_eval.config \
  checkpoint.path=/path/to/checkpoint
```

## sweeps

- 专用于超参搜索。
- `BaseCustomizedEnv.run()` 在 `mode=sweep` 时走独立流程，不创建快照（子任务自行创建）。

## 约定

- 所有入口文件仍应保持“一行调用”。
- 复杂配置交由 dataclass，命令行覆盖仅用于实验级调整。
