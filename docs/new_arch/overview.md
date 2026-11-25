# new_arch 结构总览

`sources/new_arch/` 是实验运行与结果管理的主入口，配合 `BaseCustomizedEnv.run()` 自动完成路径推断与快照。

## 目录结构

```text
sources/new_arch/
  runs/          # 训练/评估入口（Hydra config.py）
  eval_runs/     # eval-only 的独立入口
  sweeps/        # 超参搜索入口
  results/       # 运行结果与快照
  docs/          # new_arch 相关说明
  tests/         # new_arch 相关测试
```

## 运行入口约定

- `runs/YYMMDD/<exp>/config.py`
- `eval_runs/YYMMDD/<exp>/config.py`
- `sweeps/<exp>/config.py`（具体结构以项目约定为准）

入口文件的职责：
- 仅做 Hydra 配置注册与一行调用。
- 所有逻辑交给 `CustomizedEnv.run(cfg)`。

## 推荐阅读

- `docs/new_arch/runs_and_results.md`
- `docs/new_arch/eval_and_sweeps.md`
- `sources/new_arch/docs/transient_migration_plan.md`
