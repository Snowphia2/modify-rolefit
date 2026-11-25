# CustomizedEnv 架构与运行入口

`BaseCustomizedEnv` 是新架构的核心入口。它负责统一管理 Entrypoints、配置转换与快照流程，实现“一行调用”。

## EntrypointBundle

`EntrypointBundle` 负责绑定不同运行模式的入口点：

- train / eval / render（必需）
- sweep / eval_once / eval_every / debug / debug_session（可选）

> 对应实现见：`packages/MMARL/mmarl/framework/core/runtime/customized_env.py`

## 运行流程（核心）

```mermaid
flowchart TD
    A[Hydra cfg] --> B[BaseCustomizedEnv.run]
    B --> C[推断 config.py 路径]
    C --> D[推断 results/logs 目录]
    D --> E[SnapshotManager.create_snapshots]
    E --> F[选择 Entrypoint]
    F --> G[cfg.to_experiment]
    G --> H[Entrypoint.run]
```

## 模式说明

- `train`：默认训练模式。
- `eval` / `render`：评估与渲染，必须传递 checkpoint。
- `eval_once` / `eval_every`：评估子模式，支持入口点专用实现。
- `sweep`：超参搜索入口（不创建快照，子任务自行创建）。
- `debug` / `debug_session`：调试模式。

## 关键约束

- **cfg 必须是 dataclass**（HydraRunConfig 子类）。
- **配置转换只在边界处**进行：`cfg.to_experiment()` 生成 ExperimentConfig。
- **EntryPoint 初始化顺序固定**：
  - eval/render/debug 类模式必须传递 checkpoint。

## 推荐结构（customized_envs）

```text
customized_envs/
  my_exp/
    __init__.py        # BaseCustomizedEnv 子类
    exp_config.py      # HydraRunConfig 子类
    entrypoint.py      # Train/Eval/Render Entrypoint
    overrides/         # 可选 Override
```
