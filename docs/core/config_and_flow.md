# 配置流转与边界

MMARL 内部坚持 **强类型 dataclass**，仅在框架边界处使用 dict。

## 配置流转路径

```mermaid
flowchart TD
    A[Hydra DictConfig] --> B[HydraRunConfig dataclass]
    B --> C[cfg.to_experiment]
    C --> D[ExperimentConfig]
    D --> E[BaseEntrypoint._to_harl_config]
    E --> F[env_cfg.to_harl_env_args]
    F --> G[BaseInterfaceFactory._dict_to_config]
```

## 关键点

- `HydraRunConfig`：集中定义 env/algo/wandb 等嵌套配置。
- `to_experiment()`：统一构建 ExperimentConfig，避免重复逻辑。
- `BaseInterfaceFactory`：负责 dict ↔ dataclass 的边界转换。

## 不推荐的做法

- 在框架内部直接传递 dict。
- 在 Metric 内通过 infos 抽取数据。
- 在 env 内做大量 if/else 特殊判断。
