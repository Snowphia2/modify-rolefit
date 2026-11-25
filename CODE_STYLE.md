# CODE_STYLE

## 命名约定

- **文件名**：以 `snake_case.py` 为主（如 `customized_env.py`, `path_manager.py`, `base_metric.py`）。
- **类名**：`PascalCase`，并大量使用语义前缀：
  - 抽象基类：`Base*`（`BaseCustomizedEnv`, `BaseEntrypoint`, `BaseMetric`）
  - 配置类：`*Config`（`HydraRunConfig`, `CheckpointConfig`）
  - 规范类：`*Spec`（`MetricSpec`, `EventSpec`, `PlaybookSpec`）
- **函数/变量**：`snake_case`（`to_experiment`, `create_snapshots`, `run_group`）。
- **常量/注册表**：全大写（`METRIC_REGISTRY`, `PLAYBOOK_REGISTRY`, `EVENT_REGISTRY`）。

## 文件组织

- 框架核心按职责分层：`configs/`、`env/`、`runtime/`（`packages/MMARL/mmarl/framework/core/`）。
- 实验实现按“一个实验一个目录”组织：`__init__.py + exp_config.py + entrypoint.py + overrides/`（`packages/MMARL_custom/mmarl_custom/customized_envs/*`）。
- 目录内常见结构是“薄入口 + 厚框架”：
  - 入口 `config.py` 仅做 Hydra 注册与 `CustomizedEnv.run(cfg)` 调用（如 `sources/new_arch/runs/251225/baseline_gamma999/config.py`）。
  - 复杂逻辑在 `framework/core` 或 `overrides/`。

## Import 风格

- 常用顺序：标准库 -> 三方库 -> 项目内模块。
- 广泛使用 `TYPE_CHECKING` 分离类型导入，运行时降级为 `Any`，避免循环依赖（`hydra_config.py`, `customized_env.py`, `base_metric.py`）。
- 多处使用局部导入（函数内 import）处理可选依赖或延迟加载（如 `BaseCustomizedEnv.run`, `BaseEntrypoint` 内部方法）。

## 代码模式（高频）

- **dataclass 优先**：配置对象和参数对象统一 dataclass（`configs.py`, `hydra_config.py`, `base_metric.py`）。
- **模板方法模式**：基类封装流程，子类只填差异（`BaseEntrypoint` + `BaseTrain/Eval/RenderEntrypoint`，`BaseCustomizedEnv` + 实验子类）。
- **Registry + Spec + build**：
  - `Spec` 持有 `impl_id + params`
  - `build()` 查注册表构造实例
  - 插件点统一可 override
- **override 扩展点**：通过 `override_candidate`/`OverrideConfig` 替换实现，不修改框架核心（如 `disturb_env/overrides/__init__.py`, `sumo_transient/overrides/interface.py`）。
- **路径统一化**：`PathManager` 只负责路径生成，`SnapshotManager` 只负责快照与软链，职责分离明确。

## 错误处理风格

- 以“早失败”风格为主：参数/模式不合法直接 `raise ValueError/TypeError`（如 `BaseCustomizedEnv.run`, `MetricSpec.build`, `EventSpec.build`）。
- 对可降级路径采用回退策略：
  - 目录推断失败回退 `Path.cwd()`（`BaseCustomizedEnv._infer_*`）
  - eval 配置缺失回退 train 配置（`BaseInterfaceFactory._extract_mmarl_eval_args`）
- 非关键链路（如外部环境对象读取）使用保护性 `try/except` 返回默认值（`SumoTransientInterface._get_network_t_max`）。

## 日志与输出

- 框架层使用 `common_logger.get_logger(__name__)`。
- 运行入口在最早阶段统一 `setup_logger(log_level)`（`BaseCustomizedEnv.run`）。
- 终端可视化在部分路径使用 `rich` table；评估结果落盘 JSON（`BaseEntrypoint._output_eval_metrics`）。

## 测试约定

- 使用 `pytest`，命名为 `test_*.py`，按功能镜像源码目录（`packages/MMARL/tests/core/...`）。
- 单测偏重“流程拼装验证（wiring）+ 路径/快照行为 + 插件行为”。
- `conftest.py` 提供 mock `wandb` 与 dummy runner fixture，减少外部依赖。
- `sources/new_arch/tests` 包含 `uv run -m` 冒烟测试，验证快照与软链创建。

## 观察到的风格细节

- 注释与文档字符串以中文为主，且常使用分隔块注释（如 `# ═══...`）。
- 类型标注覆盖率较高，但在动态拼装/框架边界处会使用 `Any`、`cast`、`type: ignore`。
- 多数实验配置使用 dataclass；也存在“继承 dataclass 基类但子类改为 `__init__` 赋值”的混合风格（如 `Gamma999EnvConfig`），属于当前代码中的现实并存模式。

## Do's and Don'ts（基于现状提炼）

- `Do`：新增实验优先复用 `BaseCustomizedEnv + EntrypointBundle + HydraRunConfig` 模板。
- `Do`：新增插件优先走 `Spec + REGISTRY` 路径，保持可序列化和可覆盖。
- `Do`：在框架边界再做 dict 转换；内部继续传 dataclass。
- `Don't`：绕过 `BaseCustomizedEnv.run` 直接手写路径/快照逻辑（会破坏 run_group 一致性）。
- `Don't`：在核心流程中引入与模式耦合的分散条件分支，优先复用已有 mode 分派与 entrypoint 机制。
