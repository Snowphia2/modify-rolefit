# ARCHITECTURE

## Overview

- MMARL 是一个面向多智能体强化学习（MARL）的“脚本化场景实验框架”，核心目标是把**环境扰动/课程/评估指标**做成可组合组件，并保证运行可复现（`README.md`）。
- 仓库是一个 Python monorepo：`MMARL` 提供稳定框架层，`MMARL_custom` 承载实验实现层，`sources/new_arch` 承载可运行实验入口与结果目录。

## Tech Stack

- 语言：Python 3.11+（根工作区），子包最低 `>=3.8`（`pyproject.toml`, `packages/MMARL/pyproject.toml`）。
- 依赖管理：`uv` workspace（根 `pyproject.toml` 的 `[tool.uv.workspace]`）。
- 配置系统：Hydra + dataclass（`packages/MMARL/mmarl/framework/core/configs/hydra_config.py`）。
- 训练后端：HARL runner（通过 `AlgoId.runner_cls` 注入，`packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py`）。
- 代码质量：Ruff、ty、BasedPyright（`pyproject.toml`, `ruff.toml`, `pyrightconfig.json`）。
- 测试：pytest（`packages/MMARL/tests/**`，根 dev 依赖含 `pytest-mock`）。

## Directory Structure

```text
bionic-gopher/
├── packages/
│   ├── MMARL/
│   │   └── mmarl/framework/
│   │       ├── core/
│   │       │   ├── configs/              # Hydra/Experiment 配置模型
│   │       │   ├── env/                  # 接口抽象 + Event/Playbook/Metric 插件系统
│   │       │   └── runtime/              # CustomizedEnv、Entrypoint、路径/快照插件
│   │       └── envs/                     # multiwalker/sumo/mapdn/overcooked 环境实现
│   ├── MMARL_custom/
│   │   └── mmarl_custom/customized_envs/ # 各实验目录（entrypoint.py/exp_config.py/overrides）
│   ├── HARL/
│   ├── MAPDN/
│   ├── SUMO/
│   ├── COMMON_LOGGER/
│   └── overcooked_ai/
├── sources/new_arch/
│   ├── runs/YYMMDD/<exp>/config.py       # 训练/评估运行入口
│   ├── eval_runs/                         # 批量 checkpoint 评估任务
│   ├── tests/                             # new_arch 冒烟测试
│   └── results/YYMMDD/HHmm/ss-mmm-*/      # 统一结果目录（含快照）
├── docs/                                  # 框架文档（core/env/new_arch）
└── docs_mmarl/                            # 文档站（Next.js + MDX）
```

## Core Components

### 1) 配置层（Hydra → ExperimentConfig）

- `HydraRunConfig` 是运行配置基类，统一 `mode/algo_id/multi_algo_eval/log_level`，并提供默认 `to_experiment()`（`packages/MMARL/mmarl/framework/core/configs/hydra_config.py`）。
- `BaseEnvConfig` 与 `BaseAlgoConfig` 承载环境/算法参数；`ExperimentConfig` 组合 `env_id+env_cfg` 与 `algo_id+algo_cfg`（`packages/MMARL/mmarl/framework/core/configs/configs.py`）。
- `RunMode` 包含 `train/eval/render/eval_once/eval_every/sweep/debug/debug_session`。

### 2) 运行入口层（BaseCustomizedEnv）

- 每个实验是一个 `BaseCustomizedEnv` 子类，通过 `EntrypointBundle` 绑定 `train/eval/render/...`（`packages/MMARL/mmarl/framework/core/runtime/customized_env.py`）。
- `run(cfg)` 负责：
  1. OmegaConf -> dataclass 边界转换
  2. 自动推断 `config.py` 路径
  3. 生成 `run_group`
  4. 调用 `SnapshotManager` 生成快照
  5. 选择 Entrypoint 并执行

### 3) Entrypoint/Runner 适配层

- `BaseEntrypoint` 统一把 `ExperimentConfig` 转换为 HARL 需要的 `args/algo_args/env_args`（`packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py`）。
- Train/Eval/Render 等模式由子类实现行为入口（`packages/MMARL/mmarl/framework/core/runtime/entrypoints/train.py`, `.../eval.py`, `.../render.py`）。
- 支持 Wandb 初始化、Metric 自动定义、Eval 指标汇总输出。

### 4) 环境插件层（Event/Playbook/Metric）

- `MMARLEnvInterfaceWithPluginsBase` 在 `step/reset` 生命周期注入 hooks（`packages/MMARL/mmarl/framework/core/env/interface_with_plugins_base.py`）。
- 执行顺序：
  - `step`: Event.before_step -> Playbook.before_step -> 核心 step -> Event.after_step -> Playbook.after_step -> Metric.step
  - `reset`: Event.on_reset -> Playbook.on_reset -> 核心 reset -> Metric.reset
- 三类插件均采用 `*Spec + REGISTRY + build()` 模式（`.../events/base_event.py`, `.../playbooks/base_playbook.py`, `.../metrics/base_metric.py`）。

### 5) 路径与可复现层

- `PathManager` 统一生成 `run_group`（`YYMMDD/HHmm/ss-mmm-{identifier}`）并拼接标准路径（`packages/MMARL/mmarl/framework/core/runtime/plugins/core/path_manager/path_manager.py`）。
- `SnapshotManager` 在运行前复制：
  - customized_env 源码到 `customized_env_snapshot/`
  - `config.py` 到 `config_snapshot.py`
  - `logs/.../results` 软链到 `results/.../result`
  （`packages/MMARL/mmarl/framework/core/runtime/plugins/core/snapshot/snapshot.py`）。

## Data Flow

```text
Hydra CLI
  -> RunConfig(dataclass)
  -> BaseCustomizedEnv.run(cfg)
     -> cfg.to_experiment()
     -> Entrypoint._to_harl_config()
     -> runner_cls(**{args, algo_args, env_args})
     -> runner.run()/eval()/render()
     -> results + logs symlink + snapshots
```

关键边界：

- 框架内部以 dataclass 强类型配置为主；在 runner 边界转 dict（`BaseEnvConfig.to_harl_env_args()`, `asdict(algo_cfg)`）。
- Eval 可使用 `eval_playbook_specs` 派生独立 eval 配置路径（`BaseEntrypoint._to_harl_config()`）。

## External Integrations

- HARL：环境包装器与 runner 执行（`ShareSubprocVecEnv/ShareDummyVecEnv` 在 `interface_factory.py` 中使用）。
- Wandb：可选日志跟踪，支持 TensorBoard patch 与 metric summary 定义（`entrypoints/base.py`）。
- SUMO/MAPDN/Overcooked/PettingZoo：通过 `EnvId` + `InterfaceFactory` 适配进入 MMARL 环境接口体系。

## Configuration

- 根配置：`pyproject.toml`（workspace、Ruff、ty、依赖）。
- 风格检查：`ruff.toml`。
- 类型检查：`pyrightconfig.json` + `uv run ty check`。
- 实验入口配置：`sources/new_arch/runs/**/config.py`（如 `sources/new_arch/runs/251225/baseline_gamma999/config.py`）。

## Build, Test, Run

- 安装：`uv sync`
- 训练：`uv run -m sources.new_arch.runs.<date>.<exp>.config`
- 评估：`uv run -m ... mode=eval`
- 渲染：`uv run -m ... mode=render`
- 测试：`uv run pytest`（重点目录：`packages/MMARL/tests`, `sources/new_arch/tests`）
- 质量检查：`uv run ruff --fix`、`uv run ty check`

## Deployment / Execution Model

- 该仓库未体现容器化或服务化部署主路径，核心是“离线实验运行 + 结果产物管理”。
- 运行产物按 `run_group/mode` 分层，配合快照与软链保证可追溯性和可复现性。
