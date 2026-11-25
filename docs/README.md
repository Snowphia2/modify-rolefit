# MMARL 文档索引（本仓库）

本目录整理 MMARL 框架的**核心机制**、**已实现环境支持**与 **new_arch 实验结构**，用于快速理解与落地。

## 目录导航

- 核心机制（core）
  - `docs/core/overview.md`
  - `docs/core/hooks_and_components.md`
  - `docs/core/customized_env.md`
  - `docs/core/override.md`
  - `docs/core/config_and_flow.md`
  - `docs/core/snapshot_and_paths.md`

- new_arch 实验结构
  - `docs/new_arch/overview.md`
  - `docs/new_arch/runs_and_results.md`
  - `docs/new_arch/eval_and_sweeps.md`

- 已实现环境
  - `docs/envs/README.md`
  - `docs/envs/multiwalker.md`
  - `docs/envs/mapdn.md`
  - `docs/envs/sumo.md`
  - `docs/envs/overcooked.md`

## 读者建议

- 想快速上手：先读 `docs/core/overview.md` + `docs/new_arch/overview.md`。
- 想了解 Hook/组件系统：读 `docs/core/hooks_and_components.md`。
- 想理解运行/快照/路径推断：读 `docs/core/customized_env.md` + `docs/core/snapshot_and_paths.md`。
- 想确认环境支持范围：读 `docs/envs/README.md`。

## 更新记录

- 2026-02-04：新增 core/new_arch/envs 文档集，覆盖核心机制与已实现环境。
