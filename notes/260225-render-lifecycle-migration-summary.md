# Render 生命周期迁移与测试总结（260225）

## 1. 变更目标

本次变更聚焦 `notes/260224-runner-lifecycle-migration-blueprint.md` 中的 **Render 部分迁移**，目标是：

- 在 MMARL runtime 层建立统一 render 生命周期骨架（不修改 `packages/HARL`）
- 收敛 on-policy / off-policy render 流程到同一抽象结构
- 统一 render 返回协议为三元组 `(rgb_array, rewards_arr, extra_data)`
- 保持旧返回结构（2/4 元组）在入口点层的兼容解包

> 本次未新增业务测试框架，不改 train/eval 主循环语义。

---

## 2. 代码变更总览

### 2.1 核心 runtime 抽象（BaseRunner）

文件：`packages/MMARL/mmarl/framework/core/runtime/base_runner.py`

新增 render 生命周期骨架：

- `execute_render(render_mode="human")`
- `_execute_render_serial(render_mode)`
- `_render_log_start()`
- `_render_use_parallel()`
- `_render_parallel(render_mode)`（默认回退到串行）
- `_render_init_runtime(render_mode)`（抽象）
- `_render_on_episode_start(...)`（默认 no-op）
- `_render_step(...)`（抽象）
- `_render_should_stop_episode(...)`（默认 done 聚合）
- `_render_on_episode_end(...)`（默认 no-op）
- `_render_collect_outputs(...)`（抽象）

新增统一 collector 注入入口：

- `set_render_collector(collector)`

说明：

- `render()` 仍保持对外接口不变，但内部走 `execute("render", ...)` -> 统一骨架。

---

### 2.2 OnPolicy render 迁移

文件：`packages/MMARL/mmarl/framework/core/runtime/on_policy_base_runner.py`

主要改动：

- `execute(mode="render")` 从透传 `runner.render(...)` 改为 `self.execute_render(...)`
- 实现 on-policy render 两核：
  - `_render_step(...)`：`actor.act(... deterministic=True)` + `env.step` + runtime 推进 + collector `on_step`
  - `_render_collect_outputs(...)`：组装三元组输出并处理 SMAC replay
- 实现：
  - `_render_init_runtime(...)`
  - `_render_on_episode_start(...)`
  - `_render_on_episode_end(...)`
  - `_render_parallel(...)`
  - `_render_parallel_batch(...)`

兼容保留：

- `manual_expand_dims` 分支语义
- `manual_render/manual_delay` 语义
- collector 生命周期触发（start/step/end）

---

### 2.3 OffPolicy render 迁移

文件：`packages/MMARL/mmarl/framework/core/runtime/off_policy_base_runner.py`

主要改动：

- `execute(mode="render")` 从透传 `runner.render(...)` 改为 `self.execute_render(...)`
- 实现 off-policy render 两核：
  - `_render_step(...)`：`get_actions(add_random=False)` + `env.step` + runtime 推进
  - `_render_collect_outputs(...)`：统一返回三元组，`extra_data={}`
- 实现：
  - `_render_init_runtime(...)`
  - `_render_on_episode_start(...)`
  - `_render_on_episode_end(...)`
  - `_render_parallel(...)`
  - `_render_parallel_batch(...)`

兼容保留：

- `manual_expand_dims`、`manual_render`、`manual_delay` 逻辑
- SMAC replay 触发逻辑

---

### 2.4 Entrypoint 解包与兼容

文件：`packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py`

改动：

- 重构 `_render()` 内部解包逻辑：
  - 优先按三元组协议处理
  - 兼容旧 2/4 元组
  - 移除原有 online/offline + multiwalker 的硬编码返回值分支依赖
- MultiWalker 额外数据统一从 `extra_data` 读取（`episode_obses_arr` / `lidar_obs_arr`）

文件：`packages/MMARL/mmarl/framework/core/runtime/entrypoints/render.py`

改动：

- `_do_render()` 解包逻辑增强：
  - 支持 3/2/4 元组
  - 对非法结构抛出明确异常

---

## 3. 返回协议调整

迁移后 runtime runner 的目标输出：

- `render_mode == "rgb_array"`：
  - `tuple(rgb_array, rewards_arr, extra_data)`
- 其他模式：
  - `None`

其中：

- on-policy：`extra_data` 由 collector 结果提供（可为空）
- off-policy：`extra_data` 默认 `{}`（当前无 collector 扩展）

---

## 4. 新增/更新测试

### 4.1 BaseRunner render 骨架测试

文件：`packages/MMARL/tests/core/runtime/test_base_runner_bootstrap.py`

新增测试与覆盖点：

1. `test_base_runner_execute_render_serial_uses_unified_skeleton`
   - 验证 `execute_render()` 串行骨架按 `render_episodes` 驱动 episode 循环
   - 验证 `_render_step` / `_render_collect_outputs` 调用链真实生效

2. `test_base_runner_execute_render_dispatches_parallel`
   - 验证 `env_num > 1 && not manual_expand_dims` 条件下走并行分支
   - 验证并行路径调度生效（通过 `_render_parallel` 覆写返回值断言）

3. 测试夹具补充：
   - `_RecordingBaseRunner` 新增抽象方法实现，满足新 BaseRunner 抽象契约
   - 新增 `_ParallelRecordingRunner` 用于并行分支测试

---

### 4.2 Render Entrypoint 兼容解包测试

文件：`packages/MMARL/tests/core/runtime/entrypoints/test_render_entrypoint.py`

新增测试与覆盖点：

1. `test_do_render_compatible_with_2_tuple`
   - 验证 `_do_render()` 可兼容旧 2 元组返回
   - 验证补全 `extra_data={}` 不会破坏主数据

2. `test_do_render_compatible_with_4_tuple`
   - 验证 `_do_render()` 可兼容旧 4 元组返回
   - 验证 `episode_obses_arr/lidar_obs_arr` 正确映射到结果字典

3. 现有测试保持：
   - `test_do_render_merges_extra_data` 继续验证 3 元组场景下 `extra_data` 合并语义

4. 测试稳定性修复：
   - `DummyRunner` 增加 `close()`，避免 atexit 清理阶段误报

---

## 5. 测试与检查执行记录

### 5.1 变更相关测试

已执行：

```bash
uv run pytest packages/MMARL/tests/core/runtime/test_base_runner_bootstrap.py \
  packages/MMARL/tests/core/runtime/entrypoints/test_render_entrypoint.py -q
```

结果：

- `10 passed`

### 5.2 静态检查（按要求）

已执行（全仓）：

```bash
uv run ruff check --fix
uv run ty check
```

结果：

- 全仓存在大量历史遗留问题（ARCHIVED/HARL/sources 等），命令返回非零
- 这些问题并非本次 render 迁移引入

已执行（本次相关文件）：

```bash
uv run ruff check --fix \
  packages/MMARL/mmarl/framework/core/runtime/base_runner.py \
  packages/MMARL/mmarl/framework/core/runtime/on_policy_base_runner.py \
  packages/MMARL/mmarl/framework/core/runtime/off_policy_base_runner.py \
  packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py \
  packages/MMARL/mmarl/framework/core/runtime/entrypoints/render.py \
  packages/MMARL/tests/core/runtime/test_base_runner_bootstrap.py \
  packages/MMARL/tests/core/runtime/entrypoints/test_render_entrypoint.py

uv run ty check \
  packages/MMARL/mmarl/framework/core/runtime/base_runner.py \
  packages/MMARL/mmarl/framework/core/runtime/on_policy_base_runner.py \
  packages/MMARL/mmarl/framework/core/runtime/off_policy_base_runner.py \
  packages/MMARL/mmarl/framework/core/runtime/entrypoints/base.py \
  packages/MMARL/mmarl/framework/core/runtime/entrypoints/render.py \
  packages/MMARL/tests/core/runtime/test_base_runner_bootstrap.py \
  packages/MMARL/tests/core/runtime/entrypoints/test_render_entrypoint.py
```

结果：

- 上述文件范围内均通过

---

## 6. 结论

本次已完成 render 生命周期迁移在 MMARL runtime 层的落地，实现了：

- 统一 render 执行骨架
- on/off 两核分治
- 返回协议统一（三元组）
- 入口点兼容旧结构
- 对应核心行为测试补齐并通过

