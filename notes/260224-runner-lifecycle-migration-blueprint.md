# Runner 生命周期迁移框架（编码启动版）

## 1. 文档定位

这份文档只描述目标迁移框架，不记录讨论过程，不区分“当前是否已统一”。  
目标是直接作为下一轮编码的设计输入。

本轮重点：并行收敛 Train / Evaluation / Render 三条执行骨架，并统一到同一套生命周期蓝图；不扩大到 Hook 总线与 train 协议冻结。

---

## 2. 术语与命名约定

- `execute()`：生命周期入口（`Bootstrap -> Execute -> Close`）。
- `execute_train()`：`train` 模式执行器。
- `evaluate(mode)`：`evaluation` 模式统一执行器（`standard/once/sync`）。
- `execute_render()`：`render` 模式执行器。
- `run()`：兼容层入口，语义等价于 `execute_train()`（沿用 HARL 习惯）。
- `eval/eval_once/eval_every_thread_sync`：评估兼容入口，内部统一路由到 `evaluate(mode)`。

Train 抽象层级约定：

- `OnPolicyRunnerBase` 与 `OffPolicyRunnerBase` 各自保留 `execute_train()` 主循环。
- `BaseRunner` 承载生命周期骨架、train 横切 helper，以及 eval/render 的通用执行骨架。
- 本轮不引入 callback registry / Hook 总线。

说明：HARL 语义中 `run()` 本质是训练主循环入口，因此迁移后应将其语义显式命名为 `execute_train()`。

---

## 3. 生命周期模型

## 3.1 Bootstrap

阶段目标：完成执行前准备，产出稳定运行上下文。

能力组：

- 日志与基础设施：logger、seed、device、proc title
- 运行资源：run/log/save 目录、配置快照、writer
- 执行对象：train/eval/render env、actor、算法组件（critic/buffer 等）

## 3.2 Execute

阶段目标：按照模式执行核心逻辑。

模式：

- `train`
- `evaluation`
- `render`

能力组：

- 执行器骨架：循环、调度、stop-condition、周期触发
- 模式分治：train 保留 on/off 主循环；eval/render 统一骨架 + 两个底层函数
- 扩展能力：logger、collector、metric 输出

## 3.3 Close

阶段目标：统一释放资源，保证退出路径确定。

能力组：

- 公共资源关闭
- 子类附加资源关闭

---

## 4. 目标类层次

```text
BaseRunner
├─ OnPolicyRunnerBase
│  ├─ OnPolicyMARunner
│  └─ OnPolicyHARunner
└─ OffPolicyRunnerBase
   ├─ OffPolicyMARunner
   └─ OffPolicyHARunner
```

职责边界：

- `BaseRunner`：生命周期骨架 + train 横切 helper + eval/render 通用执行骨架。
- `OnPolicyRunnerBase/OffPolicyRunnerBase`：各自 train 范式主循环与范式特有 step/stats 内核。
- `*MARunner/*HARunner`：最小算法差异点（单次更新逻辑）。

---

## 5. Train迁移方案

本节以 HARL 迁移前实现为基线，不以 MMARL 已重构版本作为“正确答案”：

- `git show 3cd23a8^:packages/HARL/harl/runners/on_policy_base_runner.py`
- `git show 3cd23a8^:packages/HARL/harl/runners/off_policy_base_runner.py`

### 5.1 原实现执行事实（先对齐语义）

训练触发与迭代单位：

- On-policy 的 `run()` 以 `episode` 为主迭代单位：
  - 先 `warmup()` 填充 rollout 起始帧；
  - 每个 episode 内执行 `episode_length` 次 `collect -> env.step -> insert`；
  - episode 末尾执行 `compute -> prep_training -> train -> after_update`。
- Off-policy 的 `run()` 以 `env step` 为主迭代单位：
  - 先 `warmup()` 用随机动作填充 replay buffer；
  - 每步 `get_actions -> env.step -> insert`；
  - 每到 `train_interval` 触发一次更新窗口，并执行 `update_num` 次 `train()`。

训练中“相同环节”：

- 线性学习率衰减（触发点不同，但动作语义相同）。
- 周期性 evaluation + best 判定 + save。
- save/restore 的入口语义。
- 核心 logger 调用链路（触发时机可抽，日志内容保持各自实现）。

训练中“必须分叉环节”：

- warmup 机制（rollout prime vs replay random fill）。
- 迭代单位（episode vs step）。
- 更新触发策略（每 episode 一次 vs 每 interval 多次）。

### 5.2 抽象边界决策（本轮冻结）

本轮采用“中等抽象”，边界如下：

- 不统一 on/off `execute_train()` 主循环。
- 只上提横切能力到 `BaseRunner` helper。
- MA/HA 子类仍仅负责 `_algo_update_once`（当前即 `train()` 差异点）。

统一与保留的边界清单：

| 类别 | 是否统一到 BaseRunner | 说明 |
|---|---|---|
| 迭代主循环 | 否 | on/off 语义差异大，强统一会引入复杂分支 |
| warmup | 否 | 两套 warmup 数据结构完全不同 |
| LR decay 动作 | 是 | actor/critic 衰减流程可封装为横切 helper |
| eval/save/best 判定 | 是 | 触发框架统一，分数来源由子类提供 |
| logger 内容 | 否 | 保留各 runner 现有日志语义与输出内容 |

### 5.3 Train 目标执行模板（总览）

对外接口保持兼容：

- `run()` 仍为兼容入口，转发 `execute_train()`。
- `execute_train()` 仍由 `OnPolicyRunnerBase` / `OffPolicyRunnerBase` 提供主循环。

`BaseRunner` 新增 train 横切 helper（供 on/off 显式调用）：

- `_train_apply_linear_lr_decay(progress, total)`
- `_train_maybe_eval_and_save(...)`
- `_train_update_best_and_save(eval_score)`

通用调用原则：

- Base helper 只负责“条件判断 + 共性动作”，不维护范式特有运行态。
- on/off 在原触发点调用 helper，不改变原有循环节奏。

### 5.4 On-policy 迁移方案（执行级）

`OnPolicyRunnerBase.execute_train()` 目标模板：

1. 训练前阶段：
   - `warmup()`
   - `episodes = num_env_steps // episode_length // n_rollout_threads`
   - `logger.init(episodes)`
2. episode 循环：
   - 若开启线性衰减，调用 `_train_apply_linear_lr_decay(episode, episodes)`。
   - `logger.episode_init(episode)`。
   - rollout 阶段：循环 `episode_length` 执行 `collect -> env.step -> insert` + `logger.per_step`。
   - update 阶段：`compute -> prep_training -> _algo_update_once`（即现有 `train()`）。
   - 日志阶段：保持现有 `episode_log` 时机与参数。
   - eval/save 阶段：调用 `_train_maybe_eval_and_save(...)`，on-policy 的 `eval_fn` 返回 `np.mean(logger.eval_episode_rewards)`。
   - `after_update()`。

兼容约束：

- `logger.eval_episode_rewards` 的取值路径与展平语义不变。
- `best_eval` 初始化阈值与比较方向不变（越大越好）。

### 5.5 Off-policy 迁移方案（执行级）

`OffPolicyRunnerBase.execute_train()` 目标模板：

1. 训练前阶段：
   - `warmup()` 返回初始 `obs/share_obs/available_actions`。
   - `steps = num_env_steps // n_rollout_threads`
   - `update_num = int(update_per_train * train_interval)`
2. step 循环：
   - 每步执行 `get_actions(add_random=True) -> env.step -> insert`。
   - 到达 `train_interval`：
     - 若开启线性衰减，调用 `_train_apply_linear_lr_decay(step, steps)`。
     - 循环 `update_num` 次 `_algo_update_once`（即现有 `train()`）。
   - 到达 `eval_interval`：
     - 调用 `_train_maybe_eval_and_save(...)`。
     - off-policy 的 `eval_fn` 使用 `eval(cur_step)` 并返回 `latest_eval_avg`。
   - 进度日志与 `progress.txt` 写入保持原有逻辑不迁移到 Base。

兼容约束：

- `cur_step` 计算公式保持不变：`warmup_steps + step * n_rollout_threads`。
- `latest_eval_avg` 仍是 best 判定唯一分数来源。

### 5.6 验收与回归检查点（Train）

必过检查项：

- 同配置同 seed 下，on/off 的训练总迭代次数不变。
- 线性衰减触发次数与触发位置不变。
- eval 触发频率、best 判定次数、save 次数不变。
- logger 关键回调触发顺序不变。
- checkpoint 路径与命名不变。

可接受变化：

- 仅限内部 helper 重组，不允许外部可观测行为变化。

---

## 6. Eval迁移方案

本节以 HARL 迁移前实现为基线，不以 MMARL 已重构版本作为“正确答案”：

- `git show 3cd23a8^:packages/HARL/harl/runners/on_policy_base_runner.py`
- `git show 3cd23a8^:packages/HARL/harl/runners/off_policy_base_runner.py`

### 6.1 原实现执行事实（先对齐语义）

训练中触发 evaluation：

- On-policy 在 `run()` 的 episode 循环里按 `eval_interval` 调用 `self.eval()`。
- Off-policy 在 `run()` 的 step 循环里按 `eval_interval` 调用 `self.eval(cur_step)`。
- 两者都在 eval 后做 best 判定并触发 `save()`，差异仅在“分数来源”：
  - On-policy：`np.mean(self.logger.eval_episode_rewards)`
  - Off-policy：`self.latest_eval_avg`

三种评估模式（on/off 均有）：

- `eval`（standard）
- `eval_once`（每线程首局）
- `eval_every_thread_sync`（按轮次同步）

### 6.2 on-policy evaluation 执行路径

1. 初始化：`eval_envs.reset()`，构建 `eval_rnn_states`、`eval_masks`、计数器。  
2. 单步：`actor.act(... deterministic=True)` -> `eval_envs.step(...)`。  
3. 每步回调：`logger.eval_per_step(eval_data)`（sync 模式带 `active_mask`）。  
4. done 聚合：`eval_dones_env = np.all(eval_dones, axis=1)`。  
5. done 后状态维护：RNN/mask 复位（这是 on-policy 特有关键语义）。  
6. 完成处理：推进 `eval_episode` / `thread_done_flags` / `round_done_flags` / `episode_counts`。  
7. 停止判定：按 `standard/once/sync` 各自条件停止。  
8. 结束回调：`logger.eval_log(...)`。

### 6.3 off-policy evaluation 执行路径

1. 初始化：`eval_envs.reset()`，准备 `one_episode_rewards`、`episode_lens`、环境特化统计容器。  
2. 单步：`get_actions(add_random=False)` -> `eval_envs.step(...)`。  
3. 每步回调：`eval_logger.eval_per_step(eval_data)`（once/sync 带 `active_mask`）。  
4. 每步统计：累计 reward、步长与环境特化指标（MW/SUMO/MAPDN/LLM 等）。  
5. done 聚合：`eval_dones_env = np.all(eval_dones, axis=1)`。  
6. 完成处理：推进 episode 计数与线程标志，提取 done 时统计。  
7. 停止判定：按 `standard/once/sync` 条件停止。  
8. 结束汇总：计算 `latest_eval_avg`、写 `progress.txt`、`writter.add_scalar`、`wandb.log`。

### 6.4 结构相似度结论

两条路径的“控制流骨架”高度同构，核心差异收敛为两类：

- Step 内核差异：  
  on-policy 使用 `actor.act + rnn/mask` 状态机；off-policy 使用 `get_actions(add_random=False)`。
- Stats 内核差异：  
  on-policy 主要依赖 logger 生命周期；off-policy 含大量环境特化统计与收尾输出。

因此不应强行统一 on/off 的训练范式，而应统一 evaluation 执行骨架。

### 6.5 抽象决策：通用总抽象 + 两个底层函数

对外接口保持兼容：

- `eval(step=0)`
- `eval_once(step=0)`
- `eval_every_thread_sync(step=0)`

内部统一路由到：

- `evaluate(mode: Literal["standard", "once", "sync"], step: int = 0)`

通用骨架（Base）：

```text
evaluate(mode, step):
  runtime = _eval_init_runtime(mode, step)
  _eval_on_start(mode, runtime, step)
  while True:
    step_data = _eval_step_kernel(mode, runtime)                      # 底层函数1
    done_env = _eval_compute_done_env(mode, runtime, step_data)
    state = _eval_stats_kernel(mode, runtime, step_data, done_env, phase="step")  # 底层函数2
    if state.should_stop:
      break
    _eval_on_loop_end(mode, runtime)
  return _eval_stats_kernel(mode, runtime, None, None, phase="finish")            # 底层函数2
```

两个底层函数职责冻结：

- `_eval_step_kernel(...)`：只做动作计算、环境步进、下一步状态推进（含 on-policy 的 rnn/mask 维护）。
- `_eval_stats_kernel(..., phase)`：负责 per-step 统计、done 处理、停止判定与最终汇总输出。

### 6.6 迁移边界与兼容约束

- 本轮只做 evaluation 语义重构，不改训练主循环范式（episode vs step）。
- 保留 off-policy 环境特化统计在 runner 的 stats kernel，不在本轮迁移到 metric 插件层。
- 保持三模式行为与旧实现一致：
  - `standard`：总 episode 达标停止
  - `once`：每线程首局完成停止
  - `sync`：每轮全线程完成后计数，按每线程目标 episode 停止
- 对外不引入破坏性 API 变更，调用方无需改动。

---

## 7. Render迁移方案

本节以 HARL 迁移前实现为基线，不以 MMARL 已重构版本作为“正确答案”：

- `git show 3cd23a8^:packages/HARL/harl/runners/on_policy_base_runner.py`
- `git show 3cd23a8^:packages/HARL/harl/runners/off_policy_base_runner.py`

### 7.1 原实现执行事实（先对齐语义）

render 入口与分发方式（on/off 一致）：

- 统一由 `render(render_mode="human")` 作为入口。
- 串并行自动分发条件一致：
  - `env_num > 1 and not manual_expand_dims` 时走并行；
  - 其他场景走串行。

串行路径共性：

- 外层按 `render_episodes` 循环。
- 每个 episode 的执行骨架一致：`reset -> step loop -> done stop -> outputs collect`。
- `manual_render` 与 `render_mode` 共同决定是否收集帧或仅实时渲染。
- `manual_delay` 维持每步 sleep 语义。

并行路径共性：

- 按 `env_num` 分批（batch）推进，每批复用 `_render_batch(...)`。
- 末批按剩余 episode 数截断输出。

on/off 差异收敛：

- Step 内核差异：
  - on-policy：`actor.act(... deterministic=True)` + `rnn_states/masks` 状态推进；
  - off-policy：`get_actions(add_random=False)` 无 RNN 状态机。
- 输出扩展差异：
  - on-policy 可附带 collector 扩展输出；
  - off-policy 输出以 frames/reward 为主。

### 7.2 on-policy render 执行路径

1. 初始化 runtime：`render_rgb_array/rewards_arr/manual_expand_dims`。
2. episode 开始：`env.reset()`，初始化 `eval_obs/eval_available_actions/eval_rnn_states/eval_masks`。
3. 单步执行：逐 agent `actor.act` -> `env.step` -> 累计 reward -> 可选 `env.render`。
4. done 判定：按 env done 结束当前 episode。
5. episode 结束：日志输出、collector 回调、写入 episode 输出。
6. 收尾：`_render_collect_outputs` 组装 `rgb/reward/extras`，并保留 SMAC replay 语义。

### 7.3 off-policy render 执行路径

1. 初始化 runtime：`render_rgb_array/reward_arr/manual_expand_dims`。
2. episode 开始：`env.reset()`，初始化 `eval_obs/eval_available_actions`。
3. 单步执行：`get_actions(add_random=False)` -> `env.step` -> 累计 reward -> 可选 `env.render`。
4. done 判定：按 env done 结束当前 episode。
5. episode 结束：输出 reward 日志并写入 episode 输出。
6. 收尾：`_render_collect_outputs` 组装 `rgb/reward`，并保留 SMAC replay 语义。

### 7.4 结构相似度结论

两条路径的控制流骨架高度同构，核心差异收敛为两类：

- Step 内核差异：`actor.act + rnn/mask` vs `get_actions(add_random=False)`。
- 输出扩展差异：on-policy 支持 collector extras，off-policy 默认轻量输出。

因此应统一 render 执行骨架，不强行统一 on/off 的动作内核。

### 7.5 抽象决策：通用执行骨架 + 两个底层函数

对外接口保持兼容：

- `render(render_mode="human")`
- `execute_render()`

内部统一骨架（Base）：

```text
render(render_mode):
  _render_log_start()
  if _render_use_parallel():
    return _render_parallel(render_mode)
  runtime = _render_init_runtime(render_mode)
  for episode_idx in range(render_episodes):
    _render_on_episode_start(runtime, episode_idx)
    step_idx = 0
    while True:
      step_idx += 1
      step_result = _render_step(runtime, episode_idx, step_idx, render_mode)   # 底层函数1
      if _render_should_stop_episode(runtime, episode_idx, step_idx, step_result):
        _render_on_episode_end(runtime, episode_idx, step_idx, step_result)
        break
  return _render_collect_outputs(runtime, render_mode)                           # 底层函数2
```

两个底层函数职责冻结：

- `_render_step(...)`：动作计算、环境步进、runtime 推进、可选渲染。
- `_render_collect_outputs(...)`：统一组装返回结构（frames/rewards/extras）与尾部环境收尾逻辑。

### 7.6 迁移边界与兼容约束

- 本轮只做 render 语义重构，不改 train/eval 主循环范式。
- 不冻结 collector 协议，只保留兼容调用点，避免扩大改动面。
- 保持以下行为与旧实现一致：
  - 串并行分发条件不变；
  - `manual_expand_dims` 分支语义不变；
  - `render_mode == "rgb_array"` 返回结构不变；
  - SMAC replay 保存触发不变。

### 7.7 验收与回归检查点（Render）

必过检查项：

- 同配置同 seed 下，render episode 数与停止时机不变。
- 串并行路径输出数量一致，末批裁剪逻辑正确。
- `manual_expand_dims` 下 obs/actions 维度与 reward 累积语义不变。
- `rgb_array` 模式的返回结构与字段顺序不变（允许日志文案变化）。
- SMAC replay 保存路径与触发条件不变。
- on-policy 启用 collector 时，`on_episode_start/on_step/on_episode_end` 触发次数不变。

可接受变化：

- 仅限内部 helper 重组，不允许外部可观测行为变化。

---

## 8. 生命周期调用树（目标形态）

```text
BaseRunner
├─ execute()                                                    [final]
│  ├─ _bootstrap()                                              [final]
│  │  ├─ _bootstrap_logger()                                    [default]
│  │  ├─ _bootstrap_seed_device()                               [default]
│  │  ├─ _bootstrap_dirs_and_snapshot()                         [default]
│  │  ├─ _bootstrap_process_title()                             [default]
│  │  ├─ _bootstrap_envs()                                      [default]
│  │  ├─ _bootstrap_actors()                                    [default]
│  │  ├─ _bootstrap_algo_components()                           [abstract]
│  │  └─ _bootstrap_extensions()                                [optional]
│  ├─ _execute_dispatch()                                       [final]
│  │  ├─ _resolve_execute_mode()                                [default]
│  │  ├─ execute_train()                                        [abstract: On/Off Base]
│  │  ├─ evaluate(mode)                                         [final]
│  │  │  ├─ _eval_init_runtime(mode, step)                      [abstract: On/Off Base]
│  │  │  ├─ _eval_step_kernel(mode, runtime)                    [abstract: On/Off Base]
│  │  │  ├─ _eval_compute_done_env(...)                         [default]
│  │  │  └─ _eval_stats_kernel(..., phase=step/finish)          [abstract: On/Off Base]
│  │  └─ execute_render()                                       [final]
│  │     ├─ _render_log_start()                                 [default]
│  │     ├─ _render_use_parallel()                              [default]
│  │     ├─ _render_parallel(render_mode)                       [default]
│  │     ├─ _render_init_runtime(render_mode)                   [abstract: On/Off Base]
│  │     ├─ _render_on_episode_start(runtime, episode_idx)      [optional]
│  │     ├─ _render_step(...)                                   [abstract: On/Off Base, kernel-1]
│  │     ├─ _render_should_stop_episode(...)                    [default]
│  │     ├─ _render_on_episode_end(...)                         [optional]
│  │     └─ _render_collect_outputs(...)                        [abstract: On/Off Base, kernel-2]
│  └─ close()                                                   [final]
│     ├─ _close_common_resources()                              [default]
│     └─ _close_additional_resources()                          [abstract]
├─ eval(step=0) / eval_once(step=0) / eval_every_thread_sync(step=0)   [compat -> evaluate(mode)]
├─ _train_apply_linear_lr_decay(progress, total)                [default helper]
├─ _train_maybe_eval_and_save(...)                              [default helper]
├─ _train_update_best_and_save(eval_score)                      [default helper]
├─ save()                                                       [final]
│  └─ _save_impl()                                              [abstract]
└─ restore()                                                    [final]
   └─ _restore_impl()                                           [abstract]
```

---

## 9. Hook 合同（函数作用与语义来源）

## 9.1 Bootstrap 合同

| Hook | 归属 | 必需 | 作用 | 语义来源 |
|---|---|---|---|---|
| `_bootstrap_logger` | Base | 否 | 初始化 logger（含 fallback） | HARL on/off `__init__` logger 初始化段 |
| `_bootstrap_seed_device` | Base | 否 | 初始化 seed 与 device | HARL on/off `__init__` seed/device 段 |
| `_bootstrap_dirs_and_snapshot` | Base | 否 | 初始化目录并保存配置快照 | HARL on/off `__init__` 中 `init_dir/save_config` |
| `_bootstrap_process_title` | Base | 否 | 设置进程标题 | HARL on/off `__init__` 中 `setproctitle` |
| `_bootstrap_envs` | Base | 否 | 创建 train/eval/render 环境 | HARL on/off `__init__` 中 env 构建 |
| `_bootstrap_actors` | Base | 否 | 构建 actor 与 share-param 校验 | HARL on/off `__init__` actor 构建 |
| `_bootstrap_algo_components` | On/Off Base | 是 | 构建 critic/buffer/value_norm 等算法组件 | HARL on/off `__init__` 算法组件段 |
| `_bootstrap_extensions` | On/Off Base | 否 | 注入扩展资源（logger/collector/file） | HARL 扩展性资源初始化段 |

## 9.2 Train 公共横切合同（BaseRunner）

| Hook/Helper | 必需 | 作用 | 说明 |
|---|---|---|---|
| `_train_apply_linear_lr_decay(progress, total)` | 否 | 统一执行 actor/critic 的线性学习率衰减 | 由 On/Off 主循环在各自触发点显式调用 |
| `_train_maybe_eval_and_save(...)` | 否 | 统一处理 eval 触发、save 触发、best 判定入口 | 支持注入范式特有 `eval_fn` 与 `pre_eval_fn` |
| `_train_update_best_and_save(eval_score)` | 否 | 统一 best 逻辑（reward 越大越好）并执行保存 | 默认维护 `self.best_eval` |

设计约束：

- 只统一横切能力，不持有 on/off 迭代状态。
- 不引入动态注册 Hook 总线，全部走显式调用。

## 9.3 Train 合同（OnPolicyRunnerBase）

| 环节 | 必需 | 作用 | 与 Base 协作 |
|---|---|---|---|
| `warmup` | 是 | reset 并写入 rollout 起始帧 | 无 |
| episode 主循环 | 是 | 以 episode 为迭代单位驱动训练 | 保持 on-policy 语义不变 |
| rollout step 循环 | 是 | `collect -> env.step -> insert` | 无 |
| `compute` + `prep_training` | 是 | returns/advantages 与模式切换 | 无 |
| `_algo_update_once`（MA/HA 通过 `train()` 实现） | 是 | 单次参数更新 | 差异点保持在子类 |
| `maybe_log` | 否 | 周期日志输出 | 日志内容不迁移到 Base |
| `maybe_eval_and_save` | 否 | 周期评估、best/save | 通过 Base helper 统一判定流程 |
| `after_update` | 是 | buffer 对齐 | 无 |

## 9.4 Train 合同（OffPolicyRunnerBase）

| 环节 | 必需 | 作用 | 与 Base 协作 |
|---|---|---|---|
| `warmup` | 是 | 随机动作填充 replay buffer | 无 |
| step 主循环 | 是 | 以 env step 为迭代单位驱动训练 | 保持 off-policy 语义不变 |
| `env_step + insert` | 是 | 采样动作、环境交互、写入 replay | 无 |
| `train_interval/update_num` | 是 | 触发参数更新批次 | 无 |
| `_algo_update_once`（MA/HA 通过 `train()` 实现） | 是 | 单次参数更新 | 差异点保持在子类 |
| `maybe_lr_decay` | 否 | 周期学习率衰减 | 通过 Base helper 统一衰减动作 |
| `maybe_eval_and_save` | 否 | 周期评估、best/save | 通过 Base helper 统一判定流程 |
| `maybe_log_progress` | 否 | 进度日志与文件输出 | 日志内容不迁移到 Base |

## 9.5 Eval 合同

| Hook | 归属 | 必需 | 作用 | 语义来源 |
|---|---|---|---|---|
| `evaluate(mode)` | Base | 否 | eval 执行器骨架（standard/once/sync） | HARL 三套 eval 循环 |
| `eval/eval_once/eval_every_thread_sync` | Base | 否 | 评估兼容入口，内部路由 `evaluate(mode)` | HARL 原接口兼容 |
| `_eval_init_runtime` | On/Off Base | 是 | 初始化 eval runtime | HARL eval 开头 reset + state init |
| `_eval_on_start` | On/Off Base | 否 | eval 开始回调 | HARL eval init/logger 回调 |
| `_eval_step_kernel` | On/Off Base | 是 | eval 单步内核：动作计算、环境步进、runtime 推进 | HARL eval while-loop 单步 |
| `_eval_compute_done_env` | Base | 否 | 计算 env 级 done（默认 `np.all(eval_dones, axis=1)`） | HARL eval done 聚合 |
| `_eval_stats_kernel(..., phase)` | On/Off Base | 是 | 统计内核：per-step 统计、done 处理、停止判定、最终汇总 | HARL eval done/finish 逻辑 |
| `_eval_on_loop_end` | On/Off Base | 否 | 每轮循环尾部回调（如 sync 轮次复位） | sync 模式轮次管理 |
| `_eval_on_finish` | On/Off Base | 否 | 评估结束回调（需要时补充尾部副作用） | HARL eval 尾部收尾 |

两核职责边界（冻结）：

- `_eval_step_kernel` 只负责“动作与环境交互 + 运行态推进”。
- `_eval_stats_kernel` 负责“统计 + done 推进 + stop 判定 + finish 汇总”。
- on-policy 的 rnn/mask 复位、off-policy 的环境特化统计均归入对应 kernel 内部，不再拆分成更多基类 Hook。

## 9.6 Render 合同

| Hook | 归属 | 必需 | 作用 | 语义来源 |
|---|---|---|---|---|
| `execute_render` | Base | 否 | render 执行器骨架（串并行分发） | HARL render 外层框架 |
| `_render_init_runtime` | On/Off Base | 是 | 初始化 render runtime | HARL render reset+state init |
| `_render_step` | On/Off Base | 是 | render 单步内核：动作计算、环境步进、可选渲染、runtime 推进 | HARL render while-loop 单步 |
| `_render_should_stop_episode` | Base | 否 | episode 停止判定（默认按 done 聚合） | HARL render done 停止语义 |
| `_render_on_episode_start` | On/Off Base | 否 | episode 开始回调 | HARL/on-policy collector 语义 |
| `_render_on_episode_end` | On/Off Base | 否 | episode 结束回调 | HARL render episode 生命周期 |
| `_render_collect_outputs` | On/Off Base | 是 | 输出汇总内核：统一组装 frames/rewards/extras 与收尾逻辑 | HARL render 返回值组装 |

两核职责边界（冻结）：

- `_render_step` 负责单步推进，不承担跨 episode 汇总。
- `_render_collect_outputs` 负责最终输出结构和尾部收尾，不干预单步动作逻辑。

## 9.7 Close / Save / Restore 合同

| Hook | 归属 | 必需 | 作用 | 语义来源 |
|---|---|---|---|---|
| `_close_common_resources` | Base | 否 | 关闭 env/eval_env/writer 等公共资源 | HARL on/off close 公共部分 |
| `_close_additional_resources` | On/Off Base | 是 | 关闭子类私有资源 | HARL on/off close 私有部分 |
| `_save_impl` | On/Off Base | 是 | 保存策略实现 | HARL on/off save |
| `_restore_impl` | On/Off Base | 是 | 恢复策略实现 | HARL on/off restore |

---

## 10. 数据协议策略（本轮）

- 本轮不冻结 `TrainRuntime` / `TrainStepResult` / `TrainUpdateResult`。
- train 相关上下文先维持现状（成员变量 + 显式参数传递），优先保证行为兼容。
- eval/render 采用“两核职责冻结”，但不新增统一的数据类协议。
- 后续若要统一 train iterate 或拆分 eval/render stats 协议对象，再单独立项。

---

## 11. 迁移实施计划（最终顺序）

[ ] 建立整体的架构：Bootstrap, Execute, Close。
[ ] 迁移 Bootstrap 部分，fill 到 `underline` 函数里去。
[ ] 迁移 Train 部分。
[ ] 引入 train 的对拍测试和单元测试。
[ ] 迁移 eval 部分。
[ ] 增加 eval 的对拍测试和单元测试。
[ ] 迁移 render 部分的代码。
[ ] 增加 render 的对拍测试和单元测试。

---

## 12. 后续执行

本节记录下一步执行方向，仅聚焦一个目标：让 off-policy 完整对接 logger 机制，并以 on-policy 现有 logger 语义作为评估真值来源。

### 12.1 执行目标

- 不迁移 off-policy 到 on-policy 结构，不统一两套 train 主循环。
- 统一评估结果来源：best 判定以 logger 产出的评估值为准。
- off-policy runner 从“手工聚合最终评估值”降级为“流程调度者”。

### 12.2 执行范围

- 保留 `eval / eval_once / eval_every_thread_sync` 三模式控制流与停止条件。
- off-policy 继续调用 logger 生命周期：`eval_init -> eval_per_step -> eval_thread_done -> eval_log`。
- 在评估结束后，以 logger 聚合结果回填 `latest_eval_avg`（兼容字段），并用于现有 best/save 路径。

### 12.3 行为约束

- `progress.txt`、TensorBoard、W&B 的关键字段与触发时机保持不变。
- checkpoint 命名和保存时机保持不变。
- 对外接口和命令行行为保持不变。

### 12.4 验收标准

- 同配置同 seed 下，off-policy 的 eval 触发次数与 best/save 次数与现状一致（或仅出现可解释的分数口径修正）。
- 每次 eval 后满足：`latest_eval_avg` 与 logger 评估均值一致。
- 三种 eval 模式均能走通完整 logger 回调链路。
