# MAPDN 策略分配 LLM 设计草案（260719）

## 1. 目的

这份文档记录 `MAPDN` 环境接入“角色分配 LLM + 策略分配 LLM”时，当前准备先对齐 `MultiWalker` / `SUMO` 的哪一层接口，以及哪些字段现在还是占位。

这次不打通完整 rollout，只先完成两件事：

1. 为 `mapdn_llm` 增加和 `sumo_llm` / `pettingzoo_mw_llm` 一致的 `stage selector` 模块骨架。
2. 为 `MapdnLLMEnv` 增加 `confirmed_stage / target_stage / set_stage_selector()` 等预留接口，方便后续 rollout / compare 脚本直接接线。

---

## 2. 参考对象

本次直接参考两套已经打通的实现：

1. `MultiWalker`
   - `packages/HARL/harl/envs/pettingzoo_mw_llm/stage/manager.py`
   - `scripts/mw/mw_llm_stage_switched_rollout.py`
   - `scripts/mw/mw_llm_stage_switched_compare.py`
2. `SUMO`
   - `packages/HARL/harl/envs/sumo_llm/stage/manager.py`
   - `scripts/sumo/sumo_llm_stage_switched_rollout.py`
   - `scripts/sumo/sumo_llm_stage_switched_compare.py`

两者共同模式一致：

```text
obs / env state
  ↓
角色分配 LLM
  ↓ roles
策略分配 LLM（stage selector）
  ↓ target_stage
StageController
  ↓ confirmed_stage
实际 actor / policy 切换
```

---

## 3. MAPDN 当前边界

截至 2026-07-19，`MAPDN` 现状是：

1. 三个工况和对应模型已经有了。
2. `mapdn_llm` 角色分配已经有了。
3. 但 `stage selector`、`StageController`、`llm_stage_switched rollout/compare` 还没有。

当前代码里，`MapdnLLMEnv` 仍是“角色结果只存不用”：

- `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_env.py`
- `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_manager.py`

因此，这一轮先做“接口对齐”，不做真实策略切换。

---

## 4. 这次补的接口

### 4.1 env 侧预留接口

在 `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_env.py` 中，先补齐和 `SUMO` 一致的接口：

- `confirmed_stage`
- `target_stage`
- `stage_selector`
- `last_stage_selector_output`
- `set_stage_selector()`
- `set_confirmed_stage()`
- `set_target_stage()`

同时把以下信息写入每步 `info`：

- `llm_confirmed_stage`
- `llm_target_stage`

### 4.2 stage prompt 的补充上下文接口

本次另外预留：

- `set_stage_prompt_context()`
- `get_stage_prompt_context()`

当前先放四个字段：

- `scenario`
- `disturbance_summary`
- `current_case_label`
- `checkpoint_mapping_note`

这些字段现在允许为空字符串。

---

## 5. stage selector 骨架

新建目录：

- `packages/HARL/harl/envs/mapdn_llm/stage/__init__.py`
- `packages/HARL/harl/envs/mapdn_llm/stage/manager.py`

整体结构与 `SUMO/MultiWalker` 保持一致：

1. `StageSelectorOutput`
2. `BaseStageSelector`
3. `LLMStageSelector`
4. `build_mapdn_stage_selector()`
5. `build_stage_switch_prompt()`

当前这版 prompt 已经能组织出以下信息：

1. 当前 `roles`
2. 当前 `confirmed_stage`
3. 全局电压摘要
   - `min_vm_pu`
   - `max_vm_pu`
   - `mean_vm_pu`
   - 上下越限数量
4. 每个节点的当前摘要
   - `bus_id`
   - `vm_pu`
   - `deviation`
   - `res_sgen.p_mw`
   - `res_sgen.q_mvar`
   - `raw_obs`

---

## 6. 哪些字段现在还是占位

为了不阻塞接口成型，这一版故意保留了几类空字段：

### 6.1 邻域/拓扑信息

目前每个 agent block 里先留：

- `neighbor_summary`

### 6.2 控制动作摘要

目前每个 agent block 里先留：

- `control_hint`

### 6.3 工况语义说明

目前 context section 里先留：

- `disturbance_summary`
- `current_case_label`
- `checkpoint_mapping_note`

后面 rollout / compare 脚本可以把这些内容补进来，例如：

- `normal`
- `load_rise`
- `agent5_outage_load_rise`
- `baseline -> normal checkpoint`
- `single -> load_rise checkpoint`
- `double -> outage+load_rise checkpoint`

---

## 7. 关于 stage 标签的约定

当前 `stage_switch` 的通用解析器在 `packages/HARL/harl/common/llm_role/stage_switch.py`，只接受三种标签：

- `baseline`
- `single`
- `double`

因此 `MAPDN` 这轮也先沿用这三个统一标签，不另起新名字。

在 `MAPDN` 中，建议后续按“语义映射”来解释：

- `baseline`：正常工况模型
- `single`：中等单类扰动模型，例如 `load_rise`
- `double`：更复杂或更重的复合扰动模型，例如 `outage + load_rise`

---

## 8. 后续最自然的下一步

1. 写 `scripts/mapdn/mapdn_llm_stage_switched_rollout.py`
2. 写 `scripts/mapdn/mapdn_llm_stage_switched_compare.py`
3. 把三套 checkpoint 映射正式接入
4. 再补强 stage prompt 的拓扑字段

---

## 9. 当前结论

这次的目标不是把 `MAPDN` 策略分配 LLM 立即跑起来，而是先把下面这条边界线建立清楚：

- 角色分配 LLM 负责 `roles`
- 策略分配 LLM 负责 `target_stage`
- env 负责保存 `confirmed_stage / target_stage`
- 真正切 actor 的逻辑，后续放到 rollout / compare 控制器里

---

## 10. 2026-07-19 实现落地记录

这一天已经把 `MAPDN` 的 `role LLM + stage LLM + 三阶段策略切换 rollout` 跑通到“可执行”状态，且明确改成了**真实 MMARL 工况链路**，不再使用之前错误的 `mapdn_llm HARL env` 壳子。

### 10.1 这次实际改了哪些文件

#### 主要 rollout 脚本

- `scripts/mapdn/mapdn_llm_stage_switched_rollout.py`

职责：

- 构造真实 `MAPDN` 组合工况 rollout
- 加载三套 checkpoint actor：`baseline / single / double`
- 在固定步 `60,100,140,180,220` 调用角色 LLM
- 角色结果进入 stage selector LLM，输出 `target_stage`
- 外层 controller 决定是否真正切当前 actor

#### 已有的 stage selector / role manager 接口（这次直接复用）

- `packages/HARL/harl/envs/mapdn_llm/stage/manager.py`
- `packages/HARL/harl/envs/mapdn_llm/stage/__init__.py`
- `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_manager.py`
- `packages/HARL/harl/envs/mapdn_llm/mapdn_llm_env.py`

其中：

- `stage/manager.py` 提供 `build_mapdn_stage_selector(...)`
- `mapdn_llm_manager.py` 提供角色 LLM 批量调用
- `mapdn_llm_env.py` 里预留的 `confirmed_stage / target_stage / stage_prompt_context` 接口，这次没有直接跑这个 env，但它定义了后续对齐的接口形状

### 10.2 真实工况是怎么接进去的

这次 rollout 没有手搓新的扰动逻辑，而是复用已有 run 配置里的真实 playbook 参数，再只改窗口：

- 第一阶段 `baseline`：`[0, 40)`
  - 语义来源：`sources/new_arch/runs/260715/mapdn_case33_natural/config.py`
  - 实际行为：无扰动

- 第二阶段 `single`：`[40, 140)`
  - 语义来源：`sources/new_arch/runs/260716/mapdn_case33_load_rise/config.py`
  - 实际复用：`load_add_case33_mild`
  - 调整：把原窗口平移到 `40 -> 140`

- 第三阶段 `double`：`[140, 240)`
  - 语义来源：`sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py`
  - 实际复用：
    - `load_add_case33_mild`
    - `agent0_outage_case33`
    - `agent4_outage_case33`
  - 调整：把原窗口平移到 `140 -> 240`

实际运行入口使用的是：

- `MapdnTransientCurriculumEnv`
- `MapdnCurriculumEvalEntrypoint`

也就是先由 `RunConfig -> ExperimentConfig -> EvalEntrypoint._build_runner_with_checkpoint(...)` 构造出真实 `MMARL eval runner`，然后外层 rollout 只负责切 actor，不再自己造假环境。

### 10.3 这次确认下来的 checkpoint 映射

- `baseline`
  - `/root/2512-mmarl/mmarl_models/mapdn_baseline_raw/models`

- `single`
  - `/root/2512-mmarl/sources/new_arch/results/260716/1601/58-045-mapdn/train/result/models`

- `double`
  - `/root/2512-mmarl/sources/new_arch/results/260718/1708/14-733-mapdn/train/result/models`

### 10.4 这次确认下来的 rollout 时间设定

- case33 总步数：`240`
- 工况窗口：
  - `0-39`：第一工况，无扰动
  - `40-139`：第二工况
  - `140-239`：第三工况
- LLM 调用步：
  - `60,100,140,180,220`

### 10.5 当前可直接运行的命令

```bash
export OPENAI_API_KEY=你的key
uv run python scripts/mapdn/mapdn_llm_stage_switched_rollout.py \
  --episodes 1 \
  --algo mappo \
  --initial-stage baseline \
  --llm-fire-steps 60,100,140,180,220
```

这里的 `--algo mappo` 只是用于按 checkpoint 的真实训练算法去实例化 actor，本身不是“切换算法”，真正切的是三套 checkpoint 对应的 actor。

### 10.6 这次踩过并修掉的问题

这次主要不是工况配置错，而是“外层 actor 切换 rollout”这层手写适配，和 `MAPDN/MMARL` 运行时细节有几处不一致，已经逐个修掉：

1. 不该依赖 `runner.env_num`
   - `OnPolicyMARunner` 在这条 eval 路径上不稳定暴露这个字段
   - 后来改成从 `reset()` 返回的 `obs.shape[0]` 推断 batch/env 维度

2. 不该把 `available_actions` 当成离散动作环境那种固定二维/三维结构
   - `MAPDN` 是连续动作环境
   - 现在改成：如果 `available_actions` 不是标准 `[n_env, n_agent, ...]` 结构，就直接按 `None` 处理

3. 给真实 `MMARL` env 挂 `MapdnLLMManager` 时，parent adapter 不够像原 `MapdnLLMEnv`
   - `stage selector` 会访问 `parent_env.env.args`
   - 后来给 adapter 补了 `env=library_env` 和 `real_env=root_env`

### 10.7 现在这版 rollout 的边界

已经做到：

- 真实工况 env 运行
- 真实三阶段扰动窗口运行
- 三套 actor 可按 LLM 决策切换
- 角色 LLM 和策略 LLM 都接通

还没做的：

- `compare` 脚本
- 更系统的指标汇总
- stage prompt 里的拓扑/邻域增强字段
- 更稳的去抖控制（当前只有 `min_stage_hold_steps`）

### 10.8 后续最自然的下一步

1. 基于这版 rollout 补 `scripts/mapdn/mapdn_llm_stage_switched_compare.py`
2. 对齐 `multiwalker` / `sumo` 的 compare 输出结构
3. 补 episode 级和场景级 summary
4. 再决定是否把这条“真实 MMARL env + 外层 actor 切换”的模式抽成公共组件
