# MultiWalker 双 LLM 策略切换集成记录（260713）

> 写作时间：2026-07-13
> 目的：记录本轮在 MultiWalker 三人故障场景中，把“角色分配 LLM + 策略切换 LLM”接入运行链路、补齐日志落盘、调整场景参数与对比实验的过程与当前结论。

---

## 1. 本轮目标

这轮工作的核心不是再训练新模型，而是先把一条完整的运行时链路打通：

1. 用角色分配 LLM 读取 MultiWalker 当前状态，给 3 个 walker 分配角色。
2. 再用策略切换接口，根据角色、拓扑、地形、支撑关系和环境说明，输出当前建议使用的策略 stage。
3. 任务控制器决定是否真正切换 actor。
4. compare / rollout 两条运行链路复用同一套逻辑。
5. 所有 LLM 调用内容和切换痕迹可以落盘，方便回看。

这里特别强调一条边界：

- 策略切换 LLM 只负责输出“建议切到哪个模型”。
- 真正是否切换，仍由任务控制器和脚本执行逻辑决定。

---

## 2. 当前形成的整体链路

### 2.1 运行时顺序

当前 MultiWalker 的运行时流程是：

```text
obs / env state
  ↓
角色分配 LLM
  ↓ 输出每个 walker 的角色
roles
  ↓
策略切换 LLM（stage selector）
  ↓ 输出 target_stage
任务控制器 StageController
  ↓
confirmed_stage
  ↓
实际 actor / policy 切换
```

### 2.2 两路 LLM 的职责划分

#### A. 角色分配 LLM

职责：
- 输入当前环境状态、walker 拓扑、包裹支撑关系、地形信息等
- 输出每个 walker 的角色

当前 MultiWalker 使用的是三分类：
- `问题节点`
- `支撑节点`
- `常规节点`

说明：
- 之前四分类（源头/风险/恢复/稳定）的 prompt 没删，已经在 mw manager 中以注释方式保留。
- 当前只是 MultiWalker 路径切到三分类，方便先把 stage-switch 的闭环跑通。

#### B. 策略切换 LLM

职责：
- 读取角色分配结果
- 再结合环境说明、地形、walker 拓扑、包裹支撑关系
- 输出 `target_stage`

当前 stage 仍是三选一：
- `baseline`
- `single`
- `double`

说明：
- 这里已经做成了独立模块，不再把长 prompt 全塞在脚本里。
- compare / rollout 都通过 import 复用这一套 stage selector。

#### C. 任务控制器

职责：
- 接收 `target_stage`
- 决定 `confirmed_stage`
- 最后控制实际 actor 是否切换

当前用户要求下，已经把最小保持步数和连续命中确认都去掉：
- `stage_confirmations = 1`
- `min_stage_hold_steps = 0`

也就是：
- 只要 selector 输出变了，控制器就可以立即确认并执行。

---

## 3. 这轮主要代码整理

### 3.1 策略切换 LLM 从脚本中抽离

这次最重要的一步，是把 stage-switch 的 LLM 接口从脚本里抽出来，做成了和角色分配 LLM 类似的可复用模块。

核心位置：
- `packages/HARL/harl/envs/pettingzoo_mw_llm/stage/manager.py`
- `packages/HARL/harl/envs/pettingzoo_mw_llm/stage/__init__.py`

结果：
- `scripts/mw/mw_llm_stage_switched_rollout.py` 不再自己维护一大坨 stage prompt 逻辑。
- `scripts/mw/mw_llm_stage_switched_compare.py` 可以直接 import 复用。
- 后续要扩到别的环境时，也更容易照着角色分配的模式迁移。

### 3.2 策略切换 prompt 的信息组成

当前 stage-switch prompt 不是只看角色标签，而是有一整套结构化上下文。主要包含：

- 环境说明
- 地形摘要
- walker 拓扑结构
- 包裹支撑关系
- 角色分配结果
- 当前 stage（用于给出下一步建议）

这里的设计思路是：
- 角色信息只是一个压缩摘要
- 真正决定该切 `baseline / single / double`，还要看地形、支撑关系、物理位置和结构关系

另外，stage-switch prompt 已经按用户要求改得更像“规范化评审 prompt”，不是简单启发式描述。

### 3.3 trigger 机制的处理

本轮中间做过一版额外 trigger：
- `abs(package.angle) >= 0.1 rad`
- 或 walker 基本脱离 package 支撑
- 用于在固定周期之外补调一次 LLM

模块位置：
- `packages/HARL/harl/envs/pettingzoo_mw_llm/trigger/manager.py`
- `packages/HARL/harl/envs/pettingzoo_mw_llm/trigger/__init__.py`

但当前结论是：
- trigger 暂时保留代码
- 默认关闭
- 当前默认运行模式还是固定时机调用

即：
- `llm_trigger_mode = off`

---

## 4. LLM 调用时机的演化

### 4.1 早期问题

一开始固定按整百步调用，比如 `100, 200, 300, ...`。

后来用户发现一个关键问题：
- 环境会在 `500` 步左右注入较强故障
- 如果 LLM 也恰好在 `500` 这个整数点看，可能看不到故障已经产生后的真实后果
- 下一次再看已经到 `600`，中间可能已经崩了

### 4.2 当前固定调用时机

后来改成了：
- `llm_frequency = 100`
- `llm_step_offset = 20`

因此固定调用点变成：
- `120, 220, 320, 420, 520, 620, 720, ...`

对应代码侧逻辑可以理解为：
- 从 `frequency + offset` 开始
- 后续按 `frequency` 周期继续调用

这样至少能让 `520` 更靠近 `500` 注入故障后的真实状态，`720` 更靠近恢复期后的真实状态。

---

## 5. 日志与结果落盘

### 5.1 角色 / 策略 LLM 的输出落盘

现在这两路 LLM 的主要日志都可以落到结果目录里。

默认结果目录遵循现有新架构路径：
- `sources/new_arch/results/YYMMDD/...`

compare 场景下常见输出包括：
- `summary.json`
- `summary.md`
- `episode_metrics.csv`
- `stage_switch_llm.jsonl`
- `llm_traces/episode_XX_step_YYYY.json`

### 5.2 两类日志的区别

#### `stage_switch_llm.jsonl`

用途：
- 记录 stage-switch LLM 的逐次调用信息
- 适合串行回看一个 episode 的策略建议过程

#### `llm_traces/*.json`

用途：
- 每次触发时单独落一个 json
- 适合精细对照某个 step 的角色输出、触发原因、selector 输入输出

### 5.3 终端打印策略

为了避免终端过慢和输出过多：
- 大段 prompt / response 的直接打印已经关闭
- 但结果目录路径提示保留

也就是说：
- 终端保留关键路径
- 详细 LLM 内容尽量看落盘文件

---

## 6. compare 的三组含义

当前 three-way compare 比较三组：

1. `baseline`
   - 从头到尾只用保守策略 / baseline 模型

2. `stage_switched`
   - 人工时间窗切换
   - 不是 LLM
   - 直接按预设阶段切 `baseline -> single -> double -> single -> baseline`

3. `llm_stage_switched`
   - 角色分配 LLM + 策略切换 LLM
   - 由 selector 输出 target_stage，再由控制器执行切换

说明：
- 这里的 `stage_switched` 是人工规则时间窗，不是 heuristic 角色聚合。
- 中间做过 heuristic selector 过渡版本，但后来已经删除，只保留 `llm` 这一路。

---

## 7. 当前场景参数的演化与结论

### 7.1 这轮实验里出现过的几版关键参数

#### 版本 A：粗糙度 1.5，次故障恢复 650
- `terrain_roughness = 1.5`
- `secondary_end = 650`
- `secondary_reduction = 0.5`

问题：
- `650` 卡在 `620` 和 `720` 两个 LLM 观察点之间
- 对 LLM 不友好
- 容易出现恢复点被错过的情况

#### 版本 B：粗糙度 2.0，次故障恢复 700
- `terrain_roughness = 2.0`
- `secondary_end = 700`
- `secondary_reduction = 0.5`

问题：
- 整体场景变得更难
- 不只是 LLM，人工切换和 baseline 也都一起掉了
- 对比结果说明这版更像“整体 hard case”，不适合先验证 LLM 是否有切换收益

#### 当前默认版：粗糙度 1.6，次故障恢复 700，次故障强度 0.45
- `terrain_roughness = 1.6`
- `secondary_end = 700`
- `secondary_reduction = 0.45`

这版的设计意图是：
- 比 1.5 稍难一些，但不要难到像 2.0 那样一崩到底
- 恢复点和 LLM 观察点更对齐
- 双故障保持明显，但不要在下一次 LLM 调用前就把系统打死

### 7.2 为什么目前更推荐 1.6 / 700 / 0.45

核心判断是：

- 如果场景太难，人工切换和 LLM 一起掉，无法说明 LLM 本身有什么问题。
- 如果场景太容易，三组都差不多，也看不出切换价值。
- 对当前这条链路来说，更合适的是“中等难度、阶段边界清晰、故障窗口能被固定观察点捕获”的场景。

因此当前建议优先用：
- `terrain_roughness = 1.6`
- `primary_start = 250`
- `secondary_start = 500`
- `secondary_end = 700`
- `primary_end = 800`
- `primary_reduction = 0.2`
- `secondary_reduction = 0.45`

---

## 8. 目前对 compare 结果的理解

### 8.1 260712/2344 这组

可理解为：
- 较温和场景
- 人工切换收益明显
- LLM 组有提升，但明显低于人工切换

这说明：
- LLM 并不是完全没用
- 但当前 prompt + 时机 + 场景匹配还不够好

### 8.2 260713 这组

可理解为：
- 整体更难
- 三组都掉
- LLM 进一步吃亏

这说明：
- 这组更像压力测试，不适合拿来调 prompt
- 如果想先把 LLM 组做漂亮，不应优先用这种整体过硬的场景

### 8.3 一个重要经验

如果目标是先验证“LLM 能不能把 stage 切得比 baseline 好”，更适合的实验条件是：

- 固定 pair，而不是 `pair=random`
- 中等粗糙度，而不是太高
- 双故障时间窗足够长
- 恢复点不要卡在两个调用点之间

也就是说，要让 LLM 先赢一次，场景要偏“可解释、可观察、可反应”，而不是一上来就最难。

---

## 9. 当前默认运行建议

如果后面要继续 compare，当前更建议使用下面这组默认设定：

- `terrain_roughness = 1.6`
- `secondary_end = 700`
- `secondary_reduction = 0.45`
- `llm_frequency = 100`
- `llm_step_offset = 20`
- `llm_trigger_mode = off`

常用命令：

```bash
uv run python /root/2512-mmarl/sources/new_arch/runs/260705/mw_llm_stage_switched_compare/config.py --seed 7
```

如果想显式写出关键参数，也可以：

```bash
uv run python /root/2512-mmarl/sources/new_arch/runs/260705/mw_llm_stage_switched_compare/config.py \
  --seed 7 \
  --secondary-end 700 \
  --secondary-reduction 0.45 \
  --llm-frequency 100 \
  --llm-step-offset 20 \
  --llm-trigger-mode off
```

---

## 10. 下一步更值得做什么

从当前状态看，后续最值得继续推进的不是再加复杂规则，而是按下面顺序继续收敛：

1. 先固定一个 pair 做 compare
   - 降低随机性
   - 让角色和策略判断更稳定

2. 对照人工切换时间窗，检查 `520 / 620 / 720` 附近的 LLM 判断
   - 重点看双故障进入期和恢复期是否对齐

3. 再微调 stage-switch prompt
   - 不是简单改文风
   - 而是更明确地要求 LLM 利用支撑关系、拓扑和角色组合来判断 stage

4. 等 LLM 在固定 pair 上能稳定赢 baseline，再回到 `pair=random`
   - 否则太早上 random，只会把随机性和 prompt 问题混在一起

---

## 11. 本轮阶段性结论

这轮已经完成了三件实质性工作：

1. MultiWalker 的“角色分配 LLM -> 策略切换 LLM -> 控制器执行”链路已经打通。
2. compare / rollout 两条运行链路已经复用同一套 stage-switch 接口与日志落盘机制。
3. 已经摸到一个更适合继续调试 LLM 的默认场景：
   - `terrain_roughness = 1.6`
   - `secondary_end = 700`
   - `secondary_reduction = 0.45`

当前还没有完成的不是“代码能不能跑”，而是：
- 怎样让 LLM 的判断在恢复期和重故障阶段更接近人工切换
- 怎样在不引入太多规则补丁的情况下，让 prompt 本身更稳定地产生正确的 stage 建议

这件事接下来更像是“场景设计 + prompt 设计 + 对比分析”的问题，而不再是纯集成问题。
