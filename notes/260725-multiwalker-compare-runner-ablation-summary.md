# MultiWalker Compare Runner 与消融实验整理

## 1. 背景

这轮工作主要围绕 `MultiWalker` 的 compare / LLM stage-switch 实验链路展开，目标是：

- 统一批量运行 `baseline / stage_switched / llm_stage_switched`
- 支持更多 baseline 与更多 LLM 模型
- 修复 LLM 日志落盘与解析问题
- 降低 LLM 调用成本
- 增加更适合当前实验的评估指标
- 支持角色模型 / 策略模型的消融实验

核心脚本是：

- `scripts/mw/mw_llm_stage_switched_compare_runner.py`
- `scripts/mw/mw_llm_stage_switched_compare.py`
- `scripts/mw/mw_llm_stage_switched_rollout.py`
- `packages/HARL/harl/envs/pettingzoo_mw_llm/llm/manager.py`
- `packages/HARL/harl/envs/pettingzoo_mw_llm/stage/manager.py`


## 2. Compare Runner 结构与当前语义

当前 `mw_llm_stage_switched_compare_runner.py` 的实验语义是：

- 纯 baseline：
  - `baseline_mappo`
  - `baseline_happo`
  - `baseline_hasac`
- 人工切换：
  - `stage_switched`
- LLM 切换：
  - `llm_stage_switched__{model}`

注意：

- `happo / hasac` 只作为“纯 baseline 方法”
- 它们**不参与** stage-switch 的策略池
- stage-switch 体系固定使用：
  - baseline policy = `mappo baseline`
  - single policy = single checkpoint
  - double policy = double checkpoint


## 3. 新增与修复

### 3.1 批量 runner

新增文件：

- `scripts/mw/mw_llm_stage_switched_compare_runner.py`

支持：

- 多个 baseline 变体一起跑
- 多个 LLM 模型一起跑
- 统一输出 `batch_summary.json/csv/md`


### 3.2 每模型独立落盘

之前 batch runner 存在环境变量污染问题，导致：

- 只有第一个模型目录下有 `llm_traces`
- 后续模型的 `stage_switch_llm.jsonl` / `llm_traces` 会串到前一个模型目录

现已修复：

- 每个 `llm_stage_switched__{model}` 都会独立写：
  - `stage_switch_llm.jsonl`
  - `llm_traces/`


### 3.3 stage-switch JSON 容错解析

之前某些模型返回“近似 JSON 但格式有小错误”时，整个 compare 会崩掉。

已修复：

- 优先按标准 JSON 解析
- 失败后扫描文本中的可解码 JSON 对象
- 再失败就用正则提取 `target_stage`

这样即使 `reasoning` 字段坏掉，只要 `target_stage` 还在，实验不会整轮挂掉。


### 3.4 `--terrain-roughness` 支持

已把地形粗糙度做成显式运行参数：

- `--terrain-roughness`

当前整条 compare 链路都可直接传入，不用再手改底层 `build_env_args()`。


### 3.5 `--run-baseline-only`

为快速复跑 baseline、校验指标，新增：

- `--run-baseline-only`

作用：

- 只跑 `baseline_mappo / baseline_happo / baseline_hasac`
- 跳过 `stage_switched`
- 跳过所有 `llm_stage_switched`


### 3.6 baseline 稳定性指标修复

之前 `stage_switched / llm_stage_switched` 的角度稳定统计是正常的，但 batch runner 里的纯 baseline 单独评测函数漏掉了稳定步数累计，导致：

- baseline 的 `A<...@X` 全是 0

现已修复：

- pure baseline 路径也会正确累计角度稳定步数


## 4. Prompt 相关调整

### 4.1 角色分配 prompt

做过最保守的一档瘦身：

- 删除 `raw_obs` 全量回显
- 保留环境、地形、拓扑、包裹、支撑关系、动态与规则说明
- `support_coverage` 文案统一成：
  - `0~1，1=完全覆盖，越低越接近脱出`


### 4.2 stage-switch prompt

做过的主要调整：

- 压缩规则说明文字
- 后续又继续做信息裁剪

当前已从最终拼接中注释掉：

1. `所有 walker 当前动态状态`
2. `Walker 与包裹的支撑关系`

保留的部分主要是：

- 任务说明
- 地形与拓扑布局
- 共享包裹基础信息
- roles 结果
- 工况判定规则
- JSON 输出约束

这样做的目的是测试：

- 第二个模型是否真的依赖这些更强的原始物理信息
- 以及角色信息本身到底提供了多少增量价值


## 5. LLM 双模型消融开关

当前 compare / rollout / runner 链路新增了两个消融开关。

### 5.1 关闭第一个模型：角色分配 LLM

参数：

- `--disable-role-llm`

行为：

- 不再调用角色分配 LLM
- 传给第二个模型的 `roles` 为空
- 在 stage prompt 里会写：
  - `没有获取，请根据已知情况判断工况`

这用来测试：

- 第二个模型只靠拓扑/环境信息能否自己判断 mode


### 5.2 关闭第二个模型：stage-switch LLM

参数：

- `--disable-stage-switch-llm`

行为：

- 保留角色分配 LLM
- 不再调用第二个 stage-switch LLM
- 改用人工规则：
  - `问题节点数 = 0` -> `baseline`
  - `问题节点数 = 1` -> `single`
  - `问题节点数 >= 2` -> `double`

这用来测试：

- 角色抽象本身是否足以支持策略切换


## 6. 评估指标调整

### 6.1 旧问题

最开始的想法是：

- 跑满 `1000` 步比例
- 最大杆角阈值比例

但在当前场景下问题较大：

- `1000` 步太苛刻，baseline 很容易大量为 0
- 全程最大角度太容易被“临死前那一下”污染


### 6.2 现有指标

现已加入：

- `Survival@500`
- `Survival@600`
- `Survival@700`
- `Survival@800`

含义：

- episode 跑到至少 `X` 步的比例

以及稳定性指标：

- `A<5@500`
- `A<5@600`
- `A<5@700`
- `A<5@800`


### 6.3 稳定性指标口径演化

经历过三版：

1. `8°` 条件稳定率
2. `6°` 条件稳定率
3. `5°` 无条件稳定率

当前最终采用的是：

- **`5°`**
- **无条件稳定率**

定义：

- 对所有 episode 统计
- 前 `X` 步里 `|package.angle| < 5°` 的步数占比
- 如果某个 episode 没活到 `X` 步，则后面的步按 `0` 计入
- 再对所有 episode 取平均

这比“条件稳定率”更有区分度，因为：

- 早死 episode 会被自然惩罚
- 不会只看“活下来的那些”


## 7. `baseline_mappo / single / double` 的来源

### 7.1 `baseline_mappo`

`baseline_mappo` 不是在当前四阶段故障 compare 环境里训出来的，而是：

- 在 `MWOriginalRewardEnv`
- 原版 MultiWalker reward
- 无故障、`scenario=raw`
- 3 walkers
- terrain length = 600

训练得到的正常 baseline MAPPO 模型

checkpoint：

- `sources/new_arch/results/260706/1734/33-644-pettingzoo_mw/train/result/models`

真实训练配置以 `train/result/config.json` 为准：

- algorithm: `mappo`
- hidden sizes: `[128, 128]`
- actor lr: `0.001`
- critic lr: `0.0005`
- num_env_steps: `20,000,000`
- seed: `1`
- CPU-only


### 7.2 `single`

`single` 是从 baseline 继续训练的单故障适应策略：

- checkpoint 源自 baseline
- 单故障固定窗口
- `terrain_roughness = 2.0`
- `episode_length = 1000`
- `num_env_steps = 20,000,000`
- actor lr 降为 `0.0001`

checkpoint：

- `sources/new_arch/results/260702/1944/49-166-pettingzoo_mw/train/result/models`


### 7.3 `double`

`double` 是从 single 继续训练的双故障适应策略：

- 随机 pair
- 错峰双故障
- `terrain_roughness = 2.0`
- `episode_length = 1000`
- `num_env_steps = 20,000,000`

checkpoint：

- `sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models`


## 8. LLM 相关真实实现口径

### 8.1 角色 reasoner 与 mode reasoner

当前比较实验里：

- 第一个模型 = 角色分配 LLM
- 第二个模型 = stage-switch / mode reasoner

默认情况下：

- 两者共用同一个模型名
- 但逻辑上是两次独立调用


### 8.2 采样参数

当前代码里：

- `temperature = 0.0`
- `top-p` 没有显式设置，使用 API 默认值

这意味着：

- 输出更偏 deterministic
- 更适合结构化实验比较


### 8.3 角色时态窗口

当前角色历史窗口：

- `K = 5`

来自：

- `packages/HARL/harl/envs/pettingzoo_mw_llm/llm/manager.py`

当前没有额外 role smoothing 机制。


### 8.4 stage hold / blending

当前实现里：

- `min_stage_hold_steps` 默认是 `0`
- `stage_confirmations` 默认是 `1`
- 没有 blending window

所以严格来说：

- `D_min = 0`
- `H_blend = 0`


## 9. 260725 新增可编辑运行配置

参考 `mapdn` 那套 dataclass 风格，新增：

- `sources/new_arch/runs/260725/mw_compare_moderate/config.py`

特点：

- 用 `CompareConfig` 集中维护参数
- 包装 `scripts/mw/mw_llm_stage_switched_compare_runner.py`
- 支持：
  - baseline variants
  - llm models
  - terrain roughness
  - primary / secondary reduction
  - LLM 调用频率
  - `disable_role_llm`
  - `disable_stage_switch_llm`

运行方式：

- `uv run python sources/new_arch/runs/260725/mw_compare_moderate/config.py`


## 10. 轻度 / 中度实验档位

当前 `MultiWalker compare` 链路里，已经明确使用过两档代表性扰动设置：

- `light`
  - `terrain_roughness = 1.2`
  - `primary_reduction = 0.10`
  - `secondary_reduction = 0.25`
- `medium`
  - `terrain_roughness = 1.6`
  - `primary_reduction = 0.15`
  - `secondary_reduction = 0.40`

这两档的用途可以简单理解为：

- `light`：更适合观察方法在较温和扰动下的上界表现，但稳定性指标更容易饱和
- `medium`：更适合作为主结果档位，通常比 `light` 更有区分度


## 11. 当前结果观察

下面只记录已经比较稳定、并且在讨论中被反复确认过的现象，不把所有旧结果逐项抄死。

### 11.1 `light` 档

在 `light` 档中，最初的 `A<8@X` 条件稳定率几乎饱和：

- 对 LLM 方法经常达到 `0.95 ~ 1.00`
- 对 baseline 方法在修复统计 bug 后也容易接近 `1.00`

这说明：

- `8°` 阈值太宽松
- 条件稳定率只统计“活到 X 步”的 episode，也会偏乐观

因此后续把稳定性指标改成了：

- `5°`
- 无条件稳定率


### 11.2 `medium` 档

`medium` 档通常比 `light` 更适合作为主实验设置，因为：

- `Survival@500/600/700/800` 不容易全部贴近 `0` 或 `1`
- 稳定性指标更容易拉开 baseline / stage_switched / llm_stage_switched 之间的差距

在此前的多轮结果对比中，整体趋势是：

- `stage_switched` 往往优于纯 baseline
- `llm_stage_switched` 整体接近 `stage_switched`，但不同模型差异明显
- 第二个模型（stage-switch / mode reasoner）的贡献通常比第一个模型（role reasoner）更明显


### 11.3 消融实验的定性结论

基于已经跑过的 ablation，当前可以记录的结论是：

- 去掉第二个模型（stage-switch LLM），性能通常会明显下降
- 去掉第一个模型（role LLM），性能变化相对较小

这说明在当前实现里：

- `mode reasoner` 是更关键的决策模块
- `role reasoner` 的边际贡献目前偏小

但更准确的解释是：

- 第二个 prompt 仍然能看到较多原始环境信息
- 即使没有 roles，它也能直接根据拓扑/包裹/支撑/动态信息恢复出大部分工况判断


## 12. 当前建议

基于目前消融现象：

- 关掉第二个模型，性能通常会明显下降
- 关掉第一个模型，性能下降不明显

这说明在现实现中：

- 第二个 `stage-switch / mode reasoner` 是更关键的部分
- 第一个 `role reasoner` 的边际贡献当前偏小

但这并不一定说明角色机制无效，更可能说明：

- 第二个 prompt 仍然能看到较多原始环境信息
- 它自己就能恢复出大部分工况判断

因此后续如果要进一步验证角色抽象的独立价值，可以继续做两类更严格消融：

1. 第二个模型只看 roles，不看原始拓扑 / 包裹 / 支撑信息
2. 第二个模型完全改为人工规则，只比较“有无角色模型”

