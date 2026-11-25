# MultiWalker 故障训练说明书（260704）

## 1. 目前几个关键模型

### 1.1 baseline
- 路径：`/root/2512-mmarl/mmarl_models/baseline_normal/models`
- 含义：最基础的正常平地 walking baseline，不带故障训练。
- 场景理解：
  - `scenario = raw`
  - 平地
  - 3 个 walker
  - 不加故障 playbook
  - 用来做后续恢复训练的起点基线

### 1.2 单故障模型（当前最重要的上游模型）
- 路径：`/root/2512-mmarl/sources/new_arch/results/260702/1944/49-166-pettingzoo_mw/train/result/models`
- 含义：随机单 walker 故障模型。
- 场景设置：
  - 3 个 walker
  - `scenario = raw`
  - 平地
  - 每个 episode 随机选 1 个 walker 出问题
  - 故障窗口：`200 -> 500`
  - 故障强度：`outage_reduction = 0.3`
  - 这里的 `0.3` 表示动作缩放成 `0.7 * action`
- 说明：
  - 后续很多双故障训练，都是从这个模型继续训，不是从头训。

### 1.2B switchchange 的保守策略（raw 正常场景）
- 路径：`/root/2512-mmarl/sources/new_arch/results/260706/1734/33-644-pettingzoo_mw/train/result/models`
- 对应 run：`sources/new_arch/runs/260116/mw_original_reward/mappo_baseline.py`
- 含义：在真正 raw 随机地形上训练出来的正常工况策略。
- 当前命名约定：
  - 这条以后不再叫 baseline
  - 在 switchchange / stage-switched 场景里，把它记成“保守策略”
- 场景设置：
  - 3 个 walker
  - `scenario = raw`
  - 真正 raw 随机地形
  - 不加故障 playbook
  - `original reward`
- 用途：
  - 用作 switchchange 场景里“无故障阶段”的正常策略
  - 用来和故障阶段策略（单故障 / 双故障）拼接切换

### 1.3 双故障模型（先前已训出的两版）

#### A. 随机双故障，无责任惩罚
- 路径：`/root/2512-mmarl/sources/new_arch/results/260703/1905/48-845-pettingzoo_mw/train/result/models`
- 场景设置：
  - 3 个 walker
  - `scenario = raw`
  - 平地
  - 每个 episode 随机选 2 个 walker 出问题
  - 故障窗口：`200 -> 500`
  - 故障强度：两个都 `0.3`
  - 无责任惩罚

#### B. 随机双故障，有责任惩罚
- 路径：`/root/2512-mmarl/sources/new_arch/results/260703/1906/25-459-pettingzoo_mw/train/result/models`
- 场景设置：
  - 与上面相同
  - 区别是额外加了责任惩罚
- 责任惩罚逻辑：
  - 如果某个 walker 的整个 hull 横向范围完全离开 package 的横向范围
  - 且连续超过 `10` 步
  - 则每步扣 `0.2`

### 1.4 最新三种双故障工况模型（260704）

#### A. 轻型双故障工况
- 路径：`/root/2512-mmarl/sources/new_arch/results/260704/1808/15-269-pettingzoo_mw/train/result/models`
- 来源 run：`random_pair_staggered_double_outage_light.py`
- 场景设置：
  - 随机选 2 个 walker
  - 但不是简单“同窗同强度”
  - 而是错峰异构：
    - 第一名故障 walker：`200 -> 500`, `0.2`
    - 第二名故障 walker：`260 -> 560`, `0.4`
  - pair 和轻/重顺序都随机

#### B. 中型双故障工况（旧版上游模型）
- 路径：`/root/2512-mmarl/sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models`
- 来源 run：`random_pair_staggered_double_outage_medium.py`
- 场景设置：
  - 随机选 2 个 walker
  - 错峰异构：
    - 第一名故障 walker：`200 -> 500`, `0.2`
    - 第二名故障 walker：`260 -> 560`, `0.5`
  - pair 和轻/重顺序都随机
- 备注：
  - 这是 260706 新续训版双故障模型的上游 checkpoint。
  - 讨论里发现 `0.5` 的重故障对单故障模型打击明显更大，所以这档一直作为核心 hard case。

#### B2. 中型双故障工况（当前主推荐模型）
- 路径：`/root/2512-mmarl/sources/new_arch/results/260706/1719/33-171-pettingzoo_mw/train/result/models`
- 来源 run：`sources/new_arch/runs/260706/mw_fault_train_baseline/medium_continue_forward_reward_05.py`
- 初始化 checkpoint：
  - `/root/2512-mmarl/sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models`
- 场景设置：
  - 随机选 2 个 walker
  - 错峰异构：
    - 第一名故障 walker：`200 -> 500`, `0.2`
    - 第二名故障 walker：`260 -> 560`, `0.5`
  - pair 和轻/重顺序都随机
- reward / 训练差异：
  - `forward_reward = 0.5`
  - `reward_mode = pettingzoo_original`
- 备注：
  - 这是目前默认替代旧 `260704 medium` 的双故障主模型。
  - 目前观察上，它比旧 medium 模型更适合拿来做后续双故障场景的默认 checkpoint。

#### C. 重型双故障工况
- 路径：`/root/2512-mmarl/sources/new_arch/results/260704/1809/02-197-pettingzoo_mw/train/result/models`
- 来源 run：`random_pair_staggered_double_outage_heavy.py`
- 场景设置：
  - 随机选 2 个 walker
  - 错峰异构：
    - 第一名故障 walker：`200 -> 500`, `0.3`
    - 第二名故障 walker：`260 -> 560`, `0.5`
  - pair 和轻/重顺序都随机

---

## 2. 这次新增 / 修改的核心逻辑

### 2.1 责任惩罚逻辑
文件：`packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/overrides/mw_continuous_env.py`

现在的责任惩罚定义：
- 不是看中心点
- 而是看 walker 的整个 hull 横向包围盒
- 只有当 walker 的整个 hull 横向范围完全离开 package 横向范围时，才算“脱责”
- 连续超过 `10` 步后开始惩罚
- 每步扣 `0.2`

### 2.2 fixed outage playbook 扩展
文件：`packages/MMARL_custom/mmarl_custom/customized_envs/multiwalker_transient_continuous/overrides/fixed_window_outage_playbook.py`

扩展内容：
- 支持单个固定窗口故障
- 支持随机单 / 双 walker 故障
- 支持 `outage_schedule`
  - 可以手工指定多个 walker 的不同窗口和不同强度
- 支持 `outage_schedule_candidates`
  - 每个 episode 从多个候选故障日程里随机抽 1 个
  - 现在 260704 的随机 pair 错峰异构训练就是靠这个做的

---

## 2.5 260702 关键结果目录补充

### 2.5.1 260702 单故障训练结果（高概率对应）
下面这 4 个结果是当时从 baseline / 既有模型继续训出来的单故障适应模型，按当时启动顺序，高概率对应如下：

- `sources/new_arch/results/260702/1942/38-420-pettingzoo_mw/train/result/models`
  - 高概率对应：`walker 0` 单故障
- `sources/new_arch/results/260702/1943/40-588-pettingzoo_mw/train/result/models`
  - 高概率对应：`walker 1` 单故障
- `sources/new_arch/results/260702/1944/20-032-pettingzoo_mw/train/result/models`
  - 高概率对应：`walker 2` 单故障
- `sources/new_arch/results/260702/1944/49-166-pettingzoo_mw/train/result/models`
  - 高概率对应：`random walker` 单故障

说明：
- 这里说“高概率对应”，是因为结果目录快照里没有完整保留当时的 Hydra 覆盖参数。
- 但按当时下发命令和启动时间，这个对应关系基本就是现在默认采用的记录方式。
- 后续双故障训练里，最常用的上游单故障模型就是最后这个：
  - `260702/1944/49-166`

### 2.5.2 260702 的场景定义
260702 这一批单故障模型，核心场景理解是：
- 平地 `raw`
- 3 个 walker
- 故障窗口：`200 -> 500`
- 故障强度：`0.3`
- 其中 `random walker` 版本是每个 episode 随机选 1 个 walker 出问题
- 不是每一步随机，而是每个 episode 固定 1 个故障 walker

### 2.5.3 260702 的用途
这一批结果后面主要承担两个角色：
- 用来做 render 对比，看单故障策略在更复杂双故障场景下的泛化能力
- 作为后续双故障训练的恢复训练起点，尤其是：
  - `sources/new_arch/results/260702/1944/49-166-pettingzoo_mw/train/result/models`

## 3. runs 目录里新增的配置说明

### 3.1 260702
目录：`sources/new_arch/runs/260702`

#### `mw_fault_train_baseline/fixed_window_outage_continue.py`
- 用途：从 baseline 或指定 checkpoint 继续训练固定窗口故障适应策略
- 早期主要用来做单故障 / 随机单故障训练
- 特点：
  - 平地
  - 原始 reward
  - baseline 兼容观测
  - 固定窗口 `200 -> 500`

#### `mw_fault_render_baseline/sequential_outage_render.py`
- 用途：按顺序 render `walker 0 -> 1 -> 2` 的单故障版本

#### `mw_fault_render_baseline/double_outage_render.py`
- 用途：render 指定两个 walker 同时故障的 baseline 场景
- 默认双故障组合曾设成 `[1, 2]`
- 也可命令行覆盖成 `[0,1]` / `[0,2]`

### 3.2 260703
目录：`sources/new_arch/runs/260703/mw_fault_train_baseline`

#### `random_double_outage_continue.py`
- 用途：随机双故障续训（无责任惩罚）
- 当前逻辑：
  - 每个 episode 随机选 2 个 walker
  - 固定窗口 `200 -> 500`
  - 两个人都 `0.3`
  - 从单故障模型继续训

#### `random_double_outage_with_responsibility_continue.py`
- 用途：随机双故障续训（有责任惩罚）
- 当前逻辑：
  - 每个 episode 随机选 2 个 walker
  - 固定窗口 `200 -> 500`
  - 两个人都 `0.3`
  - 带责任惩罚
  - 从单故障模型继续训

### 3.3 260704
目录：`sources/new_arch/runs/260704/mw_fault_train_baseline`

#### `staggered_asymmetric_double_outage_continue.py`
- 用途：固定 pair 的错峰异构双故障训练 / render
- 默认逻辑：
  - 第一个 walker：`200 -> 500`, `0.2`
  - 第二个 walker：`260 -> 560`, `0.5`
  - pair 可命令行覆盖
- 这个文件更适合做“固定某一对 pair 的 hard case 测试”

#### `random_pair_staggered_double_outage_light.py`
- 用途：轻型双故障工况训练
- 逻辑：
  - 每个 episode 随机选 2 个 walker
  - 轻/重顺序也随机
  - 第一名故障 walker：`200 -> 500`, `0.2`
  - 第二名故障 walker：`260 -> 560`, `0.4`

#### `random_pair_staggered_double_outage_medium.py`
- 用途：中型双故障工况训练
- 逻辑：
  - 每个 episode 随机选 2 个 walker
  - 轻/重顺序也随机
  - 第一名故障 walker：`200 -> 500`, `0.2`
  - 第二名故障 walker：`260 -> 560`, `0.5`

### 3.4 260706
目录：`sources/new_arch/runs/260706/mw_fault_train_baseline`

#### `medium_continue_forward_reward_05.py`
- 用途：基于旧 medium 双故障模型继续训练的新主推荐双故障模型
- 初始化 checkpoint：
  - `/root/2512-mmarl/sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models`
- 场景逻辑：
  - 与 `random_pair_staggered_double_outage_medium.py` 相同
  - 每个 episode 随机选 2 个 walker
  - 第一名故障 walker：`200 -> 500`, `0.2`
  - 第二名故障 walker：`260 -> 560`, `0.5`
  - pair 和轻/重顺序都随机
- reward 逻辑：
  - `forward_reward = 0.5`
  - `reward_mode = pettingzoo_original`
- 当前主模型结果：
  - `/root/2512-mmarl/sources/new_arch/results/260706/1719/33-171-pettingzoo_mw/train/result/models`

#### `medium_continue_forward_reward_05_stab_only.py`
- 用途：在 `forward_reward = 0.5` 基础上，再加入 `stab_only_two_level` 稳定性奖励的对照实验
- 初始化 checkpoint：
  - `/root/2512-mmarl/sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models`
- 场景逻辑：
  - 与 `random_pair_staggered_double_outage_medium.py` 相同
- reward 逻辑：
  - `forward_reward = 0.5`
  - `reward_mode = stab_only_two_level`
- 当前结果：
  - `/root/2512-mmarl/sources/new_arch/results/260706/1720/43-531-pettingzoo_mw/train/result/models`
- 当前观察：
  - 从现阶段 render 直观看，表现不如只降低 `forward_reward` 的版本稳定。

#### `random_pair_single_double_single_recovery.py`
- 目录：`sources/new_arch/runs/260705/mw_fault_train_baseline/random_pair_single_double_single_recovery.py`
- 用途：四阶段故障工况训练
- 初始化 checkpoint（medium 双故障模型地址）：
  - `/root/2512-mmarl/sources/new_arch/results/260704/1808/28-166-pettingzoo_mw/train/result/models`
- 场景逻辑：
  - 每个 episode 随机选 2 个 walker
  - primary walker：`250 -> 800`, `0.2`
  - secondary walker：`500 -> 650`, `0.5`
  - 因此形成四段：
    - `250 -> 500`：单故障
    - `500 -> 650`：双故障
    - `650 -> 800`：单故障
    - `800 -> 1000`：恢复正常

#### `random_pair_staggered_double_outage_heavy.py`
- 用途：重型双故障工况训练
- 逻辑：
  - 每个 episode 随机选 2 个 walker
  - 轻/重顺序也随机
  - 第一名故障 walker：`200 -> 500`, `0.3`
  - 第二名故障 walker：`260 -> 560`, `0.5`


### 3.5 260705 / 260709：三组对比与新的评分体系

这一段是后续做 switchchange / stage-switched 评测时新增的统一口径。

#### 3.5.1 三组对比对象

当前建议固定比较下面三组：

- `baseline`
  - 同一个四阶段故障场景，从头到尾只跑“保守策略”
  - 不切策略
  - 不调用 LLM
  - 当前默认 baseline 已切到 raw 地形保守策略：
    - `/root/2512-mmarl/sources/new_arch/results/260706/1734/33-644-pettingzoo_mw/train/result/models`

- `stage_switched`
  - 不调用 LLM
  - 直接按人工已知故障时间窗切策略
  - 切换规则是：
    - 正常段 → `baseline`
    - 单故障段 → `single`
    - 双故障段 → `double`
    - 恢复段 → `baseline`
  - 这个方法本质上是 rule-based / oracle-style 上界参考

- `llm_stage_switched`
  - 每隔固定步数调用一次 LLM，先给 walker 打角色
  - 然后用 `roles -> target_stage -> confirmed_stage` 这条链路决定当前该切到哪套策略
  - 当前第一版还是启发式聚合，不是第二层 LLM
  - 当前默认：
    - `llm_frequency = 100`
    - 无最小保持步数
    - 无连续命中确认

#### 3.5.2 新的评分体系（统一口径）

当前统一采用下面这套指标：

- `LTSR`
  - Long-Term Survival Rate
  - 定义：一个 episode 跑满 `max_cycles` 记为 `1`，否则记为 `0`

- `SR`
  - Strict Success Rate
  - 定义：在 `LTSR = 1` 的前提下，同时满足：
    - 全程 payload `|angle| < 阈值`
    - 无 fallen walker
    - 无 `game_over`
  - 当前默认 payload 倾角阈值：`5.0°`

- 辅助统计项
  - `episode_reward`
  - `steps_survived`
  - `package_dx`
  - `mean_max_abs_package_angle_deg`
  - 对 LLM 组额外记录：`llm_switches`

理解方式：

- `LTSR` 主要回答“能不能活到最后”
- `SR` 主要回答“活到最后的同时，姿态和载荷是否也保持稳定”
- `reward / package_dx / max_angle` 用来解释两者差异，而不是替代它们

#### 3.5.3 当前三组对比脚本

- 两组对比（baseline vs 人工 stage-switched）：
  - `scripts/mw/mw_stage_switched_compare.py`

- 三组对比（baseline vs 人工 stage-switched vs llm_stage_switched）：
  - `scripts/mw/mw_llm_stage_switched_compare.py`

- `260705` 的 new_arch 入口：
  - `sources/new_arch/runs/260705/mw_stage_switched_compare/config.py`
  - `sources/new_arch/runs/260705/mw_llm_stage_switched_compare/config.py`

#### 3.5.4 当前运行默认值（与这批对比脚本一致）

- 四阶段故障日程：
  - primary walker：`250 -> 800`, `0.2`
  - secondary walker：`500 -> 650`, `0.5`
  - 因此形成：单故障 → 双故障 → 单故障 → 恢复

- 环境侧默认值：
  - `scenario = raw`
  - `n_walkers = 3`
  - `max_cycles = 1000`
  - `terrain_roughness = 1.0`

- 策略默认值：
  - `baseline`：`260706/1734/33-644`（raw 地形保守策略）
  - `single`：`260702/1944/49-166`
  - `double`：`260706/1719/33-171`


---

## 4. 当前推荐记忆方式

如果以后忘了，先记这三层：

1. 最基础起点 baseline：`baseline_normal`
2. switchchange 的保守策略：`260706/1734/33-644`
   - 这是在真正 raw 随机地形上训练出的正常工况策略
   - 在阶段切换场景里，无故障阶段优先用它
3. 单故障上游模型：`260702/1944/49-166`
4. 双故障工况模型：默认先记当前主推荐模型 `260706/1719/33-171`
   - 它是从旧 medium 双故障模型 `260704/1808/28-166` 继续训出来的
   - 当前默认把它当作新的双故障主模型使用
5. 如果要看旧三档工况，再回到 `260704` 下面三档
   - light: `1808/15-269`
   - medium: `1808/28-166`
   - heavy: `1809/02-197`

---

## 5. 当前最重要的结论

- 单故障模型在某些双故障场景下，表现可能比随机双故障新训模型还好。
- 说明“随机双故障同窗同强度”不一定是最有效的 hard case。
- 后面更有信息量的工况是：
  - 随机选两个人
  - 错峰
  - 异构强度
- 讨论后，当前把双故障工况定义成三档：
  - 轻型：`0.2 + 0.4`
  - 中型：`0.2 + 0.5`
  - 重型：`0.3 + 0.5`
- 这样以后更像“按工况选策略”，而不是“按具体哪两个人坏了选策略”。
