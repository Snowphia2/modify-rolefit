# MAPDN 三种工况场景建议（2026-07-15）

## 1. 目标

这份笔记的目标是：参考 `副本MultiWalker Policy的训练.docx`、`AAAI_Paper__Copy_.docx` 和最近的 MultiWalker/SUMO notes，在 MAPDN 上也整理出一套可训练、可评估、可切换的“三工况场景”。

这里不直接照搬 MultiWalker 的故障对象，而是保留它背后的分层逻辑：

1. 正常协同工况
2. 单类局部扰动下的重分配工况
3. 多点风险或能力降额下的保稳工况

对应到 MAPDN，这三层比“哪一台 agent 坏了”更应该按电网控制目标来定义。

---

## 2. 从 MultiWalker 迁移过来的核心逻辑

`副本MultiWalker Policy的训练.docx` 里，三类 policy 本质上不是三种随机场景，而是三种系统状态：

1. `Balanced Cooperative Transport`
   - 没有明显受限节点
   - 目标是整体效率和协同平衡
2. `Role-Adaptive Load Redistribution`
   - 出现单点受限
   - 目标是健康节点接管并重新分配负担
3. `Fault-Tolerant Stabilization`
   - 风险扩大或多点受限
   - 目标从“高效率推进”切换成“先别崩、先稳住”

这套结构和 AAAI 副本里强调的“长期稳定控制”是同一个方向：先识别系统处于什么工况，再选择对应的协同控制方式。

所以，MAPDN 里的三工况也应该按下面这条线设计：

1. 稳态稳压
2. 扰动后的无故障重分配恢复
3. 降额运行下的防崩塌保稳

---

## 3. MAPDN 上最合适的三种工况

### 3.1 工况一：稳态协同稳压

- 建议名称：`steady_voltage_regulation`
- 对应 MultiWalker：`Balanced Cooperative Transport`
- 系统状态：
  - 无 outage
  - 无显式扰动
  - 所有 agent 都在正常控制能力下运行
- 主要目标：
  - 保持电压在 `safe_range=(0.95, 1.05)` 内
  - 压低 `episode_voltage_deviation`
  - 压低 `episode_line_loss` / `episode_q_loss`
  - 避免不必要的大动作

这类工况对应仓库里 MAPDN curriculum 的第 1 阶段，也就是 `0-1M` 的无扰动稳态学习。

适合的实现方式：

- 不挂 disturbance playbook，或者只保留空 playbook
- 作为所有后续故障工况的正常参考策略

这是 MAPDN 上最像“正常策略 / 保守策略”的基线工况。

### 3.2 工况二：负载扰动下的重分配恢复

- 建议名称：`load_redistribution_recovery`
- 对应 MultiWalker：`Role-Adaptive Load Redistribution`
- 系统状态：
  - 没有 agent outage
  - 但电网出现单窗口负载扰动
  - 所有 agent 仍然健康，只是需要重新分配无功支撑任务
- 主要目标：
  - 扰动后尽快拉回电压
  - 控制恢复过程中的电压振荡和线路损耗
  - 观察谁先偏离、谁来接管补偿、恢复是否平滑

这类工况和仓库现有实现高度一致：

- 事件能力：`LoadAddEvent` / `LoadChangeEvent` / `LoadMultiplyEvent`
- 现有课程阶段：
  - `1M-1.5M`：`add_value=-1.0~0.0`
  - `1.5M-2M`：`add_value=0.0~1.0`
- 现有评估窗口：
  - 常用 `trigger_step=50`
  - 常用 `restore_step=150`

建议把这类工况明确拆成一个“中间场景”，不要和 outage 混在一起。原因是：

1. 它最能体现 MAPDN 的电网特性；
2. 它仍然属于“系统健康但负担变了”，和 MultiWalker 的“一个节点受限后由其他节点接管”在功能上最接近；
3. 它比 outage 更适合作为第二阶段训练。

推荐强度：

- 轻中度：
  - `load_add_value` 取 `[-0.6, -0.2]` 或 `[0.2, 0.6]`
- 重一些但仍属于第二工况：
  - `load_add_value` 取 `[0.6, 1.0]`
- 仍建议保持“只有负载扰动，没有 outage”

### 3.3 工况三：降额保稳与级联抑制

- 建议名称：`degraded_stabilization`
- 对应 MultiWalker：`Fault-Tolerant Stabilization`
- 系统状态：
  - 至少一个 agent 降额运行
  - 必要时叠加正向负载增加
  - 系统已经从“效率优先”进入“防电压崩塌优先”
- 主要目标：
  - 不越界，不 early stop
  - 抑制电压持续恶化
  - 在降额条件下维持尽可能可控的系统状态

这类工况对应仓库里已有的 outage 机制：

- 事件能力：`AgentOutageEvent`
- 当前语义不是完全失效，而是动作缩放
- 现有默认降额强度：`outage_reduction=0.8`
- curriculum 中已有按 agent 轮换的 outage 阶段

如果只保留“三工况”而不想做更多细分，我建议第三工况就收口为：

1. 单 agent outage
2. 允许叠加一个正向 `LoadAdd`

也就是说，第三工况不是“任何极端组合都算”，而是有明确边界：

- 核心是能力降额
- 负载增加只是把它变成更稳定的 hard case

这样定义的好处是：

1. 和 MultiWalker 的“多点受限后先保稳”语义一致；
2. 比单纯 outage 更接近论文里“长期稳定而非瞬时最优”的目标；
3. 训练上更容易做成稳定的第三档，而不是随机极端样本。

---

## 4. 为什么不建议把三工况定义成“轻负载 / 重负载 / outage”

这个切法太贴事件，不贴系统状态。

如果只按事件名切，很容易出现两个问题：

1. 第二档和第三档都只是“扰动更强一点”，没有控制逻辑差异；
2. 后面做 policy switching 时，切换依据会退化成“检测到哪个 event”，而不是“系统现在处于哪类工况”。

更好的切法是：

1. 正常稳态
2. 健康系统下的扰动恢复
3. 降额系统下的保稳

这样后续不管是角色分类、policy registry，还是 LLM/规则切换，判据都更自然。

---

## 5. 对仓库现有实现的直接映射

### 5.1 可直接复用的事件

- `LoadAddEvent`
- `LoadChangeEvent`
- `LoadMultiplyEvent`
- `AgentOutageEvent`

其中三工况最建议直接用的是：

1. 工况一：无 event
2. 工况二：`LoadAddEvent`
3. 工况三：`AgentOutageEvent`，必要时再叠加一个 `LoadAddEvent`

### 5.2 可直接复用的 playbook 结构

- 训练期：
  - `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_curriculum_playbook.py`
- 评估期：
  - `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/overrides/mapdn_grid_playbook.py`

但当前 `mapdn_grid_playbook.py` 的 16 组网格还是“10 个负载 + 6 个 outage”的事件枚举，更适合 benchmark，不完全等于“三工况”。

如果后面要做 MultiWalker 同款的三策略训练，更建议额外做一个更聚焦的三工况 playbook，例如：

1. `steady_scene_playbook`
2. `load_redistribution_playbook`
3. `degraded_stabilization_playbook`

---

## 6. 场景规模建议

仓库里已经有三种规模：

- `case33_3min_final`
- `case141_3min_final`
- `case322_3min_final`

如果目标是“先把三工况做出来”，优先级建议如下：

1. `case141`
   - 最适合作为主场景
   - 比 `case33` 更有空间结构
   - 又没有 `case322` 那么重
2. `case33`
   - 适合快速调试和 render
3. `case322`
   - 适合最后做泛化验证，不适合第一版就做主训练场

所以这次“在 MAPDN 上找三种工况场景”，我建议默认主落点放在 `case141`。

---

## 7. 最终建议版本

如果现在只选三种，我建议正式采用下面这一套：

1. `steady_voltage_regulation`
   - 无扰动
   - 正常稳态参考策略
2. `load_redistribution_recovery`
   - 单窗口负载扰动
   - 无 outage
   - 关注恢复和重分配
3. `degraded_stabilization`
   - 单 agent outage
   - 可选叠加正向负载增加
   - 关注防崩塌和保稳

这套定义的优点是：

1. 和 MultiWalker 三工况在“控制目标层面”一一对应；
2. 和仓库现有 MAPDN event/playbook 能力完全对得上；
3. 后面无论做单策略对比、三策略训练，还是切换实验，都有清晰边界。

---

## 8. 下一步建议

如果要继续往下做，最顺的实现顺序是：

1. 先在 `case141` 上把这三种工况各自写成独立 playbook
2. 先训三条单工况 policy
3. 再做 cross-scenario eval
4. 最后再做基于工况判别的 switching

如果只做第一版，不建议一开始就上“多 outage + 大负载 + 大规模 case322”的复合极端场景，那会把“场景分层”重新打乱。
