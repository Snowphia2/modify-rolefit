# SUMO 故障场景设计与实现总结（2026-07-15）

## 1. 背景与目标

今天围绕 SUMO 环境，目标是为后续“三策略”训练先找到一个可复用的 baseline，并逐步构建出类似 MultiWalker 的分级故障场景。

核心目标有三点：

1. 先复用已有 baseline/checkpoint，不从头训练环境。
2. 先做出自然、轻中度、重度三类可区分场景。
3. 场景要尽量稳定、可复现、可训练，而不是只靠偶然的极端拥堵样本。

---

## 2. baseline 与现有资源梳理

### 2.1 3x3 baseline

- checkpoint: `/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models`
- 默认特征：
  - `reward_fn="pressure"`
  - `delta_time=30`
  - 早期自然 baseline 的 `max_cycles=99`
- 对应 route:
  - `packages/SUMO/sumo_rl/nets/3x3grid/routes14000.rou.xml`

### 2.2 4x4 baseline

- checkpoint: `/root/2512-mmarl/mmarl_models/sumo_baseline_raw/models`
- 默认特征：
  - `reward_fn="diff-waiting-time"`
  - `delta_time=5`
  - `max_cycles=719`
- 对应 route:
  - `packages/SUMO/sumo_rl/nets/RESCO/grid4x4/grid4x4_1.rou.xml`

---

## 3. 关于 3x3 与 4x4 的关键判断

### 3.1 为什么 4x4 不适合作为第一版分级故障主场景

在 4x4 上尝试过：

- 双 lane close
- 持续额外加车
- 不同强度的 `continuous_rate`

结论是：

- 4x4 网络冗余强，局部故障容易被绕开。
- 有时会出现“某个 thread 很糟、其他 thread 还行”的长尾样本。
- 这种现象适合做鲁棒性测试，但不适合像 MultiWalker 一样稳定分出三档难度。

### 3.2 为什么转向 3x3

后续判断转向 3x3 更合适，原因是：

- 3x3 网络更小，瓶颈更集中。
- 局部故障更容易传导成系统性拥堵。
- 更容易做出稳定的“轻中度 / 重度”差异。

### 3.3 3x3 原始车流并不短

专门核查了 `routes14000.rou.xml`：

- 共 `7000` 辆车
- `depart` 从 `0.0` 到 `13998.0`
- 基本上每 `2` 秒发一辆

按 `delta_time=30` 换算，原始 route 的发车会持续到大约 `step 466-467`。

这意味着：

- 3x3 并不是天然只有 99 步车流。
- 之前看到 episode 很短，是因为 baseline 配置把 episode 截断在 `99` 步。
- 如果把 episode 拉长到 `500` 步，原始 route 本身就能持续供车很长时间。

---

## 4. 已尝试过的 4x4 故障方案与结论

### 4.1 自然场景与 render

新建并使用过：

- `sources/new_arch/runs/260714/sumo_fault_baseline/natural_3x3.py`
- `sources/new_arch/runs/260714/sumo_fault_baseline/render_natural_3x3.py`
- `sources/new_arch/runs/260714/sumo_fault_baseline/render_natural_4x4.py`

其中：

- 普通 `mode=RENDER` 由于 SUMO 默认 render 链路返回 `None`，无法导出有效视频帧。
- 通过复用 `scripts/sumo/sumo_visual_diagnostics.py` 的 collector，`render_natural_4x4.py` 成功导出 MP4。

### 4.2 轻中度双 lane-close + 持续加车

新建：

- `sources/new_arch/runs/260714/sumo_fault_baseline/light_moderate_two_edge_surge.py`
- `sources/new_arch/runs/260714/sumo_fault_baseline/render_light_moderate_two_edge_surge.py`

核心定义：

- 4x4
- 随机从 4 组候选里选两条 lane
- `step 160` 开始关闭
- `step 190-339` 持续加车
- 默认 `continuous_rate=0.8`
- `step 340` 恢复 lane

#### 对 `continuous_rate` 的理解

当前实现里：

- `continuous_rate` 不是“间隔几步加一次”，
- 而是“每个控制步的目标平均注入车辆数”。

实现方式是累计补齐：

`expected_total = (已过步数) * continuous_rate`

因此：

- `continuous_rate=2` 基本可理解为每步加 2 辆
- `continuous_rate=5` 基本可理解为每步加 5 辆

#### 结果判断

这版 4x4 场景能制造一定压力，但没有形成足够稳定、足够清晰的三档故障区分。

### 4.3 4x4 持续封路版本

新建：

- `sources/new_arch/runs/260714/sumo_fault_baseline/persistent_two_edge_surge.py`
- `sources/new_arch/runs/260714/sumo_fault_baseline/render_persistent_two_edge_surge.py`

定义：

- `step 160` 关闭双 lane
- 关闭后不恢复
- `step 190-399` 持续加车
- 默认 `continuous_rate=2`

这版虽然更强，但仍然保留了 lane-close 语义，不够像 MultiWalker 里的“单个 agent 能力故障”。

---

## 5. 为什么放弃 3x3 的 lane-close 路线

曾尝试构建：

- `persistent_random_two_lane_surge_3x3.py` 的早期版本
- 思路是：
  - 3x3
  - `500` 步
  - `step 100` 随机关两条 lane，不恢复
  - `step 200` 开始持续加车

但是运行时出现错误：

- `Vehicle '1517' has no valid route`
- `No connection between edge '1Wi' and edge '4Ni'`
- 最终导致 `FatalTraCIError: Connection closed by SUMO`

分析后确认：

- 这不是“把整条 edge 全关”的问题。
- 当时已经是只关单条 lane。
- 但在 3x3 里，某些车道关闭后，会切断特定转向连接。
- 对还未出发或未及时 reroute 的车辆，SUMO 会直接判定 route 非法并崩溃。

结论：

- 3x3 上“随机单 lane close”依然不稳。
- 不适合作为当前第一版稳定故障场景。

---

## 6. 最终选择：单路口动作故障

### 6.1 设计动机

参考 MultiWalker：

- walker 故障本质是 agent 能力退化
- 更自然的 SUMO 对应，不是改拓扑，而是改信号灯控制能力

于是转向新的故障形式：

- 不改路网
- 不关 lane
- 只改某个路口 agent 的动作

这样更像：

- 某个路口控制器失灵
- 但整个系统仍然可以运行
- 更容易形成“可训练但更难”的故障场景

### 6.2 为何选择“动作随机替换”而不是“动作锁死”

讨论过三种可能：

- 动作锁死
- 动作延迟
- 动作随机替换

最终选择动作随机替换，原因：

- 比锁死更温和，不至于某个方向永远不放行
- 比延迟更简单，适合先做第一版
- 更像“控制器失灵但仍然在乱工作”

---

## 7. 最终确定的 3x3 训练场景

### 7.1 文件

当前主场景文件：

- `sources/new_arch/runs/260714/sumo_fault_baseline/persistent_random_two_lane_surge_3x3.py`
- `sources/new_arch/runs/260714/sumo_fault_baseline/render_persistent_random_two_lane_surge_3x3.py`

虽然文件名还保留了旧名，但内部语义已经改成“单路口动作故障”。

### 7.2 场景定义

当前默认定义：

- 地图：`3x3`
- checkpoint：`sumo_variant_3x3_baseline/models`
- episode：`500` 步
- `step 100` 开始：随机选一个故障路口
- 故障方式：该路口动作被替换成随机动作
- `step 200-499`：持续加车
- 默认 `continuous_rate=2`（后续评估发现偏强）
- `random_seed=1`

### 7.3 故障路口候选的演化

初始版本：

- 固定中心路口 `4`

后续根据观察：

- `4` 和 `5` 更容易天然形成严重拥堵
- 为避免场景被个别过强瓶颈主导，最终默认排除 `4` 和 `5`

当前默认故障候选：

- `0,1,2,3,6,7,8`

也就是：

- 所有非中心、且排除 `5` 的其余路口

---

## 8. 关于 reward 的确认

当前这版 3x3 单路口动作故障场景使用的是：

- `reward_fn="pressure"`
- `transient_reward_enabled=False`

因此：

- 当前训练 reward 不是 waiting time
- 也不是 transient reward shaping
- 而是底层 SUMO 的 `pressure` 奖励

并且在 HARL wrapper 中：

- 多个路口的 reward 会汇总为 team reward
- 所有 agent 使用同一个 team reward

---

## 9. 训练续训时遇到的兼容性问题与修复

### 9.1 问题

在使用 `mode=TRAIN` 且配置 checkpoint 续训时，报错：

- `TrainEntrypoint.__init__() takes 2 positional arguments but 3 were given`

### 9.2 根因

框架层 `CustomizedEnv.run()` 已经支持：

- `train` 模式有 checkpoint 时，调用 `TrainEntrypoint(experiment, checkpoint)`

但 `sumo_transient` 自己的训练入口仍是旧签名：

- 只接收 `experiment`

### 9.3 修复

修改文件：

- `packages/MMARL_custom/mmarl_custom/customized_envs/sumo_transient/entrypoint.py`

把：

- `def __init__(self, experiment: ExperimentConfig)`

改成：

- `def __init__(self, experiment: ExperimentConfig, checkpoint: CheckpointConfig | None = None)`

并传给：

- `super().__init__(experiment, checkpoint)`

### 9.4 验证

该文件已执行：

- `uv run ruff check --fix`
- `uv run ty check`

均通过。

---

## 10. 最近关键结果与判断

### 10.1 关于 metrics 的理解

`metrics.json` 里：

- `per_thread` 表示每个并行评估环境实例的统计
- `average` 表示各 thread 同名指标的平均值

`*_cnt` 表示：

- 统计时累计了多少个 step 样本
- 不是线程数

例如：

- `2157 = 719 × 3`
- 表示该次评估累计了 3 个 episode 的 step 样本

`system_total_waiting_time > 1000` 这类字段表示：

- 有多少个 step 该指标超过阈值
- `average` 是各 thread 这一计数的平均值

### 10.2 4x4 中的 thread 分化现象

在 `260715/1839/04-980-sumo` 这类结果中出现过：

- 某一个 thread 很差
- 其他 thread 还行

这说明：

- 4x4 更容易出现长尾场景
- 适合鲁棒性测试
- 但不适合作为第一版稳定分级故障训练基座

### 10.3 3x3 动作故障 + 持续加车过猛

在 `260715/2231/23-887-sumo/eval/result/metrics.json` 中：

- 4 个 thread 都非常差
- `waiting_time_avg` 达到 `631-800`
- `queue_length_avg` 达到 `3.1-4.4`
- `average_speed_avg` 只有 `3.1-3.6`
- `system_total_waiting_time_avg` 达到 `58万-77万`

这说明：

- 不是某个随机路口偶然太差
- 而是整体场景强度过猛
- 主因更像是“动作故障 + `continuous_rate=2` + 长时段持续加车”的组合太重

### 10.4 降强度后的观察

后来单独测试过：

- 固定故障路口 `0`
- 固定故障路口 `1`
- 并把 `continuous_rate` 降到 `1`

主观观察结论：

- 这时场景“还行”
- 既能看出故障影响，又没有直接完全崩溃

因此当前推荐训练强度是：

- 保留随机路口动作故障
- `continuous_rate = 1`

---

## 11. 当前推荐命令

### 11.1 评估（随机故障路口，推荐强度）

```bash
uv run -m sources.new_arch.runs.260714.sumo_fault_baseline.persistent_random_two_lane_surge_3x3 mode=EVAL wandb.enabled=false env_cfg.continuous_rate=1 eval_env_cfg.continuous_rate=1 eval_algo_cfg.eval.eval_episodes=10 eval_algo_cfg.eval.n_eval_rollout_threads=4
```

### 11.2 渲染（随机故障路口，推荐强度）

```bash
uv run -m sources.new_arch.runs.260714.sumo_fault_baseline.render_persistent_random_two_lane_surge_3x3 --frame-stride 5 --annotate-frames --continuous-rate 1
```

### 11.3 固定故障路口 0 的 render

```bash
uv run -m sources.new_arch.runs.260714.sumo_fault_baseline.render_persistent_random_two_lane_surge_3x3 --frame-stride 5 --annotate-frames --continuous-rate 1 --faulty-ts-candidates 0
```

### 11.4 固定故障路口 1 的 eval

```bash
uv run -m sources.new_arch.runs.260714.sumo_fault_baseline.persistent_random_two_lane_surge_3x3 mode=EVAL wandb.enabled=false env_cfg.continuous_rate=1 eval_env_cfg.continuous_rate=1 env_cfg.faulty_ts_candidates='["1"]' eval_env_cfg.faulty_ts_candidates='["1"]' eval_algo_cfg.eval.eval_episodes=10 eval_algo_cfg.eval.n_eval_rollout_threads=4
```

### 11.5 从 baseline 续训（随机故障路口，推荐强度）

```bash
uv run -m sources.new_arch.runs.260714.sumo_fault_baseline.persistent_random_two_lane_surge_3x3 mode=TRAIN env_cfg.continuous_rate=1 eval_env_cfg.continuous_rate=1
```

---

## 12. 当前阶段的最终决定

今天在 SUMO 上最终确定的方向是：

1. 先不把 4x4 作为三档训练主基座。
2. 先用 3x3 做更稳定的小网络故障场景。
3. 放弃 3x3 的 lane-close 方案，因为 route 断裂风险高。
4. 改为“单路口动作故障”方案，更贴近 MultiWalker 的 agent 能力退化。
5. 默认从非中心且排除路口 5 的候选里随机故障。
6. 当前推荐训练强度：`continuous_rate=1`。
7. 训练采用从 3x3 baseline checkpoint 续训，而不是从头训练。

---

## 13. 后续建议

下一步建议按这个顺序推进：

1. 先把 `continuous_rate=1` 的随机路口版本做一轮续训。
2. 训练后固定一两个路口（如 0、1）做 eval 和 render，对比 baseline 改善幅度。
3. 如果这版稳定有效，再考虑定义更重一档：
   - 更早开始故障
   - 更长加车时窗
   - 或更高 `continuous_rate`
4. 如果需要做论文式“三工况”，当前这版可以作为轻中度候选，之后再基于它构建更重场景。

---

## 14. 2026-07-16 更新：纯加车 surge-only 方案验证成功

在继续试验后，后续又明确放弃了“单路口动作故障 + 持续加车”作为主训练线，转而采用更直接、也更稳定的方案：

- 不再引入路口故障
- 不再改路网或 lane
- 只保留持续额外加车

### 14.1 当前有效场景定义

使用文件：

- `sources/new_arch/runs/260714/sumo_fault_baseline/persistent_random_two_lane_surge_3x3.py`

但运行时显式关闭故障逻辑：

- `env_cfg.fault_enabled=false`
- `eval_env_cfg.fault_enabled=false`

当前验证成功的训练场景为：

- 地图：`3x3`
- baseline checkpoint：`/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models`
- episode length：`480`
- 持续加车窗口：`step 200-479`
- 强度：`continuous_rate=10`
- 语义：从 `step 200` 开始，之后每个控制步平均额外注入 `10` 辆车
- reward：`pressure`
- `delta_time=30`
- 不启用 transient reward
- 不启用 extended obs

### 14.2 本次有效训练结果

当前确认有效的续训模型：

- 训练结果目录：`/root/2512-mmarl/sources/new_arch/results/260716/1842/59-130-sumo/train`
- 模型目录：`/root/2512-mmarl/sources/new_arch/results/260716/1842/59-130-sumo/train/result/models`

关键训练参数：

- `num_env_steps=500000`
- `n_rollout_threads=10`
- `episode_length=480`
- `eval_interval=20`
- 从 `sumo_variant_3x3_baseline/models` 继续训练

这版训练后，主观结论是：

- 模型效果明显好于前面几版“路口故障”路线
- 说明在 3x3 上，单纯增强车流压力，比人为破坏信号灯动作更容易形成稳定、可学习的场景
- 当前可以把这版模型视为 SUMO 故障训练线上的首个有效版本

### 14.3 当前推荐用途

这版 surge-only 模型适合：

1. 作为 SUMO 当前阶段的“有效故障训练模型”保留。
2. 作为后续 compare 的 trained checkpoint，与 3x3 baseline 做直接对比。
3. 作为之后继续扩展轻中度 / 重度纯车流场景的起点。

### 14.4 当前推荐 compare 方式

已把 compare 入口补充为支持关闭故障开关。

compare 文件：

- `sources/new_arch/eval_runs/260716/sumo_fault_light_compare/eval.py`

推荐对比方式：

- baseline：`/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models`
- trained：`/root/2512-mmarl/sources/new_arch/results/260716/1842/59-130-sumo/train/result/models`
- 场景：`continuous_rate=10`
- 配置：`fault_enabled=false`

### 14.5 对当前 SUMO 主线的修正

截至 2026-07-16，当前 SUMO 主线应更新为：

1. 3x3 仍然比 4x4 更适合作为第一版训练主场景。
2. 但不再优先使用 lane-close，也不再优先使用单路口动作故障。
3. 当前最稳妥、最有效的是“纯持续加车”的 surge-only 方案。
4. 这版 `continuous_rate=10`、`500k` 续训模型，应该作为现阶段 SUMO 的有效模型记录保留。

---

## 15. 2026-07-17 更新：第三工况尝试与场景强度对比准备

在确认 `surge-only + continuous_rate=10` 这条线有效之后，又继续往“第三工况”方向推进了一步。

这次的核心想法是：

- 继续保持 `3x3` 小网络
- 继续使用高强度持续加车
- 但重新引入路口故障
- 与之前“一个路口一直坏到底”不同，改成“每隔固定步数切换一次故障路口”

设计动机是：

- 如果一个路口持续坏很久，容易在单点积累出极端长尾堵车
- 如果故障路口不断轮换，系统会经历更广泛、更分散的控制失灵
- 这样可能会形成一种不同于 `surge-only` 的更强扰动形式

### 15.1 第三个工况的当前定义

新建文件：

- `sources/new_arch/runs/260714/sumo_fault_baseline/rotating_tls_fault_surge_3x3.py`

当前定义为：

- 地图：`3x3`
- baseline checkpoint：`/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models`
- episode length：`480`
- `step 100` 开始：启用路口故障
- 每 `50` 步：重新随机一个故障路口
- 故障路口候选：`0,1,2,3,6,7,8`
- 故障方式：该路口动作被替换为随机动作
- `step 200-479`：持续加车
- 强度：`continuous_rate=15`
- reward：`pressure`
- `delta_time=30`
- 不启用 transient reward
- 不启用 extended obs

也就是说，这版场景的语义是：

- 故障不是集中压在一个路口上，而是在多个边缘/非中心路口之间轮换
- 同时保持比 `surge-only rate=10` 更大的持续车流压力

### 15.2 与上一版 surge-only 的关系

上一版当前有效主线是：

- `persistent_random_two_lane_surge_3x3.py`
- 但通过运行参数显式关闭故障：
  - `fault_enabled=false`
- 并把 `continuous_rate` 提高到 `10`

因此现在手头上有两类可直接比较的 3x3 场景：

1. `surge-only rate=10`
   - 没有故障路口
   - 只有高强度持续加车

2. `rotating fault + rate=15`
   - 有轮换式单路口动作故障
   - 叠加更高强度持续加车

这两个场景的对比目的不是看“模型谁更好”，而是先看：

- 对同一个 baseline 来说
- 哪个场景更容易把系统推向更严重的拥堵
- 即第三工况是否确实比当前 surge-only 场景更强

### 15.3 为场景强度对比新增的 compare

为避免混淆“模型差异”和“场景差异”，这次专门用“同一个 baseline checkpoint”去分别评估两个场景。

新建 compare 文件：

- `sources/new_arch/eval_runs/260717/sumo_scenario_strength_compare/eval.py`

这份 compare 的设计是：

- checkpoint 固定为：
  - `/root/2512-mmarl/mmarl_models/sumo_variant_3x3_baseline/models`
- 环境 1：
  - `surge_only_rate10`
  - 模块：`persistent_random_two_lane_surge_3x3`
  - 参数：`fault_enabled=false`, `continuous_rate=10`
- 环境 2：
  - `rotating_fault_rate15`
  - 模块：`rotating_tls_fault_surge_3x3`
  - 参数：`fault_enabled=true`, `continuous_rate=15`, `fault_switch_interval=50`

也就是说，这个 compare 的用途是：

- 固定模型
- 只比较场景
- 看第三工况是否真的比当前 surge-only 工况更强

### 15.4 当前阶段对第三工况的判断

截至 2026-07-17，这个第三工况已经完成了：

- 场景文件搭建
- compare 框架搭建
- `ruff` / `ty` 检查通过

但是否“更强且更合理”，还需要看 compare 跑出来的结果，重点关注：

- `system_total_waiting_time`
- `queue_length`
- `waiting_time`
- `average_speed`

如果 baseline 在 `rotating fault + rate=15` 下：

- 总等待时间更高
- 排队更长
- 平均速度更低
- 且比 `surge-only rate=10` 更稳定地恶化

那么这版就可以作为下一步的“重度工况”候选。

### 15.5 当前 SUMO 线的最新状态

截至 2026-07-17，SUMO 这条线可以概括为：

1. `3x3` 仍然是当前最适合作为主试验底座的地图。
2. `surge-only rate=10` 已经有一个确认有效的 `500k` 续训模型。
3. 新增了一个更重的第三工况候选：
   - `rotating fault + continuous_rate=15`
4. 下一步不是立刻训练第三工况，而是先用同一个 baseline 验证：
   - 它是否真的比 `surge-only rate=10` 更强。


---

## 16. 2026-07-17 更新：第三工况改为周期性单步延迟扰动，并已产出 1M 模型

在对“轮换式随机动作故障 + 持续加车”继续评估后，发现这版依然容易把局部路口直接打爆，出现车辆长时间完全堵死的现象。

因此当天又把第三工况继续收敛了一步：

- 不再使用持续故障窗口
- 不再让某个路口连续很多步都处于故障状态
- 改为“周期性单步延迟扰动”

也就是：

- 每隔固定步数触发一次故障
- 每次只随机选一个路口
- 只在当前这一个控制步，对该路口施加一次延迟动作
- 下一步立即恢复正常控制

### 16.1 当前扰动定义

当前使用文件：

- `sources/new_arch/runs/260714/sumo_fault_baseline/rotating_tls_fault_surge_3x3.py`

但该文件内部语义已经更新，不再是早期“rotating fault window”版本，而是：

- 地图：`3x3`
- checkpoint 起点：仍然从已训练好的 `surge-only rate=10` 模型继续训练
- 故障候选路口：`0,1,2,3,6,7,8`
- 显式排除：`4,5`
- `step 30` 开始
- 每隔 `30` 步触发一次
- 每次随机选一个候选路口
- 故障方式：仅在触发当步，把该路口动作替换为它 `2` 步前的旧动作
- `continuous_rate=10`
- 持续加车窗口仍为 `step 200-479`
- reward：`pressure`
- `delta_time=30`

换句话说，这版的故障不是“随机乱打动作”，也不是“长窗口持续坏掉”，而是：

- 周期性地让某个边缘/非中心路口短暂“反应慢一拍”
- 用旧动作替代当前动作
- 故障强度比之前的随机动作替换更温和、更可控

### 16.2 当前训练起点与已产出模型

本轮训练不再从最初 baseline 直接开始，而是从之前已经验证有效的 `surge-only rate=10` 训练模型继续出发。

上一个有效起点模型：

- `/root/2512-mmarl/sources/new_arch/results/260716/1842/59-130-sumo/train/result/models`

在这条新扰动线上，当前已经确认产出的模型包括：

- `500k` 模型：
  - `/root/2512-mmarl/sources/new_arch/results/260717/1357/14-347-sumo/train/result/models`
- `1M` 模型：
  - `/root/2512-mmarl/sources/new_arch/results/260717/1357/49-168-sumo/train/result/models`

其中，后续默认优先使用的当前模型地址是：

- `/root/2512-mmarl/sources/new_arch/results/260717/1357/49-168-sumo/train/result/models`

### 16.3 当前推荐评估配置

当前评估该新扰动环境时，推荐使用：

- `fault_enabled=true`
- `fault_start_step=30`
- `fault_trigger_interval=30`
- `delay_steps=2`
- `faulty_ts_candidates=["0","1","2","3","6","7","8"]`
- `continuous_rate=10`

对应 1M 模型的评估命令为：

```bash
uv run -m sources.new_arch.runs.260714.sumo_fault_baseline.rotating_tls_fault_surge_3x3 \
  mode=EVAL \
  wandb.enabled=false \
  checkpoint.path=/root/2512-mmarl/sources/new_arch/results/260717/1357/49-168-sumo/train/result/models \
  eval_env_cfg.fault_enabled=true \
  eval_env_cfg.fault_start_step=30 \
  eval_env_cfg.fault_trigger_interval=30 \
  eval_env_cfg.delay_steps=2 \
  eval_env_cfg.faulty_ts_candidates='["0","1","2","3","6","7","8"]' \
  eval_env_cfg.continuous_rate=10 \
  eval_env_cfg.random_seed=1 \
  eval_env_cfg.sumo_seed=1 \
  eval_algo_cfg.eval.eval_episodes=10 \
  eval_algo_cfg.eval.n_eval_rollout_threads=4
```

### 16.4 对第三工况路线的最新修正

截至 `2026-07-17`，SUMO 第三工况的当前理解应更新为：

1. 早期的“持续随机动作替换”过于激进，容易直接堵死。
2. “50 步故障 + 50 步休息”的窗口式版本也仍然偏重。
3. 当前更合理的版本是“每 30 步单步延迟一次，且每次随机一路口”。
4. 延迟式故障比随机动作替换更接近“控制器反应变慢”，也更容易控制强度。
5. 当前已经基于 `surge-only rate=10` 训练出 `500k` 和 `1M` 两个新模型。
6. 当前默认优先评估和后续继续分析的模型是这个 `1M` checkpoint：
   - `/root/2512-mmarl/sources/new_arch/results/260717/1357/49-168-sumo/train/result/models`


---

## 17. 2026-07-24 更新：3x3 自然车流 HAPPO baseline 已完成

为补齐与 MAPPO 的算法对照，新建并完成了一个不含任何扰动的 3x3 HAPPO baseline。

### 17.1 训练配置

- 训练入口：
  - `sources/new_arch/runs/260723/sumo_3x3_baseline/happo_baseline.py`
- 地图：`3x3Grid2lanes.net.xml`
- route：`routes14000.rou.xml`
- reward：`pressure`（9 个路口共享 team reward）
- `delta_time=30`
- episode：`99` 个控制步
- 不启用 `transient reward` 和 `extended observation`
- `playbook_specs=[]`：没有 surge、lane-close 或路口动作扰动
- 算法：HAPPO，9 个非共享 actor（`share_param=False`）

### 17.2 已完成模型

HAPPO 先从零训练 `200k` steps，随后继续训练约 `1.8M` steps；最终累计约 `2M` steps。

后续默认使用的 checkpoint：

- `/root/2512-mmarl/sources/new_arch/results/260723/1538/45-970-sumo/train/result/models`

训练后期 reward 稳定在约 `-9500` 至 `-9700`，较早期约 `-11050` 有改善。最终效果仍应以同一自然 3x3 场景下的等待时间、队列长度和平均速度评估为准。
