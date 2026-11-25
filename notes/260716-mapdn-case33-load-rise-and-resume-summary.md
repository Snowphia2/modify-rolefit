# MAPDN case33 正常工况、负荷上升工况与续训总结（2026-07-16）

## 1. 这次做了什么

本次围绕 `case33_3min_final` 做了两类工作：

1. 搭建 `case33` 正常工况评估 run。
2. 搭建 `case33` 轻度负荷上升工况，并基于该工况准备 checkpoint 续训入口。

另外补充了两类诊断能力：

1. 每个 `sgen` 的电压汇总脚本。
2. 针对负荷上升工况的 `sgen` 电压诊断导出。

---

## 2. 新增 / 修改的关键文件

### 2.1 正常工况 run

- `sources/new_arch/runs/260715/mapdn_case33_natural/config.py`

用途：

- `mode=EVAL`
- `scenario=case33_3min_final`
- 无扰动
- 默认复用 baseline checkpoint：
  - `/root/2512-mmarl/mmarl_models/mapdn_baseline_raw/models`
- 在 `main()` 里运行时注入默认 metrics，避免 Hydra / OmegaConf 序列化问题

### 2.2 轻度负荷上升工况 run

- `sources/new_arch/runs/260716/mapdn_case33_load_rise/config.py`

用途：

- `mode=EVAL`
- 复用 `MapdnTransientEnv` 的扰动能力
- 关闭 `transient_reward_enabled`
- 关闭 `extended_obs_enabled`
- 因此不改变 baseline 模型观测维度
- 固定工况：
  - `scenario=case33_3min_final`
  - `load_add = 0.2 Mvar`
  - `trigger_step = 60`
  - `restore_step = 240`

### 2.3 sgen 电压汇总脚本

- `scripts/mapdn/mapdn_sgen_voltage_summary.py`

用途：

- 读取 `mapdn_visual_diagnostics.py` 产出的 `sgen_metrics.csv`
- 汇总每个 `sgen` 的：
  - `min_vm_pu`
  - `max_vm_pu`
  - `mean_vm_pu`
  - `std_vm_pu`
  - `n_violations`
  - `violation_ratio`
- 可选导出 `sgen_voltage_series.csv`

### 2.4 续训 run

目录：

- `sources/new_arch/runs/260716/mapdn_case33_load_rise_resume/`

文件：

- `common.py`
- `train_500k.py`
- `train_1m.py`

用途：

- 从 baseline checkpoint 续训
- 训练环境和评估环境都固定为同一个 `load_rise` 工况
- 保证不是“正常场景训、负荷扰动场景评”

### 2.5 为续训做的最小兼容修复

修改：

- `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient/entrypoint.py`

修复内容：

- `TrainEntrypoint.__init__` 现在支持接收可选 `checkpoint`
- 这样 `MapdnTransientEnv.run(cfg)` 在训练模式下就能走 checkpoint 续训链路

修复前报错：

- `TypeError: TrainEntrypoint.__init__() takes 2 positional arguments but 3 were given`

这是入口签名兼容问题，不是训练逻辑问题。

---

## 3. 结果与诊断结论

### 3.1 正常工况下的 sgen 电压结论

诊断目录：

- `outputs/mapdn_diag/260716-131658-case33_3min_final_mmarl_models`

核心结论：

- 最弱点是 `sgen 5 / host_bus 32`
- 自然工况下：
  - `min_vm_pu = 0.944628`
  - 越限 `58` 次
  - 越限比例 `0.242678`
- 其余 `sgen` 基本正常，`sgen 4` 尚未越限

### 3.2 轻度负荷上升工况下的 sgen 电压结论

诊断目录：

- `outputs/mapdn_diag/260716-153905-case33_load_rise_mild`

核心结论：

- `sgen 5 / host_bus 32` 进一步恶化：
  - `min_vm_pu = 0.939698`
  - 越限 `84` 次
  - 越限比例 `0.351464`
- `sgen 4 / host_bus 28` 也开始越限：
  - `min_vm_pu = 0.946459`
  - 越限 `38` 次
  - 越限比例 `0.158996`
- 相比正常工况，这说明轻度 `load_rise` 已经把后端两个薄弱节点一起拖入风险区

这次负荷上升工况里每个 `sgen` 的汇总文件：

- `outputs/mapdn_diag/260716-153905-case33_load_rise_mild/sgen_voltage_summary.csv`
- `outputs/mapdn_diag/260716-153905-case33_load_rise_mild/sgen_voltage_series.csv`

---

## 4. 关于 SR / LTSR 的口径解释

参考 `AAAI_Paper__Copy_.docx`，电网环境里可以这样理解：

- `SR`：整个 episode 里，关键稳定性指标始终保持在安全范围内的比例
  - 对 MAPDN，核心就是电压是否始终满足 `0.95 <= v <= 1.05`
- `LTSR`：整个 episode 是否成功跑完，且过程中没有触发 failure 或系统约束违规

对 MAPDN 来说，这两个指标通常高度相关：

- 一旦电压越界严重，`SR` 很容易失败
- 如果把约束违规也按电压越限来判，`LTSR` 也会失败

---

## 5. 训练续训的正式命令

### 5.1 500k 续训

```bash
uv run python sources/new_arch/runs/260716/mapdn_case33_load_rise_resume/train_500k.py
```

### 5.2 1M 续训

```bash
uv run python sources/new_arch/runs/260716/mapdn_case33_load_rise_resume/train_1m.py
```

这两条命令都会：

- 从 `/root/2512-mmarl/mmarl_models/mapdn_baseline_raw/models` 恢复
- 在 `case33` 的轻度 `load_rise` 工况上继续训练

---

## 6. “手动输入 mnemonic” 是什么

训练模式启动时，框架会要求输入一个 `mnemonic`。

它的作用不是训练超参数，也不是环境参数，而是“这次训练的助记标签”。

可以把它理解成：

- 一个简短备注名
- 用来区分这次训练到底是什么版本
- 会跟训练结果目录一起保存，方便后面回看

比如可以输入：

- `lr500k`
- `resume1m`
- `case33_load_rise`

也就是说，看到提示后，终端里随便输一个你自己能看懂的短名字就行。

---

## 7. 验证情况

本次已验证：

1. `mapdn_case33_load_rise/config.py` 可正常运行。
2. `load_add` 扰动在 `step 60` 确实触发。
3. `scripts/mapdn/mapdn_sgen_voltage_summary.py` 可正常汇总 `sgen` 电压。
4. `train_500k.py` 的 checkpoint 续训链路已打通。
5. 最小 smoke 训练已确认进入训练循环，并在训练场景中看到：
   - `LoadAdd=0.200 Mvar`
   - `Step 60` 开始扰动

说明当前这套续训入口已经可用于正式训练。


---

## 8. 第三工况探索：Outage 相关尝试（2026-07-16 ~ 2026-07-17）

在已有两个工况基础上，我们继续尝试把第三工况做得比 `load_rise` 更难，主要围绕 `outage` 展开。

### 8.1 第三工况第一次尝试：`agent4 outage`

新增 run：

- `sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py`

最初版本配置：

- `scenario=case33_3min_final`
- 固定 `agent 4 outage`
- `outage_reduction=0.8`
- `trigger_step=60`
- `restore_step=240`
- `transient_reward_enabled=False`
- `extended_obs_enabled=False`
- 默认 checkpoint：`/root/2512-mmarl/mmarl_models/mapdn_baseline_raw/models`

最小 smoke 已验证：

- 日志中确实出现 `Outage(Agent4, 80%)`
- `Step 60` 确实触发 outage

### 8.2 `agent4 outage` 单独场景的结论

我们对这版做了 `sgen` 诊断，目录：

- `outputs/mapdn_diag/260716-153814-case33_agent4_outage_baseline_sgen`

核心结论：

- `sgen 5 / host_bus 32` 仍是最弱点：
  - `min_vm_pu = 0.944628`
  - `n_violations = 58`
  - `violation_ratio = 0.242678`
- `sgen 4 / host_bus 28` 没有进入越限：
  - `min_vm_pu = 0.950870`
  - `n_violations = 0`

这说明：

- 单独 `agent4 outage` 并没有把 `sgen4` 自己打坏
- 系统压力仍主要落在末端的 `sgen5`
- 这一版并不比 `load_rise only` 更严厉

### 8.3 第三工况第二次尝试：`agent4 outage + load_add=0.2`

为了提高难度，我们把第三工况改成复合场景：

- 固定 `agent4 outage`
- 叠加 `load_add=0.2 Mvar`
- 两者都在 `step 60` 触发，持续到 `step 240`

这版仍然使用同一个文件：

- `sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py`

最小 smoke 已验证：

- 日志同时出现：
  - `LoadAdd=0.200 Mvar`
  - `Outage(Agent4, 80%)`
- `Step 60` 两个扰动都确实触发

### 8.4 `agent4 outage + load_rise` 与 `load_rise only` 的对比结论

我们用同口径 `sgen` 诊断做了比较：

- `load_rise only`：`outputs/mapdn_diag/260716-153905-case33_load_rise_mild`
- `agent4 outage + load_rise`：`outputs/mapdn_diag/260716-155916-case33_agent4_outage_load_rise_baseline_sgen`

对比结果：

- `load_rise only`：
  - `sgen 5 / bus 32`: `min_vm_pu = 0.939698`, `n_violations = 84`
  - `sgen 4 / bus 28`: `min_vm_pu = 0.946459`, `n_violations = 38`
- `agent4 outage + load_rise`：
  - `sgen 5 / bus 32`: `min_vm_pu = 0.944628`, `n_violations = 60`
  - `sgen 4 / bus 28`: `min_vm_pu = 0.950870`, `n_violations = 0`

结论非常明确：

- `agent4 outage + load_rise` **没有比** `load_rise only` 更严重
- 反而从 `sgen` 角度看更轻

这说明：

- `agent4` 不是最该打的薄弱点
- 现有 outage 机制对 baseline 的影响，至少在这个工作点下，没有把系统进一步推坏

### 8.5 第三工况第三次尝试：`agent5 outage + load_add=0.2`

基于上面的结论，我们又新增了一个独立 run：

- `sources/new_arch/runs/260717/mapdn_case33_agent5_outage_load_rise/config.py`

配置：

- `scenario=case33_3min_final`
- `load_add = 0.2 Mvar`
- 固定 `agent 5 outage`
- `outage_reduction=0.8`
- `trigger_step=60`
- `restore_step=240`
- `transient_reward_enabled=False`
- `extended_obs_enabled=False`

最小 smoke 已验证：

- 日志同时出现：
  - `LoadAdd=0.200 Mvar`
  - `Outage(Agent5, 80%)`
- `Step 60` 两个扰动都确实触发

### 8.6 `agent5 outage + load_rise` 与 `load_rise only` 的对比结论

评估结果：

- `load_rise only`：
  - `sources/new_arch/runs/260716/mapdn_case33_load_rise/logs/260716/1700/15-260-mapdn/eval/results/metrics.json`
- `agent5 outage + load_rise`：
  - `sources/new_arch/runs/260717/mapdn_case33_agent5_outage_load_rise/logs/260717/0017/23-471-mapdn/eval/results/metrics.json`

`agent5 outage + load_rise` 的关键平均指标为：

- `voltage_deviation_avg = 0.02312268298819349`
- `voltage_violation_sum = 532.9375`
- `episode_voltage_deviation_avg = 0.02312268298819349`
- `episode_line_loss_avg = 0.07536846120361101`
- `episode_controllable_ratio_avg = 0.6875`
- `episode_average_voltage_avg = 0.9782230275686363`
- `episode_q_loss_avg = 0.04685579313602263`

同时我们补做了 `sgen` 诊断，目录：

- `outputs/mapdn_diag/260716-162614-case33_agent5_outage_load_rise_baseline_sgen`

`sgen` 结论：

- `sgen 5 / host_bus 32`
  - `min_vm_pu = 0.944628`
  - `n_violations = 60`
  - `violation_ratio = 0.251046`
- `sgen 4 / host_bus 28`
  - `min_vm_pu = 0.950870`
  - `n_violations = 0`

与 `load_rise only` 对比后，结论仍然是：

- `agent5 outage + load_rise` 也 **没有** 比 `load_rise only` 更严重
- 从 `sgen` 指标看，结果几乎与 `agent4 outage + load_rise` 一样

这带来一个重要判断：

- 当前这条 outage 机制，在我们关心的电压结果上，影响没有预期中那么强
- 它更像是“动作能力缩放”，而不是“物理设备掉线”
- 所以继续靠 `agent4/5 outage` 堆难度，收益可能有限

---

## 9. 对课程学习 baseline 场景的回看结论

我们回看了仓库里之前 MAPDN 课程学习对比各类 baseline 的配置，主要文件：

- `sources/new_arch/runs/260113/mapdn_transient_curriculum/mappo_baseline.py`
- `sources/new_arch/runs/260113/mapdn_transient_curriculum/happo_baseline.py`
- `sources/new_arch/runs/260113/mapdn_transient_curriculum/hasac_baseline.py`
- `sources/new_arch/runs/260113/mapdn_transient_curriculum/maddpg_baseline.py`
- `sources/new_arch/runs/260113/mapdn_transient_curriculum/adv_marl_baseline.py`
- 核心场景定义：
  - `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/exp_config.py`

结论：

- 这些 baseline 对比用的是同一个 `MapdnTransientCurriculumEnvConfig` 训练场景
- 基础场景默认就是 `case33_3min_final`
- baseline 统一关闭：
  - `transient_reward_enabled=False`
  - `extended_obs_enabled=False`
- 训练总步数统一是：`3_200_000`

课程学习阶段设置如下：

1. `0 ~ 1.0M`：无扰动（稳态学习）
2. `1.0M ~ 1.5M`：`load_add` 负值范围 `[-1.0, 0.0]`
3. `1.5M ~ 2.0M`：`load_add` 正值范围 `[0.0, 1.0]`
4. `2.0M ~ 3.2M`：`agent 0~5 outage`，每个 agent 各占一段

课程学习公共扰动参数：

- `min_trigger_step = 50`
- `disturbance_duration = 100`
- `trigger_prob = 0.004`
- `outage_reduction = 0.8`

这说明：

- 之前的 baseline 对比并不是在“自然场景”下做的
- 也不是在我们现在这种“固定单个 case study 工况”下做的
- 它们是在同一条 curriculum 训练场景线上换算法对比

---

## 10. 当前阶段的判断

截至目前，case33 上我们已经验证：

1. `load_rise only` 确实能把 `sgen4` 和 `sgen5` 一起拖入风险区。
2. `agent4 outage` 单独不够强。
3. `agent4 outage + load_rise` 没有比 `load_rise only` 更坏。
4. `agent5 outage + load_rise` 也没有比 `load_rise only` 更坏。

因此，当前更值得学习和借鉴的，是对方“课程学习分阶段加难度”的思路；而不是继续把更多 `agent outage` 机械叠到固定 case 上。

如果后续继续沿 case33 做训练工况，比较合理的方向是：

- 用 `load_add` 的阶段式难度递增，做一个 `curriculum-lite` 场景
- 或重新审视 outage 机制是否真的符合“物理故障”的语义


---

## 9. 2026-07-18：agent0 + agent4 action gain + load rise 续训入口

### 9.1 当前训练场景的实际配置

当前使用的场景文件仍是：

- `sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py`

但这个名字已经不能准确描述当前实际工况。用户后续手动调整后，当前等价于：

- `load_add_case33_mild`
  - `add_value_min=0.2`
  - `add_value_max=0.4`
- `agent0`
  - `outage_reduction=-2.0`
- `agent4`
  - `outage_reduction=-2.0`

注意：在 `mapdn_grid_playbook.py` 中，动作扰动实现是：

- `actions[agent_idx] = actions[agent_idx] * (1 - reduction)`

因此这里的 `-2.0` 实际不是传统 outage，而是把对应 agent 动作放大到 `3x`，更准确应理解为：

- `agent0 + agent4 action gain + load rise`

### 9.2 本次为了续训做的最小改动

为了从已有训练 checkpoint 继续训练，在课程学习版 MAPDN 环境里补了训练入口的 checkpoint 兼容：

- `packages/MMARL_custom/mmarl_custom/customized_envs/mapdn_transient_curriculum/entrypoint.py`

改动点：

- `TrainEntrypoint.__init__` 新增可选参数：
  - `checkpoint: CheckpointConfig | None = None`
- 并传给：
  - `super().__init__(experiment, checkpoint)`

这是最小底层兼容修复，不涉及环境逻辑修改。

### 9.3 新增的续训入口

新增目录：

- `sources/new_arch/runs/260718/mapdn_case33_agent0_agent4_action_gain_resume/`

其中：

- `common.py`
  - 固定训练/评估场景为当前复合工况
  - 指向已有 checkpoint：
    - `/root/2512-mmarl/sources/new_arch/results/260716/1601/58-045-mapdn/train/result/models`
- `train_1m.py`
  - 在上面 checkpoint 基础上继续训练 `1_000_000` 步

### 9.4 验证结果

已完成的验证：

1. `uv run ruff check --fix` 通过：
   - `common.py`
   - `train_1m.py`
   - `mapdn_transient_curriculum/entrypoint.py`
2. `uv run ty check` 通过：
   - 同上三文件
3. 最小 smoke 训练通过，确认：
   - 成功启动课程学习版 `MapdnTransientCurriculumEnv`
   - 成功进入训练循环
   - 成功应用 `LoadAdd=0.200 Mvar`
   - `Step 60` 触发 `agent0` 与 `agent4` 的 `-200%` 配置

日志中能看到类似输出：

- `LoadAdd=0.200 Mvar`
- `Outage(Agent0, -200%)`
- `Outage(Agent4, -200%)`
- `Step 60: 应用 Outage Agent0 (-200%)`
- `Step 60: 应用 Outage Agent4 (-200%)`

说明当前这套续训入口已经可正式使用。

### 9.5 正式训练命令

```bash
uv run python sources/new_arch/runs/260718/mapdn_case33_agent0_agent4_action_gain_resume/train_1m.py
```

这条命令会：

- 从 `260716/1601/58-045-mapdn/train/result/models` 继续训练
- 在当前 `agent0 + agent4 action gain + load rise` 复合场景上续训 `1M` 步

## 11. 第三工况落地情况（2026-07-19）

### 11.1 第三工况的最终口径

当前第三工况虽然沿用了目录名：

- `sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py`

但按实际参数，它已经不是单纯的 `agent4 outage`，而是一个复合工况：

- `case33_3min_final`
- `load_add_case33_mild`
  - `add_value_min=0.2`
  - `add_value_max=0.4`
- `agent0`
  - `outage_reduction=-2.0`
- `agent4`
  - `outage_reduction=-2.0`
- 扰动时间窗：
  - `trigger_step=60`
  - `restore_step=240`

因此更准确的描述应为：

- `agent0 + agent4 action gain + load rise`

这里的 `outage_reduction=-2.0` 在当前实现下表示动作放大到 `3x`，不是物理语义上的传统 outage。

### 11.2 第三工况的续训入口

续训目录：

- `sources/new_arch/runs/260718/mapdn_case33_agent0_agent4_action_gain_resume/`

关键文件：

- `common.py`
- `train_1m.py`

续训起点 checkpoint：

- `/root/2512-mmarl/sources/new_arch/results/260716/1601/58-045-mapdn/train/result/models`

正式训练命令：

```bash
uv run python sources/new_arch/runs/260718/mapdn_case33_agent0_agent4_action_gain_resume/train_1m.py
```

### 11.3 已落地的训练模型

本次第三工况训练后，当前已确认落地的模型目录有两份：

- `/root/2512-mmarl/sources/new_arch/results/260718/1700/51-660-mapdn/train/result/models`
- `/root/2512-mmarl/sources/new_arch/results/260718/1708/14-733-mapdn/train/result/models`

其中后者：

- `/root/2512-mmarl/sources/new_arch/results/260718/1708/14-733-mapdn/train/result/models`

已经被用于当前第三工况评估，用户反馈“效果还可以”，因此可以先把它视为当前阶段的主用模型落点。

### 11.4 当前第三工况模型的评估命令

若直接在当前第三工况上评估这份模型，可使用：

```bash
uv run python sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py checkpoint.path=/root/2512-mmarl/sources/new_arch/results/260718/1708/14-733-mapdn/train/result/models
```

若需要同时导出 `sgen` 诊断，则使用：

```bash
uv run python sources/new_arch/runs/260716/mapdn_case33_agent4_outage/config.py checkpoint.path=/root/2512-mmarl/sources/new_arch/results/260718/1708/14-733-mapdn/train/result/models export_sgen_diag=true
```

### 11.5 当前阶段结论

到 2026-07-19 为止，第三工况已经完成了从“场景探索”到“可续训、可评估、可落地模型”的闭环：

- 场景已固定到 `agent0 + agent4 action gain + load rise`
- 续训链路已打通
- 训练模型已产出
- 当前可优先使用 `1708/14-733-mapdn` 这份模型继续做对比评估和后续诊断
