# SUMO 3×3 baseline、阶段切换比较与 HASAC 进展汇总

日期：2026-07-25

## 目标与范围

本轮围绕 SUMO 3×3 路网完成三件事：

1. 补齐可横向比较的 HAPPO / HASAC 自然车流 baseline。
2. 扩展 LLM stage-switch compare runner，以比较 MAPPO、HAPPO 与 LLM 阶段切换方法。
3. 讨论并实现更有区分度的交通拥堵结果展示，同时保留已有 SUMO 评估指标口径。

## 3×3 自然车流 baseline

共同环境设定：

- 路网：`3x3Grid2lanes.net.xml`
- 路线：`routes14000.rou.xml`
- 团队奖励：`pressure`
- `delta_time=30`，每回合 99 个控制步
- 无 surge、lane close、路口动作延迟等 playbook 扰动
- 关闭 transient reward 与扩展观察

### HAPPO

训练入口：

- `sources/new_arch/runs/260723/sumo_3x3_baseline/happo_baseline.py`

已修正配置继承导致的算法误识别：`HAPPOTrainAlgoConfig.algo_id` 显式为 `AlgoId.HAPPO`。

最终可用 checkpoint：

```text
/root/2512-mmarl/sources/new_arch/results/260723/1538/45-970-sumo/train/result/models
```

训练总规模约 2M environment steps。该地址已记录到：

- `notes/260715-sumo-fault-scenario-summary.md`

早期 200k checkpoint 的无扰动评估参考值：

- `waiting_time_avg ≈ 22.55`
- `queue_length_avg ≈ 1.006`
- `average_speed_avg ≈ 3.996`
- `system_total_waiting_time_avg ≈ 1822.89`

### HASAC

训练入口：

- `sources/new_arch/runs/260723/sumo_3x3_baseline/hasac_baseline.py`

为降低 off-policy 更新与评估成本，配置已改为：

- `batch_size=256`
- `buffer_size=20_000`
- `n_step=3`
- `warmup_steps=10_000`
- `train_interval=50`
- `update_per_train=1`
- `eval_interval=2_500`
- `eval_episodes=8`
- `n_rollout_threads=8`

说明：`eval_interval` 的单位是向量环境 step；旧设置 `eval_interval=10` 配合 8 个 rollout thread，会在 warmup 后极频繁触发 40 episode SUMO 评估，因此训练速度骤降。

最新完成运行：

```text
/root/2512-mmarl/sources/new_arch/results/260725/1532/52-723-sumo/train/result
```

该运行到达 210k（200k 训练预算 + 10k warmup），但 `models/` 为空，没有可评估或续训的 checkpoint。

W&B 对应 run：

```text
snowphia2/mmarl-sumo-3x3-baseline/re6bk98d
```

W&B 在结束时上传了 `models/` artifact，但目录在上传前已为空，未包含 actor / critic 权重，因此不能从 W&B 恢复。W&B 保存的是标量日志、配置及空目录 artifact，不会自动保存内存中的 PyTorch 参数。

当前工作区的 off-policy runner 已尝试加入：首次评估保存 best、训练结束保存 `models/final/`。但上述 HASAC 运行的日志没有出现 `New best eval` 或模型保存记录，实际运行没有产生权重。后续应先做短训练验证以下文件确实生成，再开展长训练：

```text
models/actor_agent0.pt
models/critic_agent.pt
models/final/actor_agent0.pt
```

普通 HASAC checkpoint 不保存 replay buffer 或 optimizer 状态；即便 checkpoint 可用，续训也只能恢复 actor / critic 权重，需要重新 warmup 填充 replay buffer。

## LLM stage-switch compare runner

主 runner：

- `scripts/sumo/sumo_llm_stage_switched_compare_runner.py`

当前比较设计：

- 默认静态方法：`static_baseline`（MAPPO）、`static_happo`
- `static_single` / `static_double` 保留为显式可选项，默认不运行
- LLM 方法默认包含 `gpt-5.6-sol`、`kimi-k3`、`claude-sonnet-5`、`claude-opus-4-8`
- 支持 `--skip-stage-switched` 跳过人工切换
- HAPPO 使用自己的 checkpoint 填入未使用 stage slot，实际 rollout 仅调用 HAPPO baseline actor，避免加载 MAPPO stage actor

可编辑运行配置：

- `sources/new_arch/runs/260725/sumo_stage_switch_compare/config.py`

该配置集中管理：checkpoint、静态方法、LLM、三阶段场景、LLM 调度、输出目录、拥堵指标阈值。已修正启动方式为模块模式：

```bash
uv run python sources/new_arch/runs/260725/sumo_stage_switch_compare/config.py
```

内部以：

```text
python -m scripts.sumo.sumo_llm_stage_switched_compare_runner
```

启动，避免直接运行 `scripts/...py` 时发生 `ModuleNotFoundError: No module named scripts`。

## SUMO 指标口径

### 已有系统级指标：必须原样保留

历史评估文件：

- `sources/new_arch/results/260723/1529/10-681-sumo/eval/result/metrics.json`

其中的字段：

```text
system_total_waiting_time > 500
system_total_waiting_time > 1000
...
system_total_waiting_time > 5000
```

由现有 `SystemTotalWaitingTimeMetric` 及 `statistics_dicts(..., choices=[..., "freq_larger_than"])` 产生。

准确含义：在一个 episode 的控制步序列中，`system_total_waiting_time` 超过阈值的控制步数。`system_total_waiting_time` 本身是当前系统所有车辆等待时间的总和。

例如该历史评估的平均结果：

```text
system_total_waiting_time > 2500: 44.75
system_total_waiting_time_cnt: 198
```

表示平均每个 thread 的 198 个统计控制步中，有 44.75 步系统总等待时间超过 2500；它不是“44.75 辆车”。

用户要求：这组原始数值必须保留，不能擅自改成百分比。

### 新讨论的车辆级指标

为区分 baseline 与 LLM 切换策略，讨论过两项新增指标：

1. 成功率：多 episode 中，堵车车辆数量不超过阈值的 episode 占比。
2. 低等待车辆比例：单个 episode 内，峰值等待低于阈值（暂定 500 秒）的唯一车辆比例。

这两项才使用百分比。

当前 compare 采集代码曾加入：

- 每控制步读取当前车辆的 `getWaitingTime`
- 记录每辆出现过车辆的峰值等待
- 统计等待超过阈值的当前车辆数

实际输出 `outputs/sumo_stage_switch_compare/260725-180347/` 显示阈值 500 秒没有区分度：两种方法均显示 `vehicles < wait threshold = 0%` 与 `peak congested cars = 0`。因此在未用数据重新选定合理单车阈值之前，不应将这两项作为最终结论。

## 当前 compare 输出与待收尾事项

最近 compare 输出：

- `outputs/sumo_stage_switch_compare/260725-180347/batch_summary.md`

已确认该输出的原始系统阈值数据仍存在于每个方法的：

- `summary.json`
- `episode_metrics.csv`

但 batch Markdown 的展示在修改期间曾被错误换算为百分比。最终要求是：

- 保留 `system_total_waiting_time > 500` 到 `>5000` 的原始控制步数；
- 新增的成功率、车辆比例才以百分比展示；
- 直接复用现有 SUMO Metric 的字段，不重新定义或换算原指标。

注意：在文档生成时，`scripts/sumo/sumo_llm_stage_switched_compare_runner.py` 正处于一次被中断的展示修复之后，阈值展示代码需要再运行 Ruff / Ty 并确认无残留函数名后才可作为最终版本使用。

## 建议后续顺序

1. 修复并验证 HASAC checkpoint 保存：短训练后检查 best 与 final `.pt` 文件，再启动长训练。
2. 修复 compare runner 的阈值表展示：直接显示已有 `system_total_waiting_time > N` 原始控制步数。
3. 只在保留系统级指标的前提下，重新基于多方法、多 episode 数据选择单车级等待阈值与成功阈值。
4. HASAC 生成可用 3×3 checkpoint 后，将其作为独立静态 baseline 加入 runner；不要与 MAPPO single/double stage checkpoint 混用。
