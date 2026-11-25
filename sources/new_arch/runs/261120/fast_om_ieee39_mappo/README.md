# Fast-OM IEEE39 MAPPO 单场景训练

首轮使用 `GRID39-A10` 的 39 母线和 10 台 VSG。每回合从原版后端的零状态启动，10 秒时在 31 号母线投入三相接地故障，10.05 秒发出切除命令。各相触点按电流过零实际断开。回合上限为 20 秒，每 10 ms 决策一次。常规积分步长为 1 ms，故障触点附近由后端切至 100 μs。 [场景参数](scenario.json)

## 调用关系

`config.py` 管理实验参数、输出路径和命令拼装。跟踪奖励直接调用 Fast-OM 的 `vsg_bench.train_mappo`。两组回稳奖励由同目录的 `train_reward.py` 在独立训练进程中接入同一训练器。共享 actor 为每台 VSG 生成两维连续动作，集中 critic 使用全网状态。三组都使用基础观测和原有 M/D 动作映射。 [实验奖励入口](train_reward.py) · [Fast-OM 训练器](../../../../../packages/fast-om/vsg_bench/train_mappo.py)

## 奖励设计

### 频率跟踪 `mappo_tracking`

团队在第 $t$ 步获得

```text
e_i = f_i(t) - 60 Hz
RoCoF_i = [f_i(t) - f_i(t-1)] / Δt

r_t = -Σ_i [α(|e_i|) × e_i² + 5 × RoCoF_i²] - 1[失败]
```

求和只包含后继状态中在运行的设备。四档权重为 100、1000、1500、2000，分别对应绝对频差小于 0.1 Hz、0.1 至小于 0.2 Hz、0.2 至小于 0.3 Hz、以及至少 0.3 Hz。每台设备的代价与已有 Fast-OM 本地 IPPO 相同。这里将代价求和形成一个团队回报，沿用 MAPDN 将各节点运行代价汇总为团队目标的思路。MAPDN 的原始代价包括母线电压屏障及线路损耗或无功代价。 [Fast-OM 频率跟踪奖励](../../../../../packages/fast-om/vsg_bench/features.py) · [本地 IPPO 奖励](../../../../../packages/fast-om/vsg_bench/ippo.py) · [MAPDN 奖励](../../../../../packages/MAPDN/mapdn/environments/var_voltage_control/voltage_control_env.py)

### 频率回稳 `mappo_frequency_recovery`

每步取所有运行 VSG 中最大的绝对频差，以 0.05 Hz 归一化，乘决策间隔累计为偏差代价。只要过去 2 秒窗口内任一运行 VSG 达到或超过 0.05 Hz，额外按每秒 1 扣除回稳区外时长。频率冲击和跌落由同一个绝对偏差量反映，冻结评估仍分别报告实际峰值和谷值。最大机间频差、频率峰峰值和相角变化仍参与 Fast-OM 原有的到期回稳判据。

### 频率回稳加 RoCoF `mappo_frequency_recovery_rocof`

在频率回稳奖励上，追加 100 ms 后向窗口内的最大绝对 RoCoF 代价。用 0.5 Hz/s 归一化，初始权重设为 0.2，窗口积满后开始计算。0.5 Hz/s 对应 100 ms 内变化 0.05 Hz。第二、三组的其余项完全相同，比较它们可检验加入这项 RoCoF 代价的效果。

```text
每步奖励 = -Δt × (最大绝对频差 / 0.05 Hz + 1[2 秒窗口内未达到频带要求]
                  + w × 最大绝对 RoCoF / 0.5 Hz/s) - 1[失败]
第二组 w = 0，第三组 w = 0.2
```

三组共享失步、到期未切除故障或未回稳的失败判据，失败扣分均为 1。训练回报用于检查各自的学习过程，跨组比较使用下述冻结评估。 [终止逻辑](../../../../../packages/fast-om/vsg_bench/train_mappo.py)

## 运行

在任意目录预览下层命令。使用 `--project` 显式选择 `2605-work2` 的环境，使用绝对路径定位实验入口。预览无需故障矩阵或 OpenModelica。

```bash
uv run --project /root/2605-work2 --no-sync python \
  /root/2605-work2/sources/new_arch/runs/261120/fast_om_ieee39_mappo/config.py --dry-run
```

原版 39 母线 Python 后端需要 8 套触点组合的故障矩阵。若尚未生成，请在有 `omc` 和 Modelica 标准库 4.1.0 的环境下，使用 Fast-OM 自带的导出入口。导出生成的构建文件位于 `packages/fast-om/openmodelica_vsg/build/marl_fault/`。

```bash
cd /root/2605-work2/packages/fast-om
PYTHONDONTWRITEBYTECODE=1 uv run --no-sync python -m openmodelica_vsg.marl.build_fault
cd ../..
```

矩阵就绪后，复制下列完整代码块启动三组训练。

```bash
work2_run=/root/2605-work2/sources/new_arch/runs/261120/fast_om_ieee39_mappo/config.py

uv run --project /root/2605-work2 --no-sync python "$work2_run" \
  --method mappo_tracking --steps 100800 --seed 7

uv run --project /root/2605-work2 --no-sync python "$work2_run" \
  --method mappo_frequency_recovery --steps 100800 --seed 7

uv run --project /root/2605-work2 --no-sync python "$work2_run" \
  --method mappo_frequency_recovery_rocof --steps 100800 --seed 7
```

`--steps` 以联合环境步计。默认每 128 步更新，隐藏层宽度为 64，折扣因子为 0.99。每次运行在 `sources/new_arch/results/261120/fast_om_ieee39_mappo/` 下按奖励方法、种子和时间建立独立目录。回稳变体的实际方法与系数存于 `resolved_config.json` 和检查点的 `modeling.training_reward`，Fast-OM 外层方法标识沿用冻结评估识别的 `mappo_tracking`。当前 Python 39 版检查点用于冻结评估，其训练器未提供该后端的精确续训。

## 同场景冻结比较

用同一场景对三个检查点分别做确定性评估，并按是否失步、能否回稳、冲击峰值、跌落深度、恢复时间和累计偏差比较。RoCoF 单列，同时记录 20 ms 和 100 ms 两种计算窗口。频率指标可从 `result.json` 取额定频差峰值、频率谷值、持续回稳时间和积分绝对偏差。比较故障投入后的完整冲击或逐节点电压跌落时，使用 `signals.npz` 中从故障投入前开始记录的时序。内置频率汇总默认从实际切除开始，逐点峰值按相同时间窗和采样间隔计算。 [冻结评估入口](../../../../../packages/fast-om/vsg_bench/evaluate.py) · [指标计算](../../../../../packages/fast-om/vsg_bench/metrics.py)

## RoleFit 冻结闭环

运行三个模块串联的 rollout。脚本从当前电气状态读取各台 VSG 的频率、相对机群的频差和相角变化，以及上一控制步的 M/D 倍率与上调余量。角色规则输出 `primary`、`support_candidate` 和 `limited`。其中 `support_candidate` 只记录候选，实际支撑作用可用后续干预实验检验。模式规则读取这组角色和全网频差、当前故障触点状态，再给全队选一个模式。默认每 50 ms 重算一次，实际故障状态变化也立即重算。切换后一般至少驻留 200 ms，进入稳定化模式可以立即执行。三个策略共用一个连续的观测历史和 M/D 平滑状态。 [闭环入口](rolefit_rollout.py)

| 模式 | 临时占用的检查点 |
| --- | --- |
| `balanced` | 频率跟踪 `mappo_tracking` |
| `redistribution` | 频率回稳 `mappo_frequency_recovery` |
| `stabilization` | 频率回稳加 RoCoF `mappo_frequency_recovery_rocof` |

默认自动定位三套已完成权重。可用 `--balanced-checkpoint`、`--redistribution-checkpoint` 和 `--stabilization-checkpoint` 显式指定。当前权重均来自同一训练工况。API 的两个替换入口是 `DecisionProviders.roles` 和 `DecisionProviders.mode`，默认指向本地规则，无需 API Key。

```bash
uv run --project /root/2605-work2 --no-sync python \
  /root/2605-work2/sources/new_arch/runs/261120/fast_om_ieee39_mappo/rolefit_rollout.py \
  --case bus31_50ms
```

可用 `--case normal` 或 `--case bus16_50ms` 切换工况。16 号母线沿用已导出的评估矩阵。默认结果写到 `sources/new_arch/results/261120/fast_om_ieee39_mappo/rolefit_rollout/`。每次独立保存 `decisions.jsonl`（证据、角色、建议和实际模式）、`signals.npz`（逐步 M/D、模式及电气轨迹）和 `result.json`（切换统计、检查点哈希与回稳指标）。
