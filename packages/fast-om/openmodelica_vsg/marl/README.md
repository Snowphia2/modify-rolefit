# 历史 MARL 环境的当前适用范围
2026-10-09 源模型 Mask 参数修正后，历史 `env.py` / `train.py` 仍使用统一 M=0.02、D=0.2 的负荷动作基线与暖启动。短路系统使用独立 `fault_plant.py` / `fault_env.py` / `train_fault.py`，采用逐机基线、完整零状态启动和故障拓扑，见[短路运行说明](FAULT_README.md)。历史负荷权重不用于新任务。

# 十 VSG 联合控制实验

　　本目录包含十个 VSG 同时调整控制器参数的研究实现。一次联合环境步由十个 agent 各提交一对动作组成。首轮已完成 100000 个联合环境步，相当于 1000000 个 agent 动作步。32 个环境槽循环配置 300%、400%、500% 三种 Bus 8 名义负荷增幅；各槽共享策略参数，保有独立的物理状态和回合历史。

## 模型与动作

　　`build_linear.py` 从 `modelica/VSG39` 导出三个负荷增幅在扰动前、扰动后的六组电气矩阵。每组保留 282 个电气状态，没有执行状态降阶。`plant.py` 另行积分十个 VSG 的频率及相角，共 20 个控制器状态。电源三相正弦电压及测量功率的乘积在 Python 中计算，控制器与电气网络按物理时间步耦合。这里的“全状态”指保留导出模型的电气状态；六组矩阵对应固定拓扑与工作点，仍须通过与原生 OpenModelica 轨迹的逐项比较确认数值近似范围。

　　每个 agent 的两个动作经过双曲正切约束在 $[-1,1]$，随后用系数 $0.2$ 平滑为控制命令 $u_M,u_D$。控制参数按 $M=0.02\,4^{u_M}$ 和 $D=0.2\,4^{u_D}$ 映射，范围分别为 $[0.005,0.08]$ 和 $[0.05,0.8]$。这里的 $M$、$D$ 是当前 VSG 控制方程中的归一化惯量、阻尼系数，不能解释成机械转动惯量的 $\mathrm{kg\,m^2}$ 或未经换算的物理阻尼。

　　每个负荷工况先在扰动前运行 20 秒，所得状态按工况和源码、积分设置缓存。每次重置恢复该状态。负荷在回合开始时接入，随后观察 20 秒。策略决策间隔为 $0.01\,\mathrm{s}$。首轮训练使用 $1\,\mathrm{ms}$ 子步，每个决策执行 10 个子步。`plant.py` 默认使用 `harmonic_foh`，按解析形式积分 60 Hz 载波，并对慢变包络插值；另保留 `foh` 和 `tustin` 供对照。三个固定 JD 场景通过原生轨迹核对。400% 训练后策略另通过 100 微秒复核。命令行未指定子步时仍采用 100 微秒；复现首轮设置时使用下方显式参数。

## 策略、观测与奖励

　　策略采用参数共享的连续动作 actor，每个 agent 接收 28 维局部观测，其中包含自身电气量、相对相角、已执行命令、GD 信号和身份编码。集中 critic 接收 321 维全局状态，对每个联合转移输出一个团队价值。PPO 更新对每个 agent 的两维动作计算经 `tanh` 修正的对数概率，并以同一个团队优势更新共享 actor。算法结构参考 [CleanRL 的 PPO 实现](https://docs.cleanrl.dev/rl-algorithms/ppo/)和[官方 MAPPO 实现](https://github.com/marlbenchmark/on-policy)；本目录的代码是针对当前环境的独立实现。

　　`reward.py` 移植了本地 MAPDN-GD 稳定信号计算器的相位加权公式。原文件为 `/root/autodl-tmp/proj/26-mmarl/packages/MMARL_custom/mmarl_custom/stability_signal/signal.py`，核对时 SHA-256 为 `c6aeda6672e5e375d39577616c3fdfcdbcd74d36f986c388dde7476b1620048b`。本实验将输入改为十机频差 $y=\Delta f/0.01\,\mathrm{Hz}$，稳定中心为零，死区半径为一。最近 20 帧误差分成前后两半计算 RMS，得到偏离量 $d$ 和对数增长量 $g$；稳定、暂态、崩溃三相位概率加权各自的惩罚。频差持续不超过 $0.01\,\mathrm{Hz}$ 时，GD 原始奖励为零。

　　该奖励属于 **GD 公式对十 VSG 频差的适配**。当前首轮训练没有加入原版 MAPDN 的静态母线电压奖励或 PV 无功成本；因此这里的团队奖励不能称为“原版 MAPDN 总奖励”。环境将 GD 原始奖励除以 100，并限制在 $[-1,0]$。真实物理终止另用折扣最坏剩余尾项替换当步奖励，以免策略通过提前结束回合回避后续负奖励。原始 GD 奖励与训练奖励分别记录，比较实验时应说明所用口径。

## 终止与计数

　　相对相角相对回合起点达到 $2\pi$ 弧度时，回合按失步终止。任一机组频率偏离 $60\,\mathrm{Hz}$ 超过 $3\,\mathrm{Hz}$ 时也立即终止。机间频差超过 $2\,\mathrm{Hz}$，或任一母线电压低于自身扰动前基线的 $0.2$，并连续持续 $0.1\,\mathrm{s}$ 时终止。非有限求解输出构成无效转移；训练入口在其进入 PPO 更新前中止运行并写出问题槽位。达到 20 秒上限属于时间截断，GAE 在该边界使用重置前末状态的价值估计，并阻断跨回合递推。

　　训练入口以环境槽数累计联合环境步，默认 32 槽及 100000 步预算。十个 agent 在同一网络转移中同时决策，因此日志另列的 1000000 个 agent 动作步不能当作 1000000 次环境转移。`checkpoint.pt`、`progress.json`、逐回合记录及训练日志写入指定输出目录；是否达到预算和各负荷工况的结果，应以实际产物为准。

## 环境与运行

　　以下命令在项目根目录 `/root/autodl-tmp/proj_elc/261008-100-vsg` 执行。独立 Python 环境使用 `.venv-marl`。依赖版本固定于 `openmodelica_vsg/marl/requirements.lock`，其中 PyTorch 为 CPU 构建。矩阵导出还需要本机 OpenModelica；已有六组矩阵时，训练入口读取 `openmodelica_vsg/build/marl_linear/`。

```bash
uv venv .venv-marl --python .venv/bin/python
uv pip install --python .venv-marl/bin/python --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu -r openmodelica_vsg/marl/requirements.lock
.venv-marl/bin/python -m pytest -q openmodelica_vsg/tests/test_mappo.py openmodelica_vsg/tests/test_marl_reward.py openmodelica_vsg/tests/test_marl_env.py
```

　　验证程序读取已冻结的原生 OpenModelica 负荷阶跃轨迹，对频率、相角、功率及 Bus 8 电压进行同时间网格比较。该命令会执行物理仿真，不能视作快速单元测试。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.validate --method harmonic_foh --h 0.001 --dt 0.01 --output openmodelica_vsg/results/marl/validation_harmonic
```

　　完成模型验证后，可由训练入口运行目标预算。默认执行固定参数基线、初始策略和训练后策略的匹配评估；`--skip-evaluation` 用于仅运行训练流程。输出目录应单独指定并保留完整日志。

```bash
.venv-marl/bin/python -m openmodelica_vsg.marl.train --total-steps 100000 --num-envs 32 --integration-dt 0.001 --validation openmodelica_vsg/results/marl/validation_harmonic/h1000us.json --output openmodelica_vsg/results/marl/mappo_new_run
```

## 证据范围

　　首轮训练已完成。400% 工况在扰动后 13.51 秒达到本轮五秒窗回稳判据。500% 保持同步，但末窗相角漂移仍超出完整回稳阈值。300% 回稳时间由固定 JD 的 3.01 秒延长至 9.61 秒。当前结果限于单随机种子和这三个负荷场景；源 Simulink 尚未运行轨迹对照。结果、曲线和权重见[实验报告](../results/marl/mappo_100k/报告.md)。

　　训练入口核对验证报告、积分步长、三种负荷场景和源码哈希。验证结果不满足门槛时，入口退出。当前验证报告默认路径为 `results/marl/validation_harmonic/h100us.json`。

　　已有结果目录受覆盖保护。新运行使用新的 `--output` 目录。首次生成电路矩阵的入口为 `.venv-marl/bin/python -m openmodelica_vsg.marl.build_linear`。更改模型或控制方程后，必须重新生成适用产物并核对验证报告。
