# Fast-OM接口、输入输出与真实样例

日期：2026-11-01。依据本地源码和10月28日已保存运行数据整理。本轮没有运行新仿真、没有训练或修改Fast-OM代码。

## 1. 先分清当前实际使用哪条路径

本机此前运行的是：

```text
场景JSON → ScenarioSpec
                 ↓
       ElectricalBackend（Python）
          reset / advance → 物理信号dict
                 ↓
       ModelingState → actor观测、critic状态
                 ↓
       MAPPOPolicy.act → 归一化动作
                 ↓
       RelativeActionAdapter → 实际M、D
                 ↓
       ElectricalBackend.advance → 下一状态
                 ↓
       奖励、结束判断、轨迹、训练更新或冻结评估
```

这是Fast-OM自带训练入口在组合接口，不是MMARL/HARL的环境六元组。仓库另有旧FaultEnv包装，返回格式和观测定义不同，不能混用。

## 2. 配置接口：ScenarioSpec

源码：`packages/fast-om/vsg_bench/specs.py`。

- `ScenarioSpec.read(path)`：读JSON并验证。
- `ScenarioSpec.from_dict(value)`：从字典构造。
- `to_dict()`：导出配置。
- `digest / physical_digest / split_digest`：记录场景及不同用途的标识。

主要输入：

| 字段 | 含义 | 已运行场景中的实际设置 |
|---|---|---|
| map_id | 电网地图 | GRID118-A54，118母线、54可控VSG |
| events | 扰动列表 | 母线59在0.2秒投入10MW名义恒阻抗负荷，0.4秒撤回 |
| task.mode | 任务目标 | synchronize，同步任务 |
| task.end_s | 回合终点 | 1秒 |
| task.confirmation_s | 判定窗口 | 0.2秒 |
| decision_s | 联合决策间隔 | 0.01秒 |
| integration_s | 电气积分步长 | 0.001秒 |
| initialization | 初始化方式 | map_default |

时间均为仿真秒。1个完整回合100次联合决策，约1000个基础积分小步；事件边界还可细分推进。此前64步短训练仅推进到0.64秒，没有走完1秒回合。

事件类型声明包含三相短路、恒阻抗负荷变化、电源功率设定、线路退出、电源退出，以及风机退出/功率变化。不同地图与后端支持不同组合，构造与能力校验可能拒绝不支持的场景；字段存在不等于所有后端均支持。

target也不是统一编号：负荷/电源事件使用相应母线，线路事件用一基支路索引，风机事件用一基设备索引。具体按EventSpec及所选后端验证。

## 3. 电气后端接口

源码：`vsg_bench/backends.py`；底层118模型为`openmodelica_vsg/ieee118/plant.py`，事件扩展为`vsg_bench/events118.py`。

```python
backend = ElectricalBackend(spec, n_envs=1)
signals = backend.reset()
signals_next = backend.advance(parameters)
events = backend.event_log()
```

`N`为并行仿真数量；当前benchmark MAPPO主循环和ModelingState按单环境使用，不能仅把N调大就认为整个训练器已经支持并行。

### advance输入

`parameters`为`[N, A, 2]`数组，IEEE118单环境实际为`[1,54,2]`。最后两维按`[M,D]`排列，是控制器使用的实际模型参数，不是归一化动作。

后端还提供：`n_agents`、`n_sources`、`control_indices`、`baseline`、`active_agents`、`voltage_base_v`。混合电源地图中可监测电源数与可控智能体数可能不同，应通过control_indices映射，不能假定逐槽一致。IEEE118当前二者均为54。

### reset/advance输出

| signals字段 | IEEE118单环境形状 | 含义与单位 |
|---|---|---|
| time | [1] | 物理时间，秒 |
| frequency | [1,54] | 电源频率，Hz；当前基准60Hz |
| theta | [1,54] | 电源角度，rad，包含随时间旋转的角度；不是直接包裹到±π的相角差 |
| power | [1,54] | 电源有功功率，W |
| voltage | [1,118] | 母线电压幅值代理量，V |
| source_voltage | [1,54] | VSG所在母线的同口径电压，V |
| source_current_rms_a | [1,54] | 后端按三相瞬时量计算的RMS式电流，A，不是额外一周波窗口RMS |
| source_current_peak_a | [1,54] | 当前三相绝对电流最大值，A |
| fault_active | [1] | 短路故障标志；负荷投入时它仍可能是False |
| active_agents | [1,54] | 当前电源是否运行的布尔掩码 |

`voltage`来自当前三相值的幅值计算，结果文件也称voltage_proxy，不把它解释成已经做过标准周波测量的电压真值。

## 4. 动作接口：神经网络输出怎样成为M、D

源码：`vsg_bench/controllers.py`。

- `FixedController.parameters(baseline, n_envs)`：返回固定M/D，可指定相对基准的倍数。
- `RelativeActionAdapter.apply(action)`：将策略动作转换成M/D。
- `AdaptiveBenchController.bind(...).parameters(signals)`：基于频率与RoCoF的自定义反馈基线，与学习策略是不同控制器。

策略动作形状同样为`[N,A,2]`，但两个数分别是M和D的归一化调节量，范围为[-1,1]。默认变换为：

```text
command_next = command + 0.2 * (clip(action,-1,1) - command)
M = M_base * 4 ** command_next[...,0]
D = D_base * 4 ** command_next[...,1]
```

因此“网络动作”“平滑后的command”“实际M/D”是三个不同对象。默认允许的模型参数范围为各自基准的0.25至4倍，单步仍受平滑限制。IEEE118本次基准为M=0.02、D=0.2，对应范围M为0.005–0.08、D为0.05–0.8。

M、D在模型的公共归一化基准与控制方程下定义，不直接标作未经换算的SI机械惯量与阻尼。设备退出后，后端和学习掩码还会限制其控制作用。

## 5. 观测与状态接口：ModelingState

源码：`vsg_bench/modeling.py`。

```python
builder = ModelingState(backend, modeling_config)
obs, state = builder.observe(signals, adapter.command)
```

已运行短训练为`mappo_stab + common_causal`：

- actor输入obs：`[1,54,7175]`。
- critic输入state：`[1,7651]`。
- 54个actor槽位共享一套actor网络，每个槽位携带自身ID。
- 一套集中critic输出一个团队价值。
- common_causal给每个actor相同的全网电源历史与当前条件；不能称为本地信息独立PPO。

actor的7175维组成：

| 组成 | 维数 | 内容 |
|---|---:|---|
| 本机物理与控制特征 | 10 | 见下面顺序 |
| 智能体one-hot ID | 54 | agent0–53 |
| 全网因果历史与当前条件 | 7109 | 43×164历史槽＋54个当前运行标志＋3个条件量 |
| STAB摘要 | 2 | d和delta_d |

10个基础特征按源码顺序为：

1. `(本机频率−60)/2`。
2. `(本机频率−当前运行电源平均频率)/0.1`。
3. 相对运行电源平均角度的sin。
4. 同一相对角度的cos。
5. 本机功率/1e9。
6. 本机母线电压/电压基准，本次22000V。
7. 当前M平滑command。
8. 当前D平滑command。
9. 当前时间/任务时间尺度。
10. 剩余时间/任务时间尺度。

历史每个槽164维：有效标志1、相对时间1、54频率、54相对角度、54运行标志。历史长度由0.2秒确认窗口＋0.2秒偏差窗口＋0.01秒决策周期得到0.41秒，再按实现预留至43个槽；早期不足部分左侧补零。3个条件量为当前已生效的负荷变化量、电源功率变化量和短路标志，不包含未来事件时刻。

critic是54×10个基础特征＋7111维公共历史/条件/摘要，即7651维，不是把54份actor观测直接拼接。

其他设置的尺寸不同：legacy/base为每actor64维、critic540维；legacy/stab在当前context_version=1下为69维、545维。即使legacy/base的基础特征也包含全网均值，不能仅因维度较小就称为严格纯本地观测。

## 6. 策略接口

源码：`openmodelica_vsg/marl/mappo.py`、`vsg_bench/algorithms/mappo.py`。

```python
actions, raw_actions, logprobs, values = policy.act(obs_tensor, state_tensor)
```

| 返回值 | 本次单环境形状 | 含义 |
|---|---|---|
| actions | [1,54,2] | tanh后的归一化动作，送动作适配器 |
| raw_actions | [1,54,2] | tanh前采样量，用于训练概率计算 |
| logprobs | [1,54] | 每agent动作对数概率 |
| values | [1] | 团队价值估计 |

冻结接口为`vsg_bench/policy.py`中的`FrozenPolicy(checkpoint, backend)`，其`parameters(signals)`直接返回实际M/D，内部包含观测构造、确定性推理与动作平滑。加载时检查地图、控制器数量、映射和决策周期，不创建训练优化器。

其他自带方法还有kang_ppo_adapted与yang_sac_adapted；前者基本观测3维，后者目前7维、含固定环形邻居的频率和RoCoF。环形邻接不等于电气拓扑，也不是已经模拟的延迟通信网络。

## 7. 奖励、终止与评价

本次mappo_stab奖励由`ModelingState.reward(...)`与`features.PotentialReward`计算，输出形状[1]，是团队奖励，并非54个独立本地奖励。

```text
Phi(d) = -d/(d+scale)，本次scale=1
r = -异常标志*实际步长
    + gamma*Phi(d_next) - Phi(d_before)
    - failure_penalty*失败标志
```

终止时后继势函数置0。本次gamma=0.99、失败惩罚1。d基于任务阈值归一化后的最坏偏差超限量，在时间窗口上求RMS；同步、振荡、相对角变化均参与，rated_frequency任务另计额定频率偏差。

训练器判断失步、安全越界或到达任务终点时结束；到期未恢复也可判为失败。安全阈值未配置的部分不会自动变成强制保护。单次rollout收集满8步只意味着更新网络，不意味着物理回合结束。

评价接口：

```python
evaluate(spec, controller, output, checkpoint=None,
         native_fmu=None, electrical_backend='python', envpool_threads=1)
```

返回指标dict，保存原始signals.npz及result.json。主要包括频率极值、频差、积分误差、RoCoF、异常时间、恢复时间、生存与恢复标志、电压/电流指标和事件记录。

## 8. 后端与旧环境包装要分开

| 路径 | 接口与定位 | 本机进展 |
|---|---|---|
| ElectricalBackend | Python reset/advance，返回物理信号 | 已运行IEEE118 |
| native_backend/EnvPoolElectricalBackend | 选择C++并行后端，也提供reset/advance | 本机此前构建未跑通，本轮未重新构建 |
| FMUBackend118 | 通过FMU推进，提供reset/observe/advance/close | 本机此前未完成OpenModelica独立核验 |
| ieee118.env.FaultEnv | 旧RL环境，step返回obs,state,reward,terminated,truncated,info | 另一路训练接口，本次短训练没有使用 |

旧FaultEnv在54机时obs为[环境数,54,65]，state为[环境数,594]；动作仍是[环境数,54,2]，但奖励是其自身的生存/恢复定义。不能把这些尺寸与7175/7651混用，也不能直接当作HARL环境返回值。

## 9. 真实数据样例

来源：`outputs-2609/261028/fast_om_mappo_smoke64/checkpoint.pt`及`fast_om_mappo_frozen/signals.npz`。完整索引、哈希、映射及数字见[样例JSON](assets/fast-om-interfaces/real-interface-sample.json)。[完整观测、critic状态及动作数组](assets/fast-om-interfaces/checkpoint-t064.npz)从检查点直接导出，不是示意数据。

冻结评价0.3000000000000002秒、agent0/母线1：

```json
{
  "frequency_hz": 59.9999971574289,
  "theta_rad": 113.28891553194673,
  "power_w": 6303.1226145432665,
  "source_bus_voltage_v": 21010.008932195797,
  "source_current_rms_a": 85.32632020513296,
  "fault_active": false,
  "active": true
}
```

另一个真实记录为短训练检查点0.6400000000000005秒的agent0：

```json
{
  "smoothed_command": [0.0765930086533798, -0.0875469115257354],
  "applied_M_D": [0.022240450590722993, 0.1771419833387439]
}
```

二者来自不同运行，不混成一次调用。已核对检查点中54台设备的实际M/D均等于baseline×4**command。

agent索引按电源顺序，不等于母线号：前几个agent0→母线1、agent1→母线4、agent2→母线6、agent3→母线8。JSON保存完整54个映射。

## 10. 后续接入MMARL与预测模块需要什么

建议只增加适配层，保留现有电气求解器：reset构造观测和共享状态；step接收连续动作，经动作适配器推进，再计算奖励、结束标志与infos。HARL期望的六元组与Fast-OM当前接口不同，需明确转换，连续动作不照搬SUMO离散相位掩码。

需要先选清信息范围：继续使用现有全网历史，还是设计局部/邻居/延迟观测；不能直接把7175维输入标为独立本地学习。扰动时刻是环境配置，不等于允许给actor提供未来时间表。

后续预测器应读取许可的测量或延迟数据，再输出状态估计或候选动作评估；不应直接修改求解器隐藏电气状态来伪造补偿。

源码已有`electrical_state/restore_electrical_state`，可作为分支推演的基础；完整恢复还涉及动作平滑状态和观测历史。它目前主要用于checkpoint恢复，本轮没有验证成可直接调用的多动作推演API。

电网当前决策间隔10毫秒，与SUMO的10秒不同。未来延迟和API耗时必须按电网时间尺度重新定义，不能直接照搬交通的一分钟延迟。
