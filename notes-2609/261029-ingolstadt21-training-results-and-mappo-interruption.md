# Ingolstadt21 IPPO成果与MAPPO中断分析

2026-10-29。读取用户训练结果并复算轨迹、日志、权重；未重启正式训练。

## IPPO已经形成可用训练成果

- 正式run：`outputs-2609/261028/ingolstadt21_ippo_dtde/261028/1847/20-351-sumo/train/result/`。
- 完成100800累计环境步、70次更新，280条完整训练轨迹、14条评估轨迹，共294条。
- 全部轨迹均为360决策步、21路口、57600–61200秒，队列数据有限，物理时间间隔10秒。
- 14条评估轨迹的`queued[1:].sum()`与对应progress回报匹配。
- 最佳检查点为最后100800步，根models与models/latest均存在；保存21套actor与独立critic集合。
- 21套最佳actor参数均有限，agent1–20均与agent0不同；最佳与latest的actor文件一致。
- 保存的IPPO标量日志均有限。

指标为**受控入口总排队车辆数在360次决策采样上的均值**，不是全路网排队或每车延误。

| IPPO检查点 | 评估seed | 受控入口总排队均值（辆） |
|---|---:|---:|
| 7200步 | 550001 | 250.51 |
| 50400步 | 550013 | 61.08 |
| 86400步 | 550023 | 32.29 |
| 93600步 | 550025 | 60.32 |
| 100800步 | 550027 | 24.85 |

最终评估回报-8947；除以360得到24.8528辆，除以21后每路口1.1835辆。
曲线有明显学习进展，后期仍有波动。不同检查点评估seed不同，不能将首末约90.1%的差值
称为同一批配对回合上的改善幅度。最后100800步恰好是当前最好，但只有一个训练seed，
每次评价仅一回合，仍须用冻结策略和多评估seed确认。
最后评估的system_total_waiting_time_avg=31099.12秒，是在网车辆当前等待时间和的采样均值，
不能解释为单车平均延误。
原始定时配时的72.18辆来自seed11和另一套采样时点，暂不以此直接计算正式改进比例。

## MAPPO没有白跑

- 正式run：`outputs-2609/261028/ingolstadt21_mappo/261028/1846/56-721-sumo/train/result/`。
- 用户终端日志完成39/70次更新，即56160累计环境步，下一轮采样途中工作进程异常退出。
- 156条完整训练轨迹、7条评估轨迹，共163条；崩溃回合未完整保存。
- 最后评估50400步（35轮），受控入口总排队均值163.78辆。
- 最佳评估36000步（25轮），均值147.09辆，权重在`result/models/`，参数检查有限。
- 没有正式run的`models/latest`，异常发生时内存里的39轮权重没有保存。

同50400步、同评估seed550013下，IPPO61.08辆、MAPPO163.78辆，IPPO低约62.7%。
该对照比拿IPPO最终结果和MAPPO中途结果更合理，但仍只是一对评估回合，
且奖励、参数共享、critic信息等同时不同，不是DTDE普遍优于CTDE的证据。

![训练期间评估曲线](../outputs-2609/261029/ingolstadt21_training_analysis/evaluation_queues.png)

复算数据：`outputs-2609/261029/ingolstadt21_training_analysis/summary.json`、
`evaluation_metrics.csv`；脚本：`script-2609/analyze_ingolstadt21_training.py`。

## 中断的直接原因与仍未知的部分

直接原因是实验层收到不在该路口`[0,num_green_phases)`范围的动作，触发ValueError。
该工作进程退出后SUMO连接关闭，随后出现peer shutdown；父训练进程可能继续等待其结果。
紧急制动与gneJ210 unsafe green是应单独记录的仿真警告，不是这次ValueError的调用来源。

原错误信息没有记录具体agent、动作值和当时掩码，不能从终端日志确定是掩码链路、
采样器或其他状态导致。当前保存权重是更早的最佳模型，不等于崩溃时模型。
掩码代码审阅和超过千万次简化概率采样未复现原故障，**尚未证实是PyTorch版本缺陷**。
不能把增加防护表述为已定位并完整复现原根因。

## 已增加的防护与验证

- HARL Categorical明确拒绝形状不符、非二值/非有限、整行无合法动作的掩码。
- 非法类别的logit设为负无穷，保证零概率支持。
- FixedCategorical在采样后核验支持集；若底层采样器返回零概率类别，记录警告，
  仅对受影响样本按原分布用双精度CDF重新采样。不是把非法动作截断成某个相位。
- 环境仍拒绝非法动作，新增agent/action/合法范围/seed/episode/step/time信息，便于继续定位。
- 防护位于共享HARL离散分布，因此影响其他使用该分布的实验；未修改PPO目标、奖励和权重结构。

8项针对性测试通过：两种真实21节点环境、两种真实小梯度更新、
强制底层返回零概率类别的回退、CDF零边界、非法掩码拒绝和异构掩码下梯度有限。
正式MAPPO中途最佳模型已用checkpoint.path加载，短40秒/4步完整入口成功退出并保存。
记录为`outputs-2609/261029/ingolstadt21_training_analysis/mappo_checkpoint_load_check.log`。
以上短验证不构成恢复后的长训练稳定性或性能保证。

Ruff通过；实验接口、分析脚本和新增测试的ty通过。
单独显式检查原本被ty配置排除的HARL分布文件时，DiagGaussian现有std_x_coef/std_y_coef赋值
仍有2项类型诊断，属于与本次离散采样改动无关的既有代码；没有为了消除诊断修改高斯分布逻辑。

## 保留权重后重新训练的命令

先在原MAPPO终端按Ctrl+C，结束仍等待失败worker的旧训练。不要继续等待它自行恢复。
随后在仓库根目录运行：

```bash
uv run python script-2609/ingolstadt21_mappo/config.py \
  checkpoint.path=/root/2605-work2/outputs-2609/261028/ingolstadt21_mappo/261028/1846/56-721-sumo/train/result/models \
  train_algo_cfg.train.num_env_steps=64800 \
  train_algo_cfg.device.cuda=false \
  'hydra.run.dir=outputs-2609/${now:%y%m%d}/ingolstadt21_mappo/hydra/${now:%H%M%S}'
```

这是从36000步的最佳权重出发，**额外训练64800步、45次更新**，保存为新run。
现有保存机制不含完整Adam和RNG/环境/buffer状态，不能称为从39轮精确断点续训，
也不能把原run和新run曲线直接拼接成连续70轮。原36k至中断间未保存的更新无法恢复。
本次未执行该长训练命令。
