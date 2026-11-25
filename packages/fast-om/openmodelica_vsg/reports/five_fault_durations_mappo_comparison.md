# 五组故障时长下固定 M/D 与 MAPPO 控制对照

　　冻结的 MAPPO 权重在本次五组测试中通过 5/5 组 30 秒无失步评估，原始固定 M/D 有 4/5 组发生失步。故障持续时间为 0.59、0.64、0.69、0.74、0.79 秒。该比较表明，动态调节逐机惯量 M 与阻尼 D 能在本组故障条件下提高同步保持能力。

　　故障在物理时间 10 秒投入；所列时间为故障持续时间，切除命令分别为 10.59、10.64、10.69、10.74、10.79 秒。此处沿用既有三相接地故障模型，图中展示故障开关切除，不涉及发电机退出。频率按 60 Hz 转为标幺值，DG2 使用蓝色曲线，与示例配色一致。

## 控制效果

| 故障持续时间 | 固定 M/D 首次失步 | MAPPO 首次失步 | 固定 M/D 末5秒最大机间频差 | MAPPO 末5秒最大机间频差 |
|---|---|---|---|---|
| 0.59 秒 | 30 秒内未发生 | 30 秒内未发生 | 0.0010 Hz | 0.0010 Hz |
| 0.64 秒 | 11.2566 秒 | 30 秒内未发生 | 2.0953 Hz | 0.0011 Hz |
| 0.69 秒 | 11.1526 秒 | 30 秒内未发生 | 2.0953 Hz | 0.0012 Hz |
| 0.74 秒 | 11.1115 秒 | 30 秒内未发生 | 2.0953 Hz | 0.0013 Hz |
| 0.79 秒 | 11.0971 秒 | 30 秒内未发生 | 2.0953 Hz | 0.0019 Hz |

　　五组末 5 秒最大机间频差的均值，固定 M/D 为 1.6764 Hz，MAPPO 为 0.0013 Hz。机间频差衡量各机同步程度；共同频率相对 60 Hz 的偏移另存于结果 JSON，不能把频率一致等同于额定频率恢复。

　　方法的优势在于根据运行观测动态分配各机 M/D 调节量，在同一拓扑、故障位置和初态下，将较长故障的失步轨迹转为有限时域内保持同步的轨迹。固定参数对照使用原始逐机 M/D，没有调参搜索；因此本实验支持相对于该原始配置的改善。

　　0.59 秒工况中，原始配置本身已经保持同步，MAPPO 没有新增无失步收益。其优势集中在 0.64–0.79 秒四组原始配置失步的工况。0.79 秒算法轨迹仍出现切除后的频率下冲和衰减振荡，因此本比较不声称所有瞬态频率指标均优于固定参数。

## 故障持续 0.59 秒

　　切除命令发生在 10.59 秒。上图为原始固定 M/D，下图为 MAPPO 动态 M/D，两图采用相同纵轴范围。

![故障 0.59 秒，切除 10.59 秒，局部放大](five_fault_durations_mappo_figures/zoom_0.59s.png)

![0.59 秒十机频率完整对照](five_fault_durations_mappo_figures/comparison_0.59s.png)

[固定 M/D 单图](five_fault_durations_mappo_figures/baseline_0.59s.png) · [MAPPO 单图](five_fault_durations_mappo_figures/mappo_0.59s.png)

## 故障持续 0.64 秒

　　切除命令发生在 10.64 秒。上图为原始固定 M/D，下图为 MAPPO 动态 M/D，两图采用相同纵轴范围。

![故障 0.64 秒，切除 10.64 秒，局部放大](five_fault_durations_mappo_figures/zoom_0.64s.png)

![0.64 秒十机频率完整对照](five_fault_durations_mappo_figures/comparison_0.64s.png)

[固定 M/D 单图](five_fault_durations_mappo_figures/baseline_0.64s.png) · [MAPPO 单图](five_fault_durations_mappo_figures/mappo_0.64s.png)

## 故障持续 0.69 秒

　　切除命令发生在 10.69 秒。上图为原始固定 M/D，下图为 MAPPO 动态 M/D，两图采用相同纵轴范围。

![故障 0.69 秒，切除 10.69 秒，局部放大](five_fault_durations_mappo_figures/zoom_0.69s.png)

![0.69 秒十机频率完整对照](five_fault_durations_mappo_figures/comparison_0.69s.png)

[固定 M/D 单图](five_fault_durations_mappo_figures/baseline_0.69s.png) · [MAPPO 单图](five_fault_durations_mappo_figures/mappo_0.69s.png)

## 故障持续 0.74 秒

　　切除命令发生在 10.74 秒。上图为原始固定 M/D，下图为 MAPPO 动态 M/D，两图采用相同纵轴范围。

![故障 0.74 秒，切除 10.74 秒，局部放大](five_fault_durations_mappo_figures/zoom_0.74s.png)

![0.74 秒十机频率完整对照](five_fault_durations_mappo_figures/comparison_0.74s.png)

[固定 M/D 单图](five_fault_durations_mappo_figures/baseline_0.74s.png) · [MAPPO 单图](five_fault_durations_mappo_figures/mappo_0.74s.png)

## 故障持续 0.79 秒

　　切除命令发生在 10.79 秒。上图为原始固定 M/D，下图为 MAPPO 动态 M/D，两图采用相同纵轴范围。

![故障 0.79 秒，切除 10.79 秒，局部放大](five_fault_durations_mappo_figures/zoom_0.79s.png)

![0.79 秒十机频率完整对照](five_fault_durations_mappo_figures/comparison_0.79s.png)

[固定 M/D 单图](five_fault_durations_mappo_figures/baseline_0.79s.png) · [MAPPO 单图](five_fault_durations_mappo_figures/mappo_0.79s.png)

## 实验设置与证据范围

　　两组均从相同零状态启动，采用全过程 100 μs 积分、10 ms 控制周期和 30 秒观察期限。MAPPO 使用确定性动作、参数平滑系数 0.2，M/D 范围为各机原始值的 0.25–4 倍。控制器不接收未来切除时刻。曲线来自既有快速物理后端，此处未开展原生 OpenModelica 在线闭环复核。

　　首次机对相角位移达到 360° 时记录失步。为显示持续振荡，两组轨迹在失步后仍继续到 30 秒，既有训练的失步终止规则保持原样。图中灰色竖线为首次失步；后续数据用于诊断，不能作为存活奖励或成功证据。

　　本实验采用单一训练种子、固定初态和五个故障时长，不支持对随机初态、其他故障位置或永久稳定的推断。优越性结论限于本组原始固定 M/D 对照。

　　冻结权重路径：`/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/results/marl_fault/survival_reset_0p77_0p80_seed7/training/checkpoint.pt`。完整数据与各机指标见 [结果 JSON](five_fault_durations_mappo_comparison.json)。图形同时提供 PNG 与 SVG，原始轨迹保存于 `/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/results/marl_fault/five_duration_comparison_seed7`。
