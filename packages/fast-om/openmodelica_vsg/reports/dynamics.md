# 冻结版本五场景动态观察

　　**历史参数错误：**以下 `final_v2` 轨迹采用十机统一 `M=0.02、D=0.2` 的旧候选模型。源 SLX 的 VSG2 有效 `D2=0.02`，VSG1、VSG3 有效 `M=0.2`。故障后频率、恢复及负荷响应数值只描述旧错误参数模型，不能代表原 SLX；F0 的回稳情况也不能作为原模型 10.7 秒切除的结论。详见[参数差异记录](2026-10-09_15-22_mask_parameter_correction.md)。

　　本报告仅分析 `final_v2` 的五组候选模型轨迹。每组均通过终点、有限值、源码快照及 CSV 哈希核验，记录见 [产物完整性摘要](artifact_integrity.json)。所有场景仍标记为 `source_startup_candidate`，没有 MATLAB/SPS 参考轨迹；负荷阶跃发生于启动后1秒，未采用周期稳态初始化。

　　频率由角频率除以 $2\pi$ 得到，相对角以 VSG1 为参考。末尾窗口为每次运行的最后0.5秒。母线图使用三组线电压平方的平均值，再按实际时间间隔计算60 Hz一周期的梯形积分 RMS；不同电压等级分别保留测量标签，整体极值不作为电压合格判断。原始重复时间戳在标准化输出中保留最后样本，采用事件后右连续口径。

## 末尾窗口观察

| 场景 | 终点秒 | 十机末尾平均频率 Hz | 终点十机频率差 Hz | 末尾最大相对角变化度 | 最大有功峰峰值 MW |
|---|---:|---:|---:|---:|---:|
| B0 | 20 | 60.09438499 | 1.583e-05 | 2.235e-05 | 3.275 |
| F0 | 20 | 60.09438502 | 2.167e-05 | 1.797e-05 | 3.079 |
| L5 | 11 | 60.09420930 | 1.246e-05 | 1.653e-05 | 4.205 |
| L10 | 11 | 60.09406657 | 1.233e-05 | 2.193e-05 | 4.189 |
| L20 | 11 | 60.09387918 | 1.197e-05 | 5.269e-06 | 4.157 |

　　五组结果在结束时均表现为较小的机间频率差，共同频率仍高于60 Hz。末尾半秒相对角变化与瞬时功率纹波已分别记录；表中有功峰峰值包含周期纹波。上述观察未依据预先冻结的电压、角度滑移或衰减阈值作稳定性通过判定，也不能以小频差替代完整物理与数值误差验收。

## 功率设定与共同频偏

　　旧候选模型统一使用 $D=0.2$ 和固定 $10^9$ W 功率基准。该段公式及数值仅解释旧候选轨迹。在窗口内频差变化项较小时，旧候选控制方程给出近似关系：

$$\overline{P}_i \simeq P_{\mathrm{set},i}-10^9 D(\overline{\omega}_i-\omega_0)$$

　　B0末尾VSG1平均频率为60.09438499 Hz，其内部设定为100 MW。代入上述关系得到约-18.608 MW，轨迹末尾平均值为-18.610 MW。因此，候选模型中的负有功与共同正频偏下的控制关系一致；该内部解释不构成源SPS功率方向的额外实验验证。

## 原始故障命令与恢复

　　F0在10秒发出三相接地故障投入命令，在10.7秒发出断开命令。候选元件按照100微秒检查间隔等待各相触点电流过零。三相实际开断分别为A相10.70510006秒、B相10.70160002秒、C相10.70720009秒，20秒末全部断开。

　　在10至10.7秒窗口内，故障支路入口电流绝对峰值分别为A相156.898 kA、B相210.852 kA、C相167.341 kA。最后一相开断后的恢复窗口中，十机频率差最大约0.144725 Hz，结束时约2.167e-05 Hz。这些电流包含入口总电流的snubber分量；尚未与SPS触点电流或参考轨迹进行峰值对照。

## 轨迹图与数据

| 场景 | 频率 | 相对角 | 有功 | 标签线电压 RMS |
|---|---|---|---|---|
| B0 | [图](../results/B0_20s_final_v2/analysis/frequency.png) | [图](../results/B0_20s_final_v2/analysis/relative_angle.png) | [图](../results/B0_20s_final_v2/analysis/power.png) | [图](../results/B0_20s_final_v2/analysis/bus_voltage_rms.png) |
| F0 | [图](../results/F0_20s_final_v2/analysis/frequency.png) | [图](../results/F0_20s_final_v2/analysis/relative_angle.png) | [图](../results/F0_20s_final_v2/analysis/power.png) | [图](../results/F0_20s_final_v2/analysis/bus_voltage_rms.png) |
| L5 | [图](../results/L5_11s_final_v2/analysis/frequency.png) | [图](../results/L5_11s_final_v2/analysis/relative_angle.png) | [图](../results/L5_11s_final_v2/analysis/power.png) | [图](../results/L5_11s_final_v2/analysis/bus_voltage_rms.png) |
| L10 | [图](../results/L10_11s_final_v2/analysis/frequency.png) | [图](../results/L10_11s_final_v2/analysis/relative_angle.png) | [图](../results/L10_11s_final_v2/analysis/power.png) | [图](../results/L10_11s_final_v2/analysis/bus_voltage_rms.png) |
| L20 | [图](../results/L20_11s_final_v2/analysis/frequency.png) | [图](../results/L20_11s_final_v2/analysis/relative_angle.png) | [图](../results/L20_11s_final_v2/analysis/power.png) | [图](../results/L20_11s_final_v2/analysis/bus_voltage_rms.png) |

　　每个图目录内的 `summary.json` 保存逐机和逐测量标签数值，父目录保存标准化 `signals.csv` 与 `metadata.json`。分析入口为 `scripts/analyze_runs.py`，从任意工作目录传入对应结果目录即可复现。此前旧版短时图仍保留在原目录，不用于本报告结论。

　　下一阶段仍需完成周期稳态初始化、完整窗口的数值精度与物理残差检查，以及MATLAB/SPS有效参数和轨迹对照。当前五场景证明候选模型能够完成这些内部运行，尚不能标记完整迁移验收通过。
