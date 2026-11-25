# 惯量与阻尼反馈基线

　　ADAPTIVE_BENCH_SIGN_ROCOF是自行定义的benchmark反馈律。它补充固定参数与学习方法的比较，尚未宣称复现Yang引用的传统控制方法。每个agent只使用本机当前频率、上一决策时刻频率、当前有效设备状态；外源监测槽位不作为可控agent，未来扰动时间不进入反馈。

　　定义本机频差和后向差分RoCoF：

\[
e_{i,k}=f_{i,k}-60,\qquad v_{i,k}=\frac{f_{i,k}-f_{i,k-1}}{t_k-t_{k-1}}.
\]

　　在频差超过0.005Hz且RoCoF超过0.01Hz/s时，目标惯量倍率根据频差与导数乘积选择。离开额定频率时增大惯量，向额定频率运动时降低惯量；死区内恢复基础倍率：

\[
a^M_{i,k}=\begin{cases}4,& |e_{i,k}|>0.005,\ |v_{i,k}|>0.01,\ e_{i,k}v_{i,k}>0,\\0.25,& |e_{i,k}|>0.005,\ |v_{i,k}|>0.01,\ e_{i,k}v_{i,k}<0,\\1,&\text{其他}.\end{cases}
\]

　　目标阻尼倍率随频差绝对值增大，默认尺度0.1Hz：

\[
a^D_{i,k}=1+3\min\left(\frac{|e_{i,k}|}{0.1},1\right).
\]

　　倍率使用物理时间的一阶滤波，默认时间常数0.05秒，初始倍率为1。该滤波作用于目标倍率，与学习方法的指数动作滤波有区别，实验记录说明这项差异：

\[
b^{M,D}_{i,k}=b^{M,D}_{i,k-1}+\left(1-e^{-\Delta t_k/\tau}\right)\left(a^{M,D}_{i,k}-b^{M,D}_{i,k-1}\right).
\]

\[
M_{i,k}=M_{i,0}b^M_{i,k},\qquad D_{i,k}=D_{i,0}b^D_{i,k}.
\]

　　惯量与阻尼倍率保持在统一0.25–4动作区间内，默认阻尼目标区间为1–4。退出agent参数回到baseline，不继续通过失活测量更新。第一个决策时刻没有前一测量，采用baseline；每个新回合重新创建反馈状态。原始轨迹保存实际M/D参数，method_manifest保存方程版本、阈值、范围和信息来源。

　　tune_adaptive只接受validation suite，候选配置和所有验证结果保留。有无效场景的候选退出选择，候选按回稳率、存活率、异常时间及频率ISE排序；测试清单不参与调参。当前只有小验证选择预检，尚未执行完整多地图调优。

```bash
.venv-marl/bin/python -m vsg_bench.evaluate vsg_bench/configs/probes/33_load11_pulse_v1.json --adaptive-bench --output outputs/vsg_bench/adaptive_example
.venv-marl/bin/python -m vsg_bench.suite vsg_bench/configs/catalog33_sync_v1/validation.json --adaptive-bench --output outputs/vsg_bench/adaptive_validation_example
```

　　当前1秒负荷脉冲预检证明执行和参数调节可运行。短预检结果不支持跨工况或正式多seed的效果结论。论文传统反馈基线仍需要明确取得原方程及权重后另行命名实现。
