# 整网与组件集成审查

　　审查对象为当前 `Components.mo`、`Controls.mo`、`Network.mo`、`generate_network.py`，以及原始 SLX 的端口级提取结果。此记录反映 2026-10-08 的代码状态；SLX 源文件保持未修改。39 个数字命名的 V-I 测量块是模型中的标签定位点，不能据此推断恰有 39 个独立的三相电气节点。提取结果实际形成 120 个逐相端口网络，约为 40 组三相网络，其中包含 VSG1 到变压器 2812 的无编号源侧。

## 已有静态与数值证据

　　整网生成器逐条读取 `electrical.nets`，每个逐相网络生成一个 `node[i]`。线路 `lconn/rconn` 对应 `a/b`，变压器对应 `p1/p2`，VSG 的 `rconn` 对应其 RL 支路输出端，故障 `lconn` 对应故障三相端口。`generate_network.py` 对 120 个网络和 77 个目标设备做集合校验；`Network.mo` 中的每条 `connect` 保留原 SID 端口及网络编号。VSG1 的三相 `net_115` 至 `net_117` 连接变压器 2812 一次侧，未强行并入母线标签 39。V-I 测量块的同相左右端在拓扑提取时作理想串联桥接。该桥接属于 SPS 测量块的电气语义假设，测量电流正向仍待 SPS 单元验证。

　　`final_v2` 冻结源码中 `Components.mo` 的 SHA-256 为 `456bea7aec4dab50ac0d7252dab4f69ba57ebec90dd31cfe0ce6240da603115c`。对应 OMC `checkModel(VSG39.Network)` 成功，报告 1827 个方程和 1827 个变量。此检查证明该快照的结构平衡与语法可接受，长时运行结论由独立的运行报告给出。

　　控制反馈的 SLX 连线为三相电压源、RL 支路、V-I 测量块左端、V-I 测量块右端、VSG 子系统输出。`Network.mo` 采用 `measuredP = sum(branch.n[k].v * branch.i[k])`，其中 `branch.i` 从源流向网络。按当前 Modelica 电流约定，此量是支路向网络注入的端口瞬时功率，接入 `Pset-Pmeas` 与所见 SLX 连线方向相符。SPS V-I 模块和 Power (3ph, Instantaneous) 模块的输出符号尚未由 MATLAB 正向功率单元测试确认。

　　当前变压器方程把 `p1.i` 和 `p2.i` 定义为流入变压器，使用 $e_1=v_1-Z_1i_1$、$e_2=v_2-Z_2i_2$、$e_1=ne_2$、$i_1+i_2/n=i_m$。此符号约定下，两侧漏阻抗采用相同的端口电流符号。持久探针 `modelica/VSG39/TransformerTests.mo` 使用 SID 722 的真实提取值，其中 $R_{1,pu}=R_{2,pu}=0.003$、$X_{1,pu}=0$、$X_{2,pu}=0.232$，并在 `scripts/test_transformers.py` 中与 `components.json` 逐字段核对。探针电源为额定 22 kV 三相理想正弦源，旨在隔离变压器元件，不代表 VSG 原始启动输入。OMC DASSL 在 0.5 秒内完成空载和 100 MW 电阻负荷两种仿真。末尾完整三周期平均一次端口吸收功率约 101.885 MW，二次端口吸收功率约 −99.825 MW，负荷吸收功率约 99.825 MW；空载一次端口约吸收 2.000 MW、二次端口为零。空载二次 A 相相对一次 A 相超前约 30.000 度。原始 CSV、OMC 日志与含版本信息的 JSON 摘要保存在 `build/transformer_probe/` 和 `build/reports/transformer_probe.json`。

　　[MathWorks R2022b SPS 三相双绕组变压器文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/threephasetransformertwowindings.html)规定 `Delta (D1)` 电压相对 Y 滞后 30 度；表中的 Dy11 对应一次侧 D1、二次侧 Y，且二次侧相对一次侧超前 30 度。因此当前空载相移方向与官方接线定义吻合。文档还明确绕组漏阻抗 pu 值按变压器额定功率和各自额定线电压定义，符合脚本的参数口径。真实 SPS 运行的幅值、励磁损耗、零序响应与离散启动仍需单元对照。

## 审查中发现并已修订

　　首轮 OMC 探针发现，变压器一次漏抗取源值零时，原写法 `L1*der(i1)` 使 OMC 在初始化后出现除零；纯有功负荷的 `QC=0` 也使 `C*der(v)` 出现除零。组件实现者随后加入零参数的结构化方程分支，未添加人工漏感或电容。原参数变压器探针现已完成仿真。组件的独立测试还需随代码最终状态重跑，防止后续编辑恢复零参数错误。

## 尚缺的验收证据

| 项目 | 当前状态 | 所需证据 |
|---|---|---|
| 整网数值运行 | `checkModel` 通过；尚无完整轨迹 | 无扰动短时及 20 秒原始故障运行，记录求解器统计与残差 |
| 变压器组别 | 官方 D1 定义与 Modelica 空载相移 +30.000 度一致 | MATLAB/SPS 同端子同相序空载幅值、带载损耗与零序波形对照 |
| SPS 功率反馈正号 | SLX 连线和 Modelica 方程方向一致 | 已知正向功率流的 SPS V-I 与瞬时功率模块输出 |
| 源模型初始化 | 控制状态与电路初态采用候选设置 | MATLAB 编译后的默认初态、受控源初始化及 powergui 负荷流配置 |
| 线路和负荷行为 | 参数来自脚本与 SLX 显式实例 | SPS 元件运行波形，尤其离散 Tustin 与连续 EMT 差异 |
| 故障开态 | `Ropen` 使用源 snubber 电阻值 | SPS snubber 与公共接地电阻的开态等效电路及故障峰值 |
| 参数追溯 | 线路、负荷、变压器已按实例提取；源 RL 在网络中以相同值写入 | 生成器增加对 30 条 RL 实例一致性的自动断言 |

　　同一 `final_v2` 快照的 B0 0.02 秒全变量输出由 `scripts/analyze_runs.py --diagnostic-raw` 检查。201 个唯一时间点、120 个逐相网络的设备端口电流和之最大绝对值为 $1.00\times10^{-11}$ A，中位绝对值为 $1.24\times10^{-14}$ A。按当前 Modelica 元件方程计算，源供能 79.0118 MJ、各电阻耗散 74.9062 MJ、储能增加 4.1088 MJ，梯形积分能量余额约 −3.18 kJ，占源供能约 $4.03\times10^{-5}$。原始 CSV、源快照哈希与逐项统计见 `build/network_B0_0.02_full_final_v2/` 和 `build/reports/network_B0_0.02_full_final_v2_kcl_energy.json`。KCL 是 `connect` 方程施加的结构约束；能量核算使用当前组件方程及其内部状态，证明本次数值实现自洽，不能替代 SPS 对照或更长时间物理稳定性证据。

　　`Network.mo` 的故障关闭时仍保留每相约 1 MΩ 的开态泄漏支路。当前 `ThreePhaseGroundFault` 在开态将各相通过 `Ropen` 接地，未将公共 $R_g$ 放进开态电流方程；由于 $R_g=0.01\,\Omega$，该差异在标称状态下预计较小，但精确等价性尚无 SPS 内部开关证据。负荷实例的 `LoadType=constant PQ` 是 powergui Load Flow 选项，组件运行方程使用被动并联 RLC；负荷流初始化是否改写额定值仍待 MATLAB 检查。
