# 电气元件提取与 P1 实现记录

　　来源为 `IEEEcase39_全VSG/NE39bus.slx` 与同目录 `NE39bus_data.m`。`scripts/extract_components.py` 从 SLX 的 `InstanceData/P` 取得原始表达式，按脚本中 `line` 的逐列换算和 `s=10` 计算数值，写入 `data/extracted/components.json`。每项保留 SID、所在 XML、库块名、原始表达式与求值结果。脚本不执行 MATLAB，也不读取 SPS 库内部默认值。

　　静态提取包含 34 个三相 PI 线路、19 个三相并联 RLC 负荷、13 个双绕组变压器、1 个三相故障块、30 个单相串联 RL 源支路。30 条 RL 支路对应 10 台 VSG 各三相。源文件 SHA-256 写入 JSON；对比 `PLAN.md` 所列两项哈希一致。

## 参数换算与异常

　　脚本 `line` 原始行基准为 100 MVA，各行第 8 列给出 kV 基准。源脚本第 193 至 195 行计算 $Z_b=V_{b,\mathrm{kV}}^2/S_{b,\mathrm{MVA}}$，再将第 3 列电阻换为 $R=R_{pu}Z_b$，第 4 列换为 $L=X_{pu}Z_b/(120\pi)$，第 5 列换为 $C=B_{pu}/(120\pi Z_b)$。SLX 线路块的 `Length=1`，因此 JSON 的正序、零序 R/L/C 数值也是当前块的总值。Modelica 元件仍保留 `length` 参数；网络生成时应传入实例的 `Length`。

　　线路块以 `[R1 R0]`、`[L1 L0]`、`[C1 C0]` 提供参数。源码中 SID 1063 和 1064 的正序电阻另除以 10；SID 1069 的零序电容除以 5；SID 1067 的参数引用 `line(8,:)`。这些表达式按原样求值，不能由图形名称推断为相邻行。`MutualPiLine3` 使用对称分量逆变换形成 $3\times3$ 的相域矩阵，串联耦合 R/L，两端各配置一半并联 C。该映射尚待 SPS 端口波形核对。

　　所有 19 个负荷块的 `LoadType` 均为 `constant PQ`、接线均为 `Y (grounded)`；各模块 `InductivePower` 和 `CapacitivePower` 均为 0。MathWorks 的 [R2022b 元件文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/threephaseparallelrlcload.html)明确说明，`LoadType` 位于 Load Flow 页，仅影响 powergui 负荷流初始化；运行时仍是被动并联 RLC，功率随施加电压的平方变化。因此整网应使用 `ParallelRLCLoad3`。原模型的负荷流应用是否改写额定电压，还需在 MATLAB 环境核查；SLX 中的 `NominalVoltage` 实例表达式已保留。

　　变压器中 10 个一次侧标为 `Delta (D1)`、二次侧为 `Yg`；另外 3 个为 `Y`/`Y`。`Winding1` 与 `Winding2` 的 pu 电阻、漏抗表达式引用 `s=10`，已经按源脚本求值。`TwoWindingTransformer3` 在各绕组内转换为欧姆与亨利，一次侧配置励磁 R/L，支持三角形一次侧、接地星形二次侧以及双浮置星形。[MathWorks R2022b 变压器文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/threephasetransformertwowindings.html)将一次 D1、二次 Y、ABC 接线列为 Dy11，二次侧领先一次侧 30 度。当前 Delta 绕组采用 AB、BC、CA 顺序，OpenModelica 单元测试得到相同方向和幅度。SPS 的励磁支路位置、三单相铁心零序行为及端口波形数值仍需跨工具对照。原块饱和为 `off`。

　　故障 SID 2725 为 A/B/C 三相接地，10 秒投入、10.7 秒发出断开命令；每相故障电阻 0.001 Ω、接地电阻 0.01 Ω、snubber 电阻 1 MΩ，电容原文为 `inf`。[MathWorks R2022b 三相故障文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/threephasefault.html)说明三相断路器为星形连接，均经过内部接地电阻；`Cs=inf` 使串联 Rs-Cs snubber 成为纯电阻，并联在各相断路器触点旁。`ThreePhaseGroundFault` 因此在闭态使用每相 $R_f\parallel R_s$，在开态保留 $R_s$，两种状态都经过共享 $R_g$。`iFault` 是含 snubber 的端口总电流，`iBreaker` 仅是触点电流。

　　同版 [Breaker 文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/breaker.html)明确：断开命令后，触点在自身电流第一次过零时开断；离散模型的闭合命令须保持至少三个采样周期。故障元件现于 `tOn` 闭合，在 `tOff` 记录各相触点电流符号，以源 powergui 的 100 微秒采样间隔检查下一次过零，分别记录 `actualOpenTime[3]`。某相完成开断后，该相 `nextCheckTime` 置为无穷，停止后续采样。由于迁移电路仍是连续 EMT，过零判定的采样格点与 SPS Tustin 内核的事件细节尚需参考轨迹核验。原故障的 0.7 秒闭合持续时间超过三个采样周期。

　　源支路块均为 RL，默认实例 R=0.01 Ω、L=1 mH。`SetiL0=off`，故虽然 `InitialCurrent=0` 出现在实例数据中，不能据此推断其初态被 SPS 强制设置。`RLSourceBranch3` 参数设为上述值；真正的初态配置仍由整网初始化阶段决定。

## 接口与验证边界

　　`modelica/VSG39/Components.mo` 包含 `ControlledVoltageSource3`、`RLSourceBranch3`、`MutualPiLine3`、`ParallelRLCLoad3`、`TwoWindingTransformer3`、`ThreePhaseGroundFault`。电气接口统一为 `Modelica.Electrical.Analog.Interfaces.Pin[3]`，电压为对地瞬时 V，端口电流以流入元件为正。需要上层包 `VSG39` 加载该文件。线路与变压器全部使用连续时间方程，尚未复刻 powergui 的 100 微秒 Tustin 离散化。

　　执行 `python openmodelica_vsg/scripts/test_components.py` 已通过静态提取、来源数值与异常表达式检查，并在 OpenModelica 1.27.1、MSL 4.1.0 中编译运行十三个电路。RL 直流阶跃在 0.1 秒与解析电流比较；额定负荷及 0.8 倍电压负荷的周期平均有功分别与 3000 W、1920 W 比较；线路正序、零序串联电流 RMS 与对应 R/L 阻抗解析值比较；平衡及非平衡直流故障的接地通路与触点保持状态、三相错相交流的逐相过零开断、命令时恰零电流的边界分别验证。Delta-Yg 变压器完成空载、带载和零序测试；Y-Y 变压器完成带载测试。上述验证涵盖本地连续方程，不包含 MATLAB/SPS 对照。

　　Delta-Yg 测试使用 SID 722 的表达式求值结果：1000 MVA、22/345 kV、一次绕组电阻 $0.0003s=0.003$ pu、一次漏抗零、二次漏抗 $0.0232s=0.232$ pu、$s=10$。独立的 0.5 秒探针在末尾三个周期测得 100 MW 纯阻负荷的平均输入 101.885 MW、负荷 99.825 MW，二次端口功率为 -99.825 MW；空载二次 A 相领先一次 A 相 30.00034 度。本脚本的相同参数电路也通过功率、变比及相移检查。零序测试发现三角形一次侧端子电流为零，同时二次侧存在零序电流，符合内部循环通路预期。

　　仿真中曾发现 `QC=0` 的负荷和 `X1pu=0` 的变压器会使 OpenModelica 对零系数导数项产生除零。代码现以参数条件选择含状态或不含状态的方程，没有给零参数添加非来源的电容或电感。SPS 端口波形及离散化仍需跨工具验证。

　　上述十三项仿真的原始 CSV、OMC 日志和脚本保存在 `build/components/`，数值摘要及模型源码哈希保存在 `reports/component_validation.json`。测试脚本每次运行重新生成轨迹并校验，避免读取旧结果。
