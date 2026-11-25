# VSG 控制器提取与独立验证

　　**参数纠正，2026-10-09：**原提取器漏读内层 VSG 子系统的 Mask 参数，导致本报告旧版误称十机均使用公共 `M=0.02、D=0.2`。源 SLX 的内层增益仍写作 `1/M` 和 `D`，但这里的 `M`、`D` 按各自 Mask 作用域解析。VSG2 的有效值为 `M2=0.02、D2=0.02`，VSG1 与 VSG3 为 `M=0.2、D=0.2`，其余七台为 `M=0.02、D=0.2`。下方旧候选模型验证数据只验证了错误参数实现的内部计算，不能作为原 SLX 控制参数或整网动态一致性证据。详见[参数差异记录](2026-10-09_15-22_mask_parameter_correction.md)。

　　源文件为 `IEEEcase39_全VSG/NE39bus.slx` 和 `NE39bus_data.m`。控制器提取结果由 `scripts/extract_controls.py` 再生，完整 SID、模块路径、原始表达式和连线写入 `data/extracted/controls.json`。该结果属于 SLX 静态证据；原环境编译后的默认参数与测量符号尚需 MATLAB 核实。

## 有效控制路径

　　十台 VSG 的子系统结构相同。三相 V-I Measurement 的电压和电流输出进入 Power (3ph, Instantaneous)；有功输出接到 `Add1` 第二个负输入，内部功率常数接第三个正输入。`Add1` 输出经过 `1/1000e6` 增益进入内层 VSG。内层 `Add` 的输入符号为 `-+`，其负输入来自 `D` 增益和频差反馈，正输入来自功率误差。后续由 `1/M`、频差积分、`120*pi` 加法和相角积分构成控制状态。

　　在 `Add1` 未连接输入贡献零且 SPS 有功输出采用上述连线的代数符号时，静态连线给出的方程为：

$$e_P=(P_{set}-P_{meas})/(1000\times10^6)$$

$$M_i\dot{\Delta\omega_i}=e_{P,i}-D_i\Delta\omega_i$$

$$\omega=\Delta\omega+120\pi,\qquad\dot\theta=\omega$$

　　外层幅值常数的表达式为 `(22000/1.732)*1.414` V，三相输出分别为 $A\sin\theta$、$A\sin(\theta-2\pi/3)$、$A\sin(\theta+2\pi/3)$。这两个十进制常数保留源模型写法，不替换为精确平方根。受控电压源模块还保存了初始化 AC 幅值 `220*sqrt(2)`、频率 60 Hz 和相位 0、-120、120 度；运行时电压输入由上述正弦信号驱动，初始化开关设为 `on`，其初始化影响待源环境核查。

## 逐机常数及连接

| VSG | 内部 Pset MW | 脚本 p0 MW | 外部相端子直接相连对象 |
|---|---:|---:|---|
| 1 | 100 | 1000 | T2 低压侧 |
| 2 | 277.303 | 520.81 | 母线 31、标签 9.2、三相故障支路 |
| 3 | 750 | 650 | 母线 32 |
| 4 | 632 | 632 | 母线 21 |
| 5 | 508 | 508 | 母线 34 |
| 6 | 650 | 650 | 母线 24 |
| 7 | 560 | 560 | 母线 35 |
| 8 | 540 | 540 | 母线 37 |
| 9 | 530 | 830 | 母线 38 |
| 10 | 250 | 250 | 母线 30 |

　　内部常数沿实际连线进入控制器，脚本 `p0` 没有进入上述路径。VSG1 的外部端子接 T2 低压侧，表中不将其标作已确认的电气母线。VSG2 的三相接线是多端分支线，提取器按整条电气线记录全部端子。标签 `9.2` 的元件类型和故障支路实际状态由网络清单核查。

　　脚本公共值为 `M=0.02`、`D=0.2`。各机器外层子系统将参数表达式绑定到内层 Mask 的 `M`、`D`；VSG1 的惯量表达式为 `M3`，VSG2 的阻尼表达式为 `D2`，VSG3 的惯量表达式为 `M3`。因此，内层增益 `1/M` 和 `D` 实际引用各机 Mask 值。脚本中 `D2=M=0.02`、`M3=D=0.2`。旧版提取器仅读取内层增益文本，遗漏 Mask 作用域，故将十机统一设为公共值。源模型没有为 `M`、`D` 明确写出物理单位；本报告保留源参数名称和数值，尚未将其换算为物理惯量 $J$ 或 SI 阻尼。

## 初始化与待核实项

　　两个 `TransferFcn` 均显式写有分母 `[1 0]`，SLX 未显式写出分子和初始状态。[MathWorks R2022a Transfer Fcn 文档](https://www.mathworks.com/help/releases/R2022a/simulink/slref/transferfcn.html)给出默认分子 `[1]` 和零初始状态；源配置 `LoadInitialState=off`。独立模型按上述默认值设置频差与相角初值。三相输出 RL 支路各为 0.01 Ω、1 mH，`SetiL0=off`；支路属于电路组件，独立控制器未包含它们。

| 待核实项 | 影响 | 需要的证据 |
|---|---|---|
| `Add1` 第一个负输入未连接 | 功率误差的有效数值 | MATLAB 编译后端口数值或最小运行试验 |
| SPS 瞬时功率及 V-I 电流方向 | 反馈物理符号 | 正向已知功率流单元测试 |
| 受控电压源 `Initialize=on` | 原始启动状态 | MATLAB 初始化与输出轨迹 |
| `1.732`、`1.414` 对应的幅值口径 | 电压 RMS/峰值解释 | 源模型已知电压轨迹及模块端电压 |

## 独立模型和验证

　　`modelica/VSG39/Controls.mo` 定义 `VSG39.Controls` package，通过载入 `VSG39/package.mo` 使用，不依赖电网或其他项目组件。`VSG39.Controls.Original` 接受以瓦为单位的有功测量，输出频差、角频率、相角和三相电压。`VSG39.Controls.AnalyticStep` 从 1 秒起将测量功率降低 100 MW，解析期望为：

$$\Delta\omega(t)=\frac{u}{D}\left(1-e^{-D\tau/M}\right),\qquad u=0.1,\quad\tau=\max(0,t-1)$$

$$\theta(t)=120\pi t+\frac{u}{D}\left[\tau-\frac{M}{D}\left(1-e^{-D\tau/M}\right)\right]$$

　　上述解析式按旧版公共 `M=0.02、D=0.2` 的单机候选测试设置书写，不代表 VSG1、VSG2 或 VSG3 的源 Mask 值。原先运行 `python openmodelica_vsg/scripts/extract_controls.py` 生成 JSON，并以 `python openmodelica_vsg/scripts/test_controls.py --require-omc` 核查旧提取、解析公式及控制器。OpenModelica 1.27.1 的 2004 个样本阶跃对照仅证明该参数设置的内部解析一致性；没有覆盖逐机 Mask 参数、电网或 MATLAB 参考轨迹。

　　源配置 `UnconnectedInputMsg=none`。MathWorks 的 [未连接输入诊断说明](https://www.mathworks.com/help/simulink/gui/unconnectedblockinputports.html)说明 `none` 不发出诊断，但没有定义未连接端口进入 Sum 的数值。因此 `Add1` 首端贡献零是当前迁移模型的显式假设；其数值行为仍需源环境执行证据。[Sum 模块文档](https://www.mathworks.com/help/simulink/slref/sum.html)确认 `--+` 的符号次序，但也未给出未连接输入的数值。

　　测量位置在输出 RL 支路之后。源模型的 V-I 模块测量相对地的三相瞬时电压和电流，P 模块按 $P=V_aI_a+V_bI_b+V_cI_c$ 计算且不含滤波；参见 [V-I 测量文档](https://www.mathworks.com/help/releases/R2022b/sps/powersys/ref/threephasevimeasurement.html)和 [瞬时功率文档](https://in.mathworks.com/help/sps/powersys/ref/power3phinstantaneous.html)。后者说明流入 RL 负荷的电流对应正 P、正 Q。[MathWorks 技术答疑](https://www.mathworks.com/matlabcentral/answers/600268-orientation-of-three-phase-v-i-measurement-block-and-direction-of-power-flow)将 ABC 到 abc 方向与正功率对应；最终逐信号口径仍待源轨迹对照。

　　`reports/control_validation.json` 保存解析阶跃的最大误差与测试设置，`build/controls/` 保存 OpenModelica CSV 和日志。频差最大绝对误差为 $5.38\times10^{-9}$ rad/s，相角最大绝对误差为 $5.39\times10^{-10}$ rad。

## P2 单机组件组合

　　`VSG39.SingleMachine` 采用 VSG1 的实际内部设定值 100 MW 与 0.01 Ω、1 mH 输出支路；当时控制器使用旧 `M=0.02`，而源 VSG1 的 Mask 有效 `M=0.2`。外部选用原始 SID 2812 变压器、SID 1067 线路和 SID 2701 负荷的提取参数。连接沿源拓扑保留 VSG1 至变压器低压侧、变压器高压侧至 39 号母线、线路 1067 从 39 号母线至 9 号母线，以及 39 号母线 10 MW 负荷。9 号母线在组合测试中为开路边界。0.1 秒时增加负荷 10% 的并联电导，仅用于组件阶跃测试；该边界和扰动不是原始整网算例。

　　`python openmodelica_vsg/scripts/test_single_machine.py` 运行基线与 10% 阶跃各 0.2 秒，间隔 100 微秒，DASSL 容差 $10^{-7}$。两组各有 2004 个输出样本且状态有限。三相电压和的最大绝对值低于 $9\times10^{-11}$ V，相序判据始终为正。源输出功率减去负荷耗散、支路及变压器与线路损耗、再减储能导数的瞬时残差最大为 $5.97\times10^{-8}$ W；0.12 至 0.2 秒积分能量差约 0.41 J。

　　0.2 秒时，阶跃组相对基线的负荷瞬时功率增加 0.965 MW，反馈测得有功增加 0.963 MW，频差下降 0.00305 rad/s。该方向检查支持所用反馈符号。由于隔离网络的额定负荷仅为 10 MW，而 VSG1 内部设定为 100 MW，两组的绝对频差均继续漂移；无额外扰动基线并非稳态。整网稳定性及源工具一致性仍需独立验证。

　　`reports/single_machine_validation.json` 保存数值摘要，`build/single_machine/` 保存两组 CSV 与 OpenModelica 日志。OpenModelica 发出“初始条件未完全指定”警告；本组合采用求解器计算出的启动状态，不能据此声称已复现原始 SPS 启动初态。
