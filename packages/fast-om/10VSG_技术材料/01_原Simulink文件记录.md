# 原 Simulink 文件记录

　　**2026-10-09 参数纠正：**本记录旧版遗漏内层 Mask 作用域，错误地把十台 VSG 写成共同使用 `M=0.02、D=0.2`。有效参数见下文及[迁移参数差异记录](../openmodelica_vsg/reports/2026-10-09_15-22_mask_parameter_correction.md)。

## 来源与范围

　　原模型为 [NE39bus.slx](../IEEEcase39_全VSG/NE39bus.slx)。配套参数脚本为 [NE39bus_data.m](../IEEEcase39_全VSG/NE39bus_data.m)。模型压缩包中的版本记录为 MATLAB R2023a Update 7。本记录依据文件内的 XML、脚本和静态提取结果编写。

| 文件 | SHA-256 |
|---|---|
| `NE39bus.slx` | `d69a84e7d3b55cb824bf5b464734d18759f387b44cabc3fd033e91313891ce98` |
| `NE39bus_data.m` | `e47ab79fa8824d8bfa4c36ad05b086b6bebbcb6be6266f7c8987debab0a88ea2` |

　　上述哈希已与本地文件核对。模型的 `PreLoadFcn` 调用 `NE39bus_data`，并设置 `PSSMODEL=1`、`LPSS=0`、`WAPSS=0`、`WAPSS2=0`。脚本中的 IEEE 39 数据表是参数来源之一。实际接线和模块实例参数以 SLX 为准。

## 原文件的仿真精度

　　下表记录原文件保存的设置。`powergui` 控制 Specialized Power Systems 电路的离散求解。`Simulink` 配置控制模型中的连续状态。两组设置属于同一个原模型，但作用对象不同。原始值和来源哈希另见 [source_solver_settings.json](../openmodelica_vsg/environment/source_solver_settings.json)。

| 层级 | 设置 | 原文件值 | 含义 |
|---|---|---:|---|
| `powergui` | `SimulationMode` | `Discrete` | 电力电路采用离散模式 |
| `powergui` | `SampleTime` | `1e-4` s | 电路采样间隔 100 μs |
| `powergui` | `SolverType` | `Tustin` | 电路离散积分方法 |
| `powergui` | `Interpol` | `off` | 关闭插值 |
| `powergui` | `NonlinearTolerance` | `1e-4` | 电路非线性迭代容差 |
| `powergui` | `nMaxIteration` | `100` | 非线性迭代次数上限 |
| `Simulink` | `SolverName` | `ode23tb` | 连续状态求解器 |
| `Simulink` | `RelTol` | `1e-2` | 相对容差 |
| `Simulink` | `AbsTol` | `1e-1` | 绝对容差 |
| `Simulink` | `AutoScaleAbsTol` | `off` | 关闭绝对容差自动缩放 |
| `Simulink` | `MaxStep` | `1/60` s | 最大连续积分步长 |
| `Simulink` | `InitialStep` | `auto` | 初始连续积分步长自动选择 |
| `Simulink` | `StartTime`、`StopTime` | `0` s、`20` s | 原文件默认时间范围 |

　　`powergui` 还保存 `AutomaticDiscreteSolvers=off`、`DisableSnubberDevices=off` 和 `DisableRonSwitches=off`。`LoadInitialState=off`，`InitialState=xInitial` 虽有名称，原文件并未开启加载初始状态。上述数值来自 SLX 中的 `simulink/systems/system_root.xml` 与 `simulink/configSet0.xml`。

　　`powergui` 中另有潮流参数 `Pbase=100e6` W、`Iterations=50`、`ErrMax=0.0001`。`ErrMax` 不作为时间积分容差使用。电路初态字段 `x0status=blocks`。本地尚无源环境运行记录可核实最终初始化值。

　　当前 OpenModelica 入口的未来默认值为 DASSL 相对容差 `1e-2`，内部最大步长 `1e-4` s。该步长取原电路采样间隔。原 `ode23tb` 的绝对容差 `1e-1` 和最大步长 `1/60` s 没有逐项映射为 DASSL 的全状态设置。该默认值尚未重新运行整网验证。[现有负荷扫描](../openmodelica_vsg/reports/load_sweep.md)使用过 `1e-6`、100 μs；500% 复核使用 `1e-7`、50 μs。这些是历史实验设置，不代表原 SLX 的精度。每组真实设置以其 `metadata.json` 为准。

## 电气网络和元件

　　SLX 含 21 个系统 XML、540 个模块和 640 条连线。根系统含 34 条三相 PI 线路、13 台双绕组变压器、19 个三相 RLC 负荷、10 个 VSG 子系统和 1 个三相故障块。根系统还含 40 个三相 V-I 测量块，其中 39 个有数字母线名。[拓扑提取记录](../openmodelica_vsg/reports/topology.md)保存了各模块 SID、端口和接线。

　　10 台 VSG 中，VSG1 经变压器 SID 2812 接母线 39。其电源侧没有数字母线标签。其余 VSG 的接入位置详见拓扑提取记录。现有接线不能仅凭 IEEE 39 标准母线编号推断，VSG4 和 VSG6 的直连接点分别标作母线 21 和 24。

　　参数脚本的线路表有 46 行。线路参数使用 100 MVA 基准，按每行的额定 kV 换算。脚本以 $Z_b=V_b^2/S_b$ 计算阻抗基准，再以 $R=R_{pu}Z_b$、$L=X_{pu}Z_b/(120\pi)$、$C=B_{pu}/(120\pi Z_b)$ 换算。线路实例中的特殊参数表达式按 SLX 原样使用。[元件提取记录](../openmodelica_vsg/reports/components.md)列出这些表达式及其数值。

　　13 台变压器中，10 台为一次侧 `Delta (D1)`、二次侧 `Yg`；3 台为 `Y`/`Y`。原块关闭饱和。绕组电阻与漏抗表达式引用脚本中的 `s=10`。19 个负荷均为接地星形，感性和容性额定无功均为零。负荷块的 `LoadType=constant PQ` 用于潮流初始化；运行电路仍为被动 RLC 恒阻抗负荷。额定功率不等于电压改变后的实际功率。

　　额定有功最大的原负荷位于母线 8，SID 为 1914。其额定有功为 522 MW，额定线电压为 `345000*0.954036=329142.42` V。后来施加的负荷阶跃以该原负荷的额定电导为基准。[负荷扫描报告](../openmodelica_vsg/reports/load_sweep.md)记录了新增支路，不应将该支路视作原 SLX 自带负荷。

　　原故障块 SID 2725 为三相接地故障。合闸命令在 10 s，分闸命令在 10.7 s。每相故障电阻为 0.001 Ω，接地电阻为 0.01 Ω。缓冲支路电阻为 1 MΩ，电容原值为 `inf`。每台 VSG 的三相输出各经过 0.01 Ω、1 mH 的 RL 支路。

## 10 台 VSG 的有效控制设置

　　十台 VSG 使用相同的控制结构，但内层 Mask 将 `M`、`D` 绑定到各机外层参数表达式。VSG1 的 Mask 惯量表达式为 `M3`；VSG2 有效 `M2=0.02、D2=0.02`，VSG1 与 VSG3 有效 `M=0.2、D=0.2`，其余七台为 `M=0.02、D=0.2`。有功误差以每台 1000 MW 为基准。控制路径的静态提取结果为：

$$e_P=(P_{set}-P_{meas})/10^9$$

$$M_i\dot{\Delta\omega_i}=e_{P,i}-D_i\Delta\omega_i$$

$$\omega=\Delta\omega+120\pi,\qquad\dot\theta=\omega$$

　　受控电压源的三相幅值表达式为 `(22000/1.732)*1.414` V。三相正弦分别取相角 $\theta$、$\theta-2\pi/3$ 和 $\theta+2\pi/3$。源文件以十进制 `1.732` 和 `1.414` 计算，不使用精确根号替换。该路径没有母线电压闭环调节或电流限幅模块。[控制提取记录](../openmodelica_vsg/reports/controls.md)保存完整连线证据。

| VSG | 控制器内部 $P_{set}$，MW | VSG | 控制器内部 $P_{set}$，MW |
|---:|---:|---:|---:|
| 1 | 100 | 6 | 650 |
| 2 | 277.303 | 7 | 560 |
| 3 | 750 | 8 | 540 |
| 4 | 632 | 9 | 530 |
| 5 | 508 | 10 | 250 |

　　脚本 `p0` 列表与部分内部 $P_{set}$ 不同。内部常数沿实际连线进入控制器。脚本的逐机参数经各机内层 Mask 绑定表达式进入控制路径，VSG1 惯量绑定至 `M3`；其中 `D2=M=0.02`、`M3=D=0.2`。旧版提取器忽略 Mask 后得出的“未引用逐机参数”结论已撤回。模型 `M` 与物理惯量 $J$、模型 `D` 与 SI 阻尼的换算尚未约定。

## 测量和核实范围

　　根层数字母线测量块输出三路线电压瞬时值。VSG 内部测量块输出对地相电压与电流。内部功率块输出瞬时有功和无功。比较电压时，母线线电压与 VSG 相电压必须分开记录。具体信号口径见[参考轨迹协议](../openmodelica_vsg/reports/reference_protocol.md)。

　　已验证：本记录所列文件哈希与本地文件一致；求解器和 `powergui` 值存在于 SLX XML。用户提供的 MATLAB 工作区及 `slResolve` 输出核对了逐机 Mask 有效参数。`Add1` 未连接输入的有效数值、传递函数的编译默认值、受控电压源初始化效果及完整原模型数值轨迹仍缺少可复算导出证据。旧 OpenModelica 结果采用错误的逐机 M/D，不能作为原 Simulink 数值等价性的证明。
