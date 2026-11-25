# 三台同步机七台 VSG 模型运行条件审查

　　审查对象为 `IEEEcase39_3台同步机7台VSG/NE39bus.slx` 及同目录文件。此次仅静态读取 SLX、备份与缓存，并检查本机命令和部署文件；没有启动混合模型仿真。全 VSG 的 `openmodelica_vsg` 结果不属于该模型。

## 模型事实

　　主 SLX 的 SHA-256 为 `908c49b4c3901403758a4c2970d738c32b7b577b3b572832048d3383f2397a9e`。根系统有 7 个 VSG 子系统和 3 个同步机子系统，名称为 `SM_10`、`SM_2`、`SM_5`。三台机器均引用 SPS 库块 `Synchronous Machine pu Fundamental`，采用凸极转子、机械功率输入、`[1000000000 22000 60]` 的额定参数及关闭的饱和选项。同步机内部还含 `Generic Power System Stabilizer` 与 `ST1A Excitation System`，不能由全 VSG 控制器代替。

| 子系统 | 同步机 SID | 定子参数原文 | 机械参数原文 | 潮流 Pref 原文 |
|---|---|---|---|---|
| `SM_10`，SID 2964 | `2964:38` | `[0 0.125 0.875 0.875]` | `[4.2 0 1]` | `0.25` |
| `SM_2`，SID 2965 | `2965:38` | `[0 0.35 2.6 2.6]` | `[3.03*2 0.2 1]` | `0.52081` |
| `SM_5`，SID 2966 | `2966:38` | `[0 0.54 6.16 6.16]` | `[2.6 0 1]` | `0.508` |

　　三台机器的 `Field` 均为 `[5.79E-04 0.114]`，`Dampers1` 均为 `[1.17E-02 0.182 1.97E-02 0.384]`，`Dampers2` 均为 `[0.0652 0.5134 0.0287 0.2553 7.765e-3 0.9167]`，`InitialConditions` 均为 `[0 0 0 0 0 0 0 0 1]`。这些是 SLX 实例表达式，尚未由兼容 SPS 运行环境给出求值后的完整状态。

　　故障块 SID 2725 的 `SwitchTimes` 原文为 `[10  10.63]`，初态为开，A/B/C 与接地故障均启用；故障电阻 0.001 Ω、接地电阻 0.01 Ω、snubber 电阻 1 MΩ、电容 `inf`。所以可从静态配置确认 10 秒故障投入命令、10.63 秒断开命令，两个命令相隔 0.63 秒。SPS Breaker 的触点实际开断还取决于各相电流过零，不能把 10.63 秒当作三相共同实际开断时刻。powergui 为 Discrete、Tustin、采样间隔 100 微秒；模型 StopTime 为 20 秒。

## 本机可执行性

　　PATH 中未发现 `matlab`、`octave` 或 MATLAB Runtime 启动命令；系统库缓存、常见安装目录及当前项目中也未发现 MATLAB Runtime 主库或部署程序。原目录和打包 ZIP 中只有主 SLX、R2022a 备份、`NE39bus_data.m`、`.slxc` 与 `slprj/sim/varcache` 缓存，没有可执行文件、FMU、MEX 或 Simulink Compiler 部署包。`.slxc` 的 13 个成员仅为 R2023a 变量缓存、校验文件与元数据，不包含可独立运行的模型二进制。[MathWorks 对 MATLAB Runtime 的说明](https://www.mathworks.com/products/compiler/matlab-runtime.html)限定其用于已编译应用或组件；单独的 `.slx` 与 `.slxc` 不能作为部署应用运行。

　　主 SLX 的 `PreLoadFcn` 使用 Windows 绝对路径调用 `NE39bus_data.m` 与 `wind_model.m`。当前目录和原 ZIP 均缺少 `wind_model.m`；即使以后取得兼容 MATLAB，仍需取得该脚本或经源模型所有者确认其作用，并在模型副本中修正回调路径。R2022a 备份的 `PreLoadFcn` 是相对调用 `NE39bus_data` 并设置 PSS 变量，但备份 SHA-256 为 `31d7aaf6f80f31923101e6041dff69f243646f9140e4c1147be3cf2765212a3d`，与主 SLX 不同；不能将备份运行结果当作主模型结果。

　　现有 `openmodelica_vsg` 的提取器和 `Network.mo` 均以 `IEEEcase39_全VSG/NE39bus.slx` 的哈希与十台 VSG 源为边界，`Controls.mo` 没有上述同步机、励磁器或 PSS 模型。因此 OpenModelica 已有 B0、F0、阶跃及负荷扫描产物仅对应全 VSG 模型，不能说明混合模型的 0.63 秒故障响应。

## 缺少的条件

　　若要运行主混合 SLX，需要兼容该文件及所用 Specialized Power Systems 库的 MATLAB/Simulink 环境、可解析的所有模型回调与脚本依赖、源模型所有者确认的初始化与仿真配置，以及在该环境中取得的运行日志和轨迹。若改走 MATLAB Runtime，须另有用 Simulink Compiler 生成、包含模型与依赖的部署应用；当前文件集合中不存在这一产物。若改走 OpenModelica，须另行提取混合拓扑并实现三台同步机及励磁/PSS 和初态映射，再对源轨迹验证。本轮没有满足任一路径的运行条件。
