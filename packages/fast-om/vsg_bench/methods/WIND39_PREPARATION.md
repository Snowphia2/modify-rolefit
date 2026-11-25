# GRID39-Y8风场混合地图准备

　　wind39.py建立MATPOWER39派生的混合网准备模型，保留39母线和46条原支路，保留原正负物理负荷，源角色为38/39母线两台SG、30/31/32/34/33/35/36/37母线八个储能VSG与八个风场GFL端口。RL agent只对应八台储能VSG，GFL注入不成为额外动作槽。电气坐标为342维，二相及三相故障均仍受零序数据缺失边界约束。

　　原始case39运行点有31母线出力超过声明上限。准备步骤将31母线保留为PV、39母线设为平衡源，并把原声明有功裁到机组范围；电压设定点先裁到母线范围，再执行PV转PQ的无功限制准备。该处理是公开的运行点假设，不能称为原始标准IEEE39动态运行点。

　　风场有功取准备运行点的母线发电减去每台15 MW储能VSG dispatch，额定视在功率取有功幅值的1.1倍，端口并联电容按额定值的1%登记。物理RLC负荷表保持原网络负荷，潮流PQ表用于平衡校验；二者不混用为“负电阻负荷”。初态Norton电流由风场PQ与母线电压计算，加入电气状态平衡方程，342维完整RLC初态残差为3.1575e-13 pu，GFL C++电流与初态电流误差为2.665e-15 pu。

| 角色 | 数量 | 位置 | 当前职责 |
|---|---:|---|---|
| SG | 2 | 38、39 | 经典固定EMF、H=4 s、5%下垂、0.4 s调速器，后续需励磁/PSS升级 |
| 储能VSG | 8 | 30、31、32、34、33、35、36、37 | RL动作为M/D，30 MVA、15 MW、H=2 s、5%下垂 |
| 风场GFL | 8 | 与储能同母线 | 100 MVA基准GFL；当前由独立PLL、电流限幅和P/Q动态注入 |

　　native_wind39.py将GFL模型从理想瞬时电压坐标升级为显式同步参考框架：10 Hz PLL、0.707阻尼、5 ms电压滤波、2 ms电流状态、0.1 s有功滤波，仍保留0.1 pu低压正则化、1.2 pu电流上限和额定视在功率径向限制。风场退出语义为停止Norton电流注入并保留端口滤波电容；退出不会自动重接，也不将通信故障引入系统。

　　无事件2秒独立Modelica/IDA/KLU探针通过频率门槛：最大频率误差4.230e-9 Hz，首次失步为-1，结果支持GFL动态模型在该准备运行点的短时数值执行。W2在0.1秒退出的1秒探针完成，风场有功与无功注入均归零，实际事件采样与命令时间差约111 ns。两个探针都明确`envpool_integration_complete=false`，尚未形成EnvPool批量运行、训练快照、45秒场景或风场容量资格。

　　当前风场模型不能回答低SCR PLL失稳、真实LVRT无功优先、PWM/LCL限流、风轮/DC能量、热容量或断路器重接问题。GRID39-Y8的正式场景需要先将GFL状态和Norton接口接入EnvPool C++ SparsePlant、快照与观测，再生成同源Modelica参考和8/5/12 split；完成前不得把准备模型作为论文复现或正式baseline。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_wind39 \
  --end 2 --output NEW_WIND39_NATIVE_PROBE
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_wind39 \
  --end 1 --wind-exit .1 --output NEW_WIND39_EXIT_PROBE
```

## EnvPool PLL核心准备

　　`components/gfl_pll.h`实现与`gfl_modelica.GFL_PLL_MODEL`相同的连续时间状态导数和电流输出。七状态顺序为filtered P、PLL angle、PLL integrator、filtered vd、filtered vq、id、iq。输入为三相瞬时电压、P命令、可用P、Q命令和在线掩码。所有功率采用W/var，电压采用V，电流采用A，角度采用rad。

　　在线掩码仅控制端口电流，内部状态仍按原生模型继续演化；不能把退出风场从状态数组删除。限流分别作用于电流命令与输出，积分抗饱和规则保留原生方程。该头文件未接入SparsePlant，也未改变现有EnvPool扩展。耦合实现仍需在每个电气子步同时推进GFL状态、Norton注入与电气状态，并把七状态写入快照/恢复、诊断和初态合同。

　　`test_gfl_pll.py`真实编译执行C++不变量测试，覆盖旋转坐标稳态P/Q、零序电流为零、离线端口零注入、径向电流限制、零电压有限性、PLL积分抗饱和与可用功率限制。该测试支持组件公式与物理不变量，未构成耦合电网数值资格或Modelica动态轨迹对拍。

　　独立动态对拍工具`python -m vsg_bench.gfl_pll_probe --output <new-directory>`使用IDA与C++ RK4比较0.4秒七状态和电流轨迹，保留事件对齐与二进制摘要。`gfl_pll_native_component_probe_v2`通过，最大三相电流差0.02280A、PLL相角差1.484e-10rad。该证据仍限于独立组件。

## GFL旋转坐标注入与状态接口

　　`components/gfl_bank.h`新增多端口GFL状态容器，将母线旋转复数电气坐标还原为瞬时三相电压，以与原生相同的sqrt(2/3)电压/电流基准进行Norton电流注入，输出各端口七状态导数和电流/功率诊断。母线端口使用零基索引，未注入的电气坐标保持零；在线掩码仅控制端口电流。当前合同为60Hz共同电气基准，其他频率明确拒绝。

　　容器提供重置及七状态快照/恢复，恢复先核验维度与有限性再更新状态。`test_gfl_bank.py`与`test_gfl_pll.py`两项真实C++编译执行通过，覆盖旋转坐标回代的70MW功率、非目标母线零注入、退出零注入和错误快照拒绝。接口尚未接入SparsePlant子步、projection或EnvPool模型导出，不能据此声明GRID39-Y8可执行或已通过耦合资格。

## SparsePlant耦合原型

　　可选风场端口现已接入SparsePlant电气子步、代数投影和schema5快照。注入使用平衡alpha/beta电流重建正序复数RHS，不能只保留瞬时电流而令正交分量为零。`envpool_wind39_probe`使用私有扩展导出并执行原型；0.1秒无事件对拍通过，最大频差3.211e-9Hz、电压差0.001894V、功率差7.811W。当前正式map注册仍为preparation，退出/短路、长时、完整诊断及批量训练接口未通过资格。

## 风场退出扰动精度阶梯

　　新增`compare_wind39.py`，对同初态、同事件、同时间网格的独立Modelica/EnvPool记录进行完整电气与七状态对拍，检查非有限值、快照重放，并冻结产物摘要。频率门槛0.001Hz、相角0.1度、功率10kW、电压1V；七状态按字段分别设门槛。协议测试使用合成fixture验证电压失败保留、事件不匹配及非有限轨迹拒绝；与GFL C++不变量合计4项通过，用时1.60秒。

　　W2在0.05秒退出、观察至0.1秒的真实耦合对拍，10μs和1μs均未通过功率/电压门槛，失败记录完整保留。步长降至0.5μs后通过全部门槛，最大频差1.336e-7Hz、相角差6.218e-10rad、功率差4042.601W、电压差0.53760V，七状态也通过，快照重放一致。通过产物为`wind39_envpool_w2exit100ms_0p5us_v1/comparison.json`，参考`wind39_native_w2exit100ms_coupling_v2`。

　　该结果仅验证0.1秒固定动作W2退出，不能扩展为长时、任意事件位置、短路或学习策略资格。退出瞬态需要比无事件更细的积分步长，正式suite需逐场景精度验证；性能与训练预算尚待评估。默认扩展未替换，冻结历史任务继续运行。

## 0.5秒退出对拍与既有地图回归

　　私有源码副本`wind_extension_regression_v1/runtime`使用新增风场扩展，既有33/39/118/混合网推进与快照专项47项通过，用时71.69秒，日志`wind_extension_regression_v1/pytest.log`明确记录实际导入副本路径。该回归对应冻结物理实现，尚未替换默认扩展或重新发布当前源码整套资格。后续已把GFL头文件纳入实验和电气快照源码摘要，避免遗漏编译依赖。

　　W2在0.2秒退出、观察到0.5秒的真实对拍使用0.5μs步长，通过既定电气与七状态门槛：频差1.328e-7Hz、相角差3.497e-9rad、功率差4051.852W、电压差0.53761V，快照重放一致。时钟最大累计差3.320e-12秒，比较器按既有1e-9秒事件容差核验并记录，不修改电气门槛；协议测试覆盖微小浮点差接受与微秒采样错位拒绝。产物为`wind39_envpool_w2exit500ms_0p5us_v1/comparison.json`。该证据未扩大到长时、短路或正式suite。

## 风场三相短路首项对拍

　　风场原生参考与EnvPool探针已接入共同电气EventSpec清单，记录fault_active和三相actual_open，比较器核验事件身份、触点状态/时间及远离切换边界的故障状态错位。母线3三相接地在0.05秒投入、0.10秒申请清除，Rf=.001Ω、Rg=.01Ω，保留原线路，观察至0.20秒。

　　默认原生容差1e-9/maxStep100μs下，EnvPool0.25μs与0.0625μs均未通过严格功率/电压门槛，失败轨迹保留。原生参考改为容差1e-11/maxStep1μs后，Network.mo逐字保持相同；与既有0.0625μs候选对拍全部通过：频差6.307e-8Hz、相角差6.452e-9rad、电网功率差2207.559W、电压差0.10157V、风场有功差1538.193W、无功差1605.095var。三相开断时间差4.201e-12秒，fault_active无远边界错位，快照重放一致。原生精度差单独记录于native_precision_comparison.json，不将旧参考误差归因于RL方法。

　　通过产物`wind39_envpool_fault3_50ms_200ms_0p0625us_v1/refined_reference_comparison.json`只覆盖该短时固定动作故障，未发布长时、其他故障位置或学习策略资格。风场事件/比较器相关8项回归及5项协议测试通过。

## 风场与同母线储能的设备身份

　　EventSpec新增wind_trip，target为一基风场编号1至8，unit固定wind_index，退出永久生效，重连拒绝。该事件只允许GRID39-Y8；source_trip继续表示指定母线的SG/VSG源触点。wind_probe_events.split_events将GFL退出单独形成Norton端口在线时刻，其他电气事件交由混合网求解器，避免风场与同母线VSG互换身份。

　　原生参考与EnvPool探针都支持显式wind_trip清单。真实`wind39_explicit_w2_exit30ms_v2`在0.02秒退出W2、观察到0.03秒，风场P/Q为零，同母线31的储能VSG保持operating=true且功率非零，快照重放一致，证据device_identity.json已保留。设备索引、重复退出和其他地图拒绝等专项共9项通过，用时0.62秒。

　　`catalog_wind39_y8_preparation_v3`新登记8/5/12清单，旧清单保持历史版本；wind_exit现在使用W2编号2，未以母线source_trip冒替。新清单仍为registered_preparation_not_executable，统一EnvPool benchmark adapter、完整RL观测和长时数值资格尚待完成。由于新增事件schema源码，刚完成的33/原39 v3资格属于变更前冻结版本，当前严格消费需在schema稳定后重新验证，不以旧摘要标记当前工作区合格。整体goal保持active。
