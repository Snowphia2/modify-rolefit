# 实施状态

目标已建立，预算1000M tokens。完整任务保持active。此文件记录已实现和待实现内容，不替代实验产物。

## 当前进度

　　以下为当前执行状态，后续段落保留各阶段的历史证据。EnvPool用于训练及批量评价，独立OpenModelica用于数值核验；原envpool_openmodelica_lab保持只读依赖。

| 范围 | 当前状态 |
|---|---|
| 33径向与联络线地图 | 各25个45秒固定控制工况完成独立原生资格及EnvPool迁移核验 |
| 混合39节点与IEEE9 | 当前版本各25个固定控制工况通过；混合39三方法五种子任务已启动，IEEE9任务在冻结资格实现中运行 |
| 参数化弱网 | 2/4/8台VSG的登记套件已完成固定控制资格；当前4台版本重新核验通过 |
| 方法比较 | 33、9、混合39采用独立PPO、独立SAC、MAPPO-STAB；正式多方法五种子最终统计尚未完成 |
| RL设计比较 | 33网四种MAPPO profile采用共同信息及容量合同，五种子任务运行中 |
| 学习策略原生反馈 | IEEE9一条45秒增载通过；50ms短路采用原生接点时钟分段和12.5μs EnvPool后通过，原100μs学习评价仍超频差门槛 |
| 测试 | 风场扩展冻结版本完整287项通过，用时276.04秒，进程正常退出；新增统一风场适配器专项检查另行记录 |
| 风场GRID39-Y8 | 2SG、8储能VSG、8GFL风机已接入统一EnvPool单环境/并行接口与轨迹评价；45秒套件尚未取得数值资格 |
| 后续范围 | 118完整套件、风场长时资格、Kundur、其他负荷模型、正式CCT与方法比较继续实施 |

| 模块 | 状态 |
|---|---|
| Scenario与Task/Event schema | 已实现基础校验与哈希 |
| 频率/同步/恢复/失步指标 | 已实现；新增首次进入、再次离域、功率变化与研究安全指标 |
| 39/118短路adapter | 已实现，支持零或单点现有阻抗短路 |
| 固定参数与倍率动作 | 已实现 |
| ADAPTIVE_BENCH_SIGN_ROCOF | 自定义反馈律、物理时间滤波、统一范围与退出掩码；33/118执行及validation选择/冻结载入预检完成；论文传统律仍待取得方程 |
| JSON评估CLI与原始轨迹 | 固定与冻结学习策略均已实际运行；新增源码快照与哈希 |
| 118多节点负荷/源给定 | 已实现；1秒负荷脉冲原生IDA对照通过，其他场景需逐项验证 |
| 39多节点负荷/线路事件 | 待实现及原生核验 |
| Kang PPO / Yang SAC | 独立actor基线适配已实现；真实118各32联合步训练及冻结评估完成 |
| MAPPO-STAB | 四种观测/reward消融已接入训练与冻结策略；真实118完成112步单场景及448步多场景预检 |
| Suite与固定参数调优 | 分割/去重/多场景采样已实现；实际完成4组固定参数验证选择预检 |
| 故障时长网格 | 冻结控制扫描及连续边界/非单调通过点分开记录；33网倍率1/4实际多时长扫描正在运行，未报告边界 |
| 118线路开断/恢复 | 有限串联电阻接点、保持电气状态；1秒快速后端与原生IDA比较通过 |
| 118源退出 | 永久有限电阻开断、有效机组指标/在线窗口、独立PPO/SAC及共享MAPPO训练掩码已接入；100μs快速积分通过1秒IDA对照；公共快速后端与IDA入口已开放，FMI入口仍待有效机组输出资格验证 |
| Native118 | 独立Modelica源码与IDA参考执行；负荷/短路/线路预检通过数值比较 |
| Native FMI闭环 | 固定参数与冻结MAPPO-STAB均完成1秒仿真并通过对照；新增双实例隔离/M/D原生读回验证；CVODE密集求解较慢，长时段/短路学习闭环未验证 |
| GRID33-K2 / TIE | 两名agent/三个监测源、315/318电气坐标、潮流初态及原生IDA；负荷脉冲/孤岛/三相短路及静态联络线1秒gate通过；45秒任务与清单验证运行中，单相故障仍待实现 |
| 其他新地图、混合网、图方法 | 后续阶段 |
| 正式多seed效果比较 | 尚未执行 |

## 已运行产物

真实电气预检位于`outputs/vsg_bench/`。短预检使用1秒或更短观察窗、小网络与32–448联合训练步，仅证明接口链路可以执行，不构成正式学习收益结论。45秒固定原参数验证suite已完成6个场景，尚需各场景完整原生数值验收。

| 产物 | 证据 |
|---|---|
| ieee118_no_fault_probe_v1 | 1秒无扰动，最大频差约6.25e−8Hz；早期metrics实现尚将确认等待计入异常，后续已修复，此目录保持原记录 |
| ieee118_load_pulse_probe_v1 | 59母线名义+10MW，0.2s投入/0.4s撤回，事件日志有效 |
| ieee118_short_fault_probe_v1 | 69母线0.2–0.3s命令短路，各相实际开断约0.3020/0.3076/0.3048s；存活但到1s未回稳 |
| ieee39_no_fault_probe_v1 | 0.2s源启动有明显瞬态，不能代替稳态无扰动测试 |
| kang_118_execution_probe_v1 | 32联合采样步、梯度更新、检查点 |
| yang_118_execution_probe_v1 | 32联合采样步、逐机经验池和SAC更新、检查点 |
| kang_118_frozen_probe_v1 | 冻结PPO策略闭环运行1秒；源码快照、checkpoint哈希、原始轨迹 |
| yang_118_frozen_probe_v1 | 冻结SAC策略闭环运行1秒；同类证据 |
| mappo_stab_118_execution_probe_v1 | 112联合步、54agent、窗口RMS与变化/因果上下文、异常时间potential奖励、检查点 |
| mappo_stab_118_frozen_probe_v2 | 1秒冻结策略快速后端闭环完成；v1因numpy布尔值JSON导出问题失败，保留原错误记录 |
| mappo_stab_multiscenario_probe_v2 | 448联合步，实际完成负荷和源给定两种不同场景回合，7次rollout更新 |
| fixed_validation_selection_probe_v1 | 1/4倍率的4组固定参数，只在validation上选择，保存全部候选结果 |
| native118_load_pulse_validation_v1.json | 快速与原生IDA最大频率差5.14e−6Hz、相对角差0.000117°，限定1秒预检 |
| native118_short_fault_coarse_validation_v1.json | 最大频率差0.000433Hz、相对角差0.008812°，结果标签一致 |
| native118_short_fault_fine_validation_v1.json | 全100μs快速后端与原生差0.000182Hz/0.005683°，限定1秒 |
| fmu118_load_pulse_export_v7 | 保留全电气状态、可读测量量、M/D实时输入，100μs切除检测从命令时刻开始 |
| 118_line1_open_restore_validation_v1.json | 线路1在0.2s开断、0.4s恢复，最大频差5.69e−6Hz、相对角差0.000187°，限定1秒 |
| fmu118_fixed_adaptive_validation_v1.json | 最大通信步长10ms、事件对齐，固定参数1秒对照误差6.70e−8Hz/7.34e−7°；运行362.6秒 |
| fmu118_fixed_strict_validation_v1.json | 固定100μs通信，固定参数1秒对照误差2.29e−6Hz/0.0000616°；运行1082.2秒 |
| grid118_45s_validation_fixed_original_v1 | 6个验证场景全部存活并回稳，无无效结果；回稳均值3.218s、P90为5.074s，异常时间均值1.790s；限定固定参数快速后端 |
| 118_source69_exit_validation_v1.json | 69母线0.2s永久开断，1ms积分对照未通过频率门槛，最大频差0.00185Hz、相对角差0.0732°；保留失败证据 |
| 118_source69_exit_fine_validation_v1.json | 同场景100μs积分对照通过，最大频差0.000185Hz、相对角差0.00735°；有效源从54变为53；1秒存活但未回稳 |
| 118_source69_exit_fine_validation_v2.json | 同时核对有效源历史一致，连接源最大频差5.83e−6Hz；全计算状态门槛仍通过 |
| 三种方法的118_source_exit_execution_probe_v1与frozen_probe_v1 | Kang PPO、Yang SAC、MAPPO-STAB各112联合步、一个完整回合、冻结1秒评估完成；均存活但未回稳，有效源53；仅为执行预检 |
| mappo_stab_118_FMI_closed_loop_validation_v1.json | 相同冻结checkpoint、运行期读测量量并更新M/D，最大频差5.51e−6Hz、相对角差0.000121°；1秒负荷脉冲，两后端均回稳，原生运行359.5秒 |
| fmu118_runtime_isolation_input_probe_v1 | 两个实际FMU实例使用独立临时资源；一实例M/D倍率4/2，另一个保持1/1，原生输入读回正确，推进10ms后时间分别0.01/0，资源清理通过 |
| 118_source69_exit_factor4_validation_v1.json | 固定M/D倍率4，退出源在事件时刻回到baseline；最大频差0.000185Hz/角差0.00735°，连接源最大频差1.46e−6Hz；1秒对照通过 |
| grid118_v3_45s_validation_additions_fixed_original_v1 | 新增6个45秒场景全部存活/回稳，回稳时间均值4.971s、P90为7.535s；仅固定原参数快速后端 |
| 118_source69_exit_45s_validation_gate_v1.json | 45秒快速/原生源退出对照通过，最大频差0.000185Hz、角差0.00737°，连接源最大频差5.83e−6Hz，退出后6.06s回稳 |
| grid118_v3_validation_fixed_original_rescored_v1 | v3完整12个验证场景按当前指标重评分，均存活/回稳；回稳均值4.095s、P90为7.374s；保存12项原始artifact引用及哈希，未重复仿真 |

源退出的正式数值验收当前采用100μs积分。1ms结果的最大误差出现在已经退出的计算振荡器，仍连接源最大频差约3.06e−5Hz；全计算状态门槛仍保留，未因退出掩码而放宽。源退出后actor样本与熵/KL统计排除退出源，团队价值保留全团队转移；独立PPO在退休转移上终止局部bootstrap，SAC保存退休转移并终止bootstrap，后续退休样本不入池。Yang邻居均值和参数均值按当前有效机组计算，这是原论文未明确规定部分的benchmark适配。

## 原生FMI验证运行信息

已停止v6的两个验证实例，原因是无故障区间不必要的100μs采样事件使密集CVODE反复重启；`aborted.json`明确记录，不能作通过证据。v7修复为原有tOff起始检测，并缓存未变化输入。严格100μs通信与事件对齐的自适应通信分别验证，不能混用精度记录。CVODE当前使用密集数值Jacobian，真实原生闭环性能尚待运行结果。

工具句柄83057、96233、49531均已完成，结果已从产物读取。两种FMI固定参数负荷脉冲均通过IDA对照。该证据未覆盖学习策略变化输入、故障峰值电流或45秒场景精度。

冻结MAPPO-STAB原生验证v1因旧manifest未序列化新增可选接点电阻字段而拒绝执行，`invalid.json`保留。兼容修复先核对旧原始scenario的记录哈希，再用默认值展开并比较当前场景；旧FMU及manifest未更改。v2已完成并通过精度对照，工具句柄84724已结束。独立资源实例修复另由实际双FMU预检验证，句柄73705已结束。

## 场景清单

`configs/catalog118_v2/`包含11训练、6验证、11测试配置，统一45秒，10秒投入、脉冲15秒撤回，保证末次解除后至少30秒观察。尚未全部通过原生gate。v1的40秒列表保留为旧配置草稿，不用于正式有限脉冲30秒后观察。首版安全限制为可选研究阈值，未赋予没有设备额定信息的工程安全含义。

`configs/catalog118_v3/`包含21训练、12验证、21测试配置，新增永久切线/5秒后恢复、源退出、短路清除命令与切线同刻发生、双节点同时增载和相隔5秒的名义等MW转移。线路1–5分别为1–2、1–3、4–5、3–5、5–6；移除后均保持网络连通，有限接点平衡PQ/PV代理潮流残差小于1e−8。代理潮流检查不替代动态回稳或设备约束验证。源退出和短路后切线使用100μs积分。

电气去重使用独立split_digest，排除评估时长/阈值、事件标签、事件排列顺序及数值精度差异；原physical_digest继续用于旧FMU契约。suite执行保留无效场景及其异常信息后继续其他场景，并明确有效结果分母；包含无效case的固定参数候选不参与选择。

长时任务71833/59136已完成，新6项快速验证均回稳，45秒源退出原生gate通过。93032/85172的源退出倍率4预检也已完成且比较通过。本轮没有待轮询的长时任务。

退出源的M/D在原生IDA中同样恢复baseline，已用倍率4作数值验证。快速后端在退出事件位于一个决策区间内部时，也在该事件后剩余积分段进行参数投影；专门测试覆盖了15ms退出、10ms决策周期的情形。

## 新地图准备

官方MATPOWER case33bw、case9、case39及LICENSE已按commit固定存放于`data/matpower/`，含来源URL和SHA256；cases.py读取时验证哈希并处理case33bw的kW/kVAr、Ω单位转换。power_flow.py新增任意母线数的平衡PQ/PV运行点求解、相移变压器及开路支路处理，返回各母线总发电注入。实际三个case预检残差分别约1.20e−11/4.73e−12/1.70e−13，见`new_map_power_flow_preflight_v1`，含源码和数据快照；测试独立检查发电、负荷与支路铜损平衡。Q限值、热限制及动态可行性未验收。33/9及混合39动态地图尚未完成，不冒用已有全VSG39模型。

## 本轮33母线实现

`grid33.py`实现独立相RLC descriptor及旋转坐标SDIRK，`native33.py`生成同电气参数的独立Modelica/IDA模型。地图细节见`maps/GRID33-K2.md`。新增control_indices将两名agent与三个源监测槽位分开；actor动作两槽、critic及正常域保留所有仍连接源。旧118/39检查点的默认context_version为1；新33训练使用当前外源/有效源/切线监控的context_version2，维度记录到checkpoint。

三种方法已在33网完成小执行预检：Kang PPO/Yang SAC各8联合步和冻结评估，MAPPO-STAB6联合步及冻结评估；不是正式训练结果。无扰动1秒最大频差约1.83e−8Hz。5MW负荷脉冲1ms旧积分误差0.001026Hz未通过，100μs积分误差1.37e−5Hz/0.000437°通过；初始两次原生导出分别遇到表达式语法和过度固定alias初态问题，旧build.log保留，v3成功。

孤岛和三相短路1秒gate通过，分别见`33_island_validation_v2.json`、`33_fault11_meters_validation_v2.json`。短路10ms采样电压代理最大差1.46V、电流RMS最大差0.238A，无EMT峰值声明。外源开断时有限电阻吸收电感储能，瞬时端口功率大，两后端一致保留；不是工程开关耐受模型。原生事件CSV右极限采样修复已用重复事件组测试覆盖，原始CSV及旧评分保留。H/M及下垂/D转换经过单机阶跃测试。

75项测试通过。当前活跃句柄3441为33孤岛45秒同步/额定频率两任务、M/D倍率1/4的可行性组，共4次快速评估；已完成同步倍率1，存活并在2.85秒回稳。其他结果需继续轮询，额定任务采用显式0.1Hz阈值，不替代默认0.05Hz协议。

静态12–31联络线版本已实现并重新求解初态，R/X各2Ω为补充假设，原始37条支路数据不变，新增支路编号38。`33_tie_load11_pulse_validation_v1.json`通过，最大频差5.52e−5Hz、角差0.00125°。5MW阶跃瞬间11母线电压约111V，两后端均保留，反映理想代数母线与突然恒Z变化的限制，未作工程电压安全结论。

`catalog33_sync_v1`、`catalog33_rated_v1`、`catalog33_tie_sync_v1`各8训练/5验证/12测试case，45秒且100μs积分；额定清单保持0.05Hz默认阈值。训练metadata新增受控源映射和源监测数，map_manifest随训练保存；冻结加载核对动作到源的映射。

3441的4项孤岛可行性组已完成。同步倍率1/4分别2.85/2.78秒回稳；0.1Hz额定任务倍率1到45秒未回稳，倍率4在2.78秒回稳。该阈值为可行性探针，不替代正式额定清单默认0.05Hz阈值。40938的5项33同步验证清单固定原参数运行仍在进行，已完成28母线3.75MW永久增载并回稳。42033的实际故障状态输出原生33预检已完成，`33_fault11_actual_status_validation_v3.json`频率/相角gate通过，10ms实际故障状态样本与快速后端完全一致。实际故障状态输出使低电压宽限使用当前触点状态，未采用计划清除区间。

## 自定义反馈基线与完整固定调优

`methods/ADAPTIVE_BENCH_SIGN_ROCOF.md`记录自行定义的惯量/阻尼反馈方程、局部观测、阈值、0.25–4倍率边界和默认50ms物理滤波时间常数。当前不宣称复现论文传统控制律。33/118真实短预检、原始参数轨迹和method_manifest均已生成；validation上的两组滤波时间常数预检选择20ms，再从选择产物加载冻结执行完成。evaluate/suite新增`--selected-control`，核对validation标记、地图和候选有效性，记录选择文件哈希，拒绝混用checkpoint和参数覆盖。

`grid118_v3_complete_fixed_validation_selection_v1`正在执行完整12项validation清单的M/D倍率1/4四组组合，工具句柄54571。该运行与33验证40938均经实时轮询/进程检查仍运行。此前4组1秒固定调优属于执行预检，不替代本次完整验证选择。

84项测试通过。新测试覆盖反馈符号、按物理时间滤波、退出设备/外源控制映射、真实反馈参数变化、验证选择和冻结加载。

## SAC恢复基础

SACAgent与IndependentSAC新增训练状态序列化和恢复接口，包含actor/twin critic/target、温度参数、三优化器、各机replay环形位置和NumPy采样器，以及CPU Torch随机状态。填满并绕回的replay在weights-only载入后，下一次学习更新的参数、loss、温度及采样器状态与原运行逐项一致。replay先验证整个转移再写入，避免后字段无效时部分污染当前槽位；float32存储溢出明确拒绝。

`checkpoint_state.py`实现118/33/TIE快速电气状态与场景采样器恢复，保存未展开相角、电气坐标、逐相触点/开断时间/电流符号、退出状态及滑移记录。稀疏LU不进入文件，按已知事件重建。恢复核对scenario和电气源码哈希。三张地图在进行中短路与负荷事件保存后，下一决策步所有测量/电气坐标与原运行完全一致。CPU NumPy/Torch/Python随机状态另通过完整流测试。

新SAC训练检查点保存上述学习器和runner快照，真实33网3步中途保存预检见`yang_33_runner_snapshot_execution_probe_v1`；weights-only载入成功，replay各3条、电气时间0.03秒。旧`yang_33_replay_checkpoint_execution_probe_v1`只包含学习器恢复基础，保留旧范围说明。训练CLI续训入口、分段训练与连续训练的整体等价性测试尚未完成；39源模型/FMI物理快照不在当前恢复资格范围。

活跃长时句柄40938与54571仍运行，当前分别已有4/5项33验证case结果和6项118固定候选case结果。目录计数仅表示已有结果，不代表完整suite结束；本轮未重启任何运行。

93项测试通过。

## SAC续训与33完整验证

SAC `--resume`已接入，`--steps`表示新增联合步，seed/batch/hidden/replay容量继承检查点并拒绝覆盖；训练清单、版本及训练/电气源码哈希校验在载入时执行。runner快照版本2明确具备续训资格，旧版本1准备快照不宣称同样资格。首次训练增加Python随机种子固定，与NumPy/Torch统一记录。详见`methods/SAC_CONTINUATION.md`。

真实33网分别在1/3/4步保存并续训到8步，全部学习器/runner字段、loss和回合结果与连续训练逐项一致；多场景及机组退出下后续采样、replay和更新结果一致。独立CLI进程8步与3+5步比较212个tensor和其他所有字段一致，见`yang_33_separate_process_resume_comparison_v3.json`。原v1/v2资格探针保留，各自范围以源码快照为准。

40938的33同步45秒5项验证清单已完成，存活/回稳率均0.8，无无效case。28母线75ms三相短路在10.4443秒失步，其余负荷step/pulse、带0.2MW预增载的外源退出及VSG给定变化均回稳。失败case保留，不能删除后将汇总改为全通过。

25168的完整45秒原生故障参考已完成，同样失步，首次失步约10.4442755秒；触点开断时刻与快速后端相差小于1e−9秒。`33_fault28_75ms_45s_validation_gate_v1.json`最大频差0.001779Hz、相角差0.104139°，略超门槛，记录为未通过。99973正在运行25μs快速积分复测，保持原100μs触点检测时钟。54571的118完整固定参数调优仍运行。

98项测试通过。

## 精度复测与配对比较

99973已完成25μs积分复测，33网75ms短路仍判失步，与原生一致；`33_fault28_75ms_45s_fine25us_gate_v1.json`最大频差0.000134Hz、相角差0.00785°通过。100μs旧gate失败记录保留。当前33清单默认100μs的该case尚不能沿用更细步长的精度结论，正式资格配置应单独采用25μs并重评同一case。

`compare_runs.py`按相同电气case配对并从原始信号重新评分，核对task阈值/期限/决策周期、数据与动态源码快照；生成report.json、cases.json及CSV，保留失步、超时和无效记录。失败恢复时间按请求期限截尾，无效case明确显示覆盖率并使完整配对资格为false。置信区间仅对当前场景清单重采样，不宣称训练seed置信区间。可用信息、训练预算和原生gate另需核验。

真实2项33网1秒脉冲的固定/自定义反馈链路已运行，见`paired_feedback_comparison_execution_probe_v1/comparison_v2`。两种方法均存活且1秒内未回稳，受限恢复时间均0.8秒。其频率ISE不同，不构成正式方法性能排序。测试覆盖提前失步、不删无效pair、不同task拒绝及不同动态版本拒绝。

54571的118完整固定调优仍运行，本轮实时轮询保持原进程。当前新增比较器尚未包含多训练seed的层级汇总；其接口明确为每方法一份冻结run。

102项测试通过。`configs/qualification33/fault28_75ms_validation25us.json`已发布该case的25μs数值资格配置，manifest记录gate文件哈希及100μs接点检测时钟；只覆盖单case，不将整张地图清单标为全数值通过。

## 故障边界扫描实施

frontier入口增加固定倍率、自定义反馈和验证选定控制器加载。存活任务通过条件补充安全及触点已解除；无效case保留并继续其他时长，整组不给边界。报告记录命令及逐相实际时长，后续版本补充请求/实际清除后观察窗；扫描开始时加载的源码版本以产物快照为准。新validate gate同时核验逐相实际开断状态和时刻，不能因频率/相角相同而忽略触点误差。33网25μs失步复测的接点误差约9.75e−10秒，扩展gate通过。

真实33网两个固定控制扫描已启动：52913为倍率1，52318为M/D倍率4；各0/25/50/75/100ms，2秒投入，35秒期限，25μs积分。每个命令切除后至少30秒观察。两进程经实时检查仍运行，当前尚未形成边界报告。54571的118完整固定调优也仍运行，首候选已有9项case，源退出项正在运行，尚未形成选定参数产物。

106项测试通过。新增测试覆盖无效扫描不伪造边界、安全失败不计存活通过、触点状态/时刻不匹配拒绝gate。详见`methods/FAULT_FRONTIER.md`。

## 训练课程

TrainingCurriculum限定train suite，阶段0开始且递增，成员身份不超训练清单，末阶段覆盖全部训练case。ScenarioSampler在下次回合重置按累计联合步数选阶段，再均匀选择场景；不修改正在执行的电气事件。PPO/SAC/MAPPO共用接口，report和checkpoint保存实际阶段/步数/scenario历史。采样器快照版本2新增进度/历史校验，拒绝伪造阶段和越界成员。

实际33网12步预检完成：Kang PPO与MAPPO均在第4步进入第二阶段，第8步后选取负荷case；SAC在第3步保存并续训跨课程门槛，测试的更新/回合/采样历史与连续训练一致。当前CLI v2探针采用新版采样器快照，产物为`sac_33_curriculum_first_probe_v2`及continued版本；早期v1保存的是当时接口范围，保持原记录。

`configs/118_curriculum_v1.json`发布21个训练case的4/12/21场景集合，门槛0/50000/150000联合步，按事件类型/幅度启发式指定顺序；仅为声明配置，尚未运行完整课程训练或验证收益。无课程消融使用相同train suite全集合，课程不能被归为STAB reward独有收益。详见`methods/TRAINING_CURRICULUM.md`。

111项测试通过。54571的118固定调优首候选12项已全部回稳，已开始后续候选，未完成整组选择。52913/52318的故障扫描仍在首个零故障长时点运行，经工具及进程检查仍活跃；尚未发布任何边界，不因运行较慢重启。

## Kang式PPO续训

独立PPO新增完整learner保存/恢复，包含各actor/value、优化器及随机状态；统一train入口扩展--resume并保存pending rollout。计划中间段使用--preserve-rollout，未满rollout不因本段结束而提前更新；已满时仍按原时刻更新，最终段默认更新剩余数据。配置/rollout长度继承并拒绝覆盖，segment_end_behavior和pending_rollout_steps记录实际语义。

真实33网第2/4/5步保存后续训到9步，更新时刻均为4/8/9，全部learner/runner字段、更新loss和回合记录与连续训练一致。退出agent场景也通过对照。独立CLI进程9步与保留3条rollout的3+6步比较98个tensor及其他全部字段一致，见`kang_33_separate_process_resume_comparison_v1.json`。MAPPO完整续训与39/FMI快照仍待实现。详见`methods/PPO_CONTINUATION.md`。

115项测试通过。52913/52318两个扫描均已完成零故障35秒点，并开始其他时长；零点存活/安全通过不能证明任何非零故障边界。54571调优首候选12项已完成，第二候选当前8项已产生结果。三任务经实时查询保持运行。

## MAPPO与STAB完整续训

MAPPO训练入口新增--resume和--preserve-rollout，版本1完整runner快照覆盖118/33/TIE快速后端。共享actor、集中critic、Adam、随机状态、电气/事件、课程采样、动作滤波及未更新rollout均保存。STAB额外保存因果极值树有效叶节点/时间队列/环形计数，以及偏差RMS窗口、d/delta_d、正常域和最后观测时间；恢复器重建树并核对当前actor/critic观测，不额外推进窗口。

四个profile的连续9步与3＋6步测试通过，更新时刻4/8/9，全部policy/optimizer/runner字段及回合记录相等；另有退出agent与跨课程门槛测试。独立CLI对照比较78个tensor及其他字段相等，产物mappo_33_separate_process_resume_comparison_v1.json。短执行验证不代表训练性能。详见methods/MAPPO_CONTINUATION.md。

全目录121项测试通过后，新增课程跨段测试单独验证。39和FMI完整电气快照仍待实现，旧MAPPO检查点缺少runner状态时拒绝完整续训，但保持冻结评估兼容。

## 多seed实验组织

新增experiment入口及ExperimentPlan，冻结共同split、训练seed、算法展开默认值、候选累计步数和验证排序规则。每个seed累计续训生成候选，validation选择后冻结测试；invalid候选不参与排序，全无效时无选择/无学习策略测试。固定默认与验证调优控制器也接入共同测试。阶段ledger记录所有产物文件哈希，排他锁保护在执行任务，完整阶段复用，未登记中断阶段保留至interrupted目录。

测试汇总从原始轨迹复算，以训练seed为重复单位，报告均值/标准差/bootstrap及配对差值，固定参考确定性。有效seed数量与请求数量分别记录，存在缺失/invalid时不发布完整主比较资格。原生资格保持独立，不将流程通过等同数值资格。

真实三方法各2seed、4/8步候选的短33网执行预检已完成，当前产物33_multiseed_execution_v4；再次resume验证阶段复用。正式METHOD与MODELING计划各5seed、4096/16384/65536步，8/5/12个45秒场景，已展开未训练。MODELING严格参数容量与信息集合审计尚待完成。详见methods/MULTISEED_EXPERIMENT.md。

实时故障结果：两组33网固定倍率扫描已完成0及25ms时长，均通过35秒存活与安全检查，后续点仍运行，未发布完整边界。118固定调优首候选12项全部恢复，第二候选已有9项，整组未完成。

本阶段全目录129项测试通过；最后补充方法顺序登记后，实验模块7项测试再次通过。

## MODELING共同信息与容量

新增common_causal模式，四profile共用全源频率/相对相角、历史运行掩码及当前设备上下文，历史覆盖确认窗＋偏差窗＋一个决策间隔。STAB摘要由共同信息计算，基础profile在相同槽位填零，actor/critic输入维度及实际参数形状一致；METHOD的legacy接口保持原有条件。续训快照新增原始历史及历史掩码，机组退出前的偏差记录保持因果语义。

真实四profile各2seed、4/8步候选的训练/选模/冻结测试完成，产物33_modeling_common_execution_v2。每组actor89维、critic107维、1757参数；同seed初始参数哈希一致，modeling_audit核验实际检查点容量及共同信息合同，恢复流程通过。新的5seed正式计划33_sync_modeling_common_registered_v2已展开未训练，actor2476维、critic2494维、669829参数；旧MODELING v1方案因缺少共同信息模式被当前入口拒绝。详见methods/MODELING_FAIRNESS.md。输入转换float32、摘要计算float64的量化范围明确保留。

全目录136项测试通过。最后补充审计实际tensor形状/数量后，实验模块继续复测。四profile在legacy/common两种模式下的精确续训、退出机组、共同输入相等、历史重建d/delta和未来事件无关性均通过。

固定倍率1的33故障时长扫描已完成，0/25/50ms存活，75/100ms失步；网格边界为50–75ms，invalid为0，无精确CCT声明。25ms、35秒场景原生gate通过：频率5.637e−6Hz、相角0.000176deg、逐相触点误差2.4e−10秒。模板未设置额外电流/低电压/频率安全阈值，结论为相角存活。75ms原生失步对照也通过：频率0.0001334Hz、相角0.007815deg、触点误差2.7e−10秒，双方首次失步约2.444275秒；比较范围为快速后端终止前的决策采样。原生参考仍运行并保存至35秒，失败后完整轨迹的积分指标尚需按统一终止协议处理，因此其ISE不用于与提前终止的快速结果排名。倍率4扫描与118固定调优仍运行。

## 冻结观测及原生失败终止

ModelingState新增独立monitor_task，冻结入口从训练检查点载入确认窗/正常域/时间尺度，评价任务只作用于评分和安全终止。旧MAPPO配置缺少monitor_task时从训练scenario回退，决策周期不同则拒绝隐式重采样。result保存frozen_observation_contract。真实旧common检查点跨评价任务测试中，前40ms动作、f、theta、P与原测试逐项一致，见common_frozen_task_contract_comparison_v1.json。

33/118原生入口统一terminate_trace：主要signals在首次失败后的首个决策点结束，完整CSV及full_horizon_signals保留诊断；未来触点开断被截为未发生。保留请求期限/失败删失期限，提前失败不降低限制平均恢复时间。安全早于后续失步时，后者不进入当前结果；初始安全违例为invalid。

33故障75ms新原生产物native33_fault28_75ms_survival35s_fixed1_v2在2.45秒评价终止，频率ISE2.990309与快速2.990416接近，失步约2.444275秒，gate通过。旧v1完整35秒积分约727.30保持原记录；新口径不使用失败后数据排名。无失败118脉冲1秒重跑gate通过，剔除样本为0。118当前失步检测仍为决策采样，子步sticky监控待补齐。详见methods/EVALUATION_CONTRACT.md。

142项全目录测试通过，覆盖legacy/common冻结任务不变性、原生子步终止、早期安全、退休掩码、未来触点及既有训练/续训流程。

## 118原生子步失步监控

118生成模型增加firstSlip sticky事件，监测相对初始相角的运行源位移范围；退出振荡器保持电气状态，退出运行范围。生成原生operating Boolean输出，按右极限采样读取并核对事件时序；全部源退出触发显式assert。源69退出1秒场景实际掩码54→53，gate通过，运行机组频率误差5.83e−6Hz。

负荷脉冲以及0.1–0.8秒故障场景编译/运行/gate通过，均未失步。另建0.1–6.1秒长故障执行探针，原生2.4677316秒捕获失步，快速2.4678000秒，相差68.4μs；两者在2.47秒结束评价，所有触点未开断，故障清除后续发生的记录被截去。频率误差0.0001818Hz、相角0.007554deg，gate通过。产物118_substep_failure_time_comparison_v1.json。它只验证故障监控与失败终止，未提供完整30秒后观察或正式CCT。

最后加入原生掩码输出后，长故障原生v2重跑/gate已通过，失步时刻保持一致，见118_substep_failure_time_comparison_v2.json；v1证据保留其源码快照。143项全目录测试通过，覆盖生成参考相角/退休源/sticky字段及既有功能。详见methods/EVALUATION_CONTRACT.md。

## 两组33固定候选扫描完成

倍率1的连续通过网格至50ms，75ms首个失败，边界区间50–75ms；倍率4的0/25/50/75/100ms全部存活，当前下界100ms。两组无invalid，保持共同电气模板、35秒期限及25μs积分；未设置额外电流/低电压/频率包络，不给精确CCT或验证调优控制器声明。对照产物33_fault28_fixed_candidate_frontier_comparison_v1.json。

倍率4的100ms、35秒原生固定控制参考/gate已通过：频率1.21e−6Hz、相角6.52e−5deg、触点误差2.52e−10秒；其余边界扩展及33完整validation调优仍待开展。118调优54571保持运行，当前第三候选9项已产生结果，完整选参尚未完成。

## 下一阶段工作

1. 两组33故障扫描已完成，继续扩展边界并冻结对照；查询54571完成118完整固定参数调优；推进全场景数值资格、正式训练及多seed效果比较。当前源退出预检报告沿用旧agent_steps名义槽位计数，后续训练报告已按有效机组步数统计并另列nominal_agent_slots；旧产物保持原记录。
2. 39负荷事件与稳态初始化；扩展118负荷/切线/源退出及原生核验。
3. 固定完整验证集调优、训练续训/经验池、课程与全故障时长网格。
4. 各baseline正式多seed训练/验证选模及冻结测试，保留两条比较轨道。
5. 新建33/Kundur及SG-VSG混合39地图，再加入图方法和复杂事件。

## EnvPool 优先路径与整套数值资格

　　当前源码下的两组完整资格任务已开始写入新台账。`original39_complete_numerical_qualification_v2` 已完成 2/25 个 case，`118_complete_envpool_numerical_qualification_v2` 已完成 2/54 个 case，已完成记录均为 `qualified`。其余 case 仍由独立子进程按 45 秒原生 IDA、100/25/12.5 微秒精度阶梯执行；这些计数仅表示已生成并通过的 case 记录，不表示整套 split 已完成。

　　新增要求：后续系统优先采用 EnvPool，依据 docs/envpool_migration_performance.md。独立 vsg_bench/envpool_native 复用实验室只读 EnvPool/vendor，输出独立扩展；保留原训练环境及产物。新增 EnvPoolElectricalBackend、envpool_build.py 和 evaluate --electrical-backend envpool。当前范围为118节点、54控制器、无故障或单处固定阻抗故障，其他事件显式拒绝。C++完成电气子步/振荡器/触点/失步，benchmark模块保留奖励与评分；电流诊断仍在Python中向量化计算。

　　真实扩展构建通过。100μs与25μs、两线程两独立实例、9步随机M/D及非决策网格清除的对拍通过。3项新测试通过。单实例现有evaluate入口也通过，与Python参照的频率最大差7.11e−15Hz、相对相角1.27e−14deg；产物envpool118_benchmark_execution_v1。该结果支持短执行接入，没有提供正式训练、完整事件集或吞吐声明。构建入口登记并校验原生源码及扩展摘要，结果保存模型/扩展/源码摘要。详见methods/ENVPOOL_IMPLEMENTATION.md。

　　整套数值资格qualify.py已实现源码冻结、独立子进程、精度阶梯、失败尝试保留、摘要台账及资格套件验收。33_sync_validation_numerical_qualification_v1的5个45秒validation场景全部通过；case_2需要25μs，其余100μs。当前load_qualified_suites实际读取及核验5项成功。3项资格模块测试复测通过。详见methods/NUMERICAL_QUALIFICATION.md。

　　118完整固定控制验证选参已完成，4组倍率组合各执行12场景，共48项且invalid为0。全部候选回稳/存活率为1。按预登记的回稳率、存活率、异常占用时间、频率ISE顺序，选择M/D倍率1/1，平均异常时间2.70619秒。D倍率4降低频率ISE，但异常占用时间高于1/1，当前准则未选择其作为最终控制。selected_fixed.json存放grid118_v3_complete_fixed_validation_selection_v1。测试集评估仍待执行。

　　后续优先补齐EnvPool的33/33-TIE与118电气事件、活动机组掩码、数值对拍和批量训练调度；在相同任务/观测/奖励下执行训练与冻结评价。既有Python与OpenModelica入口继续作为数值参照。原目标仍未完成。

　　新增原生源码摘要、独立构建核验及评价入口后，全目录149项测试通过，用时41.65秒，记录outputs/vsg_bench/envpool_build/benchmark_tests.log。

## 118 EnvPool 电气事件与完整验证集对拍

　　EnvPool后端已扩展增载、功率指令、线路退出/恢复、电源永久退出，以及这些事件与单故障的组合。离线生成各时段及8种故障接点矩阵，运行期由C++执行时段切换、子步边界分割和右极限应用。stage_actual返回实际应用时刻，未来事件没有日志。退出机组在后续电气子步恢复基准M/D，并从运行源sticky失步范围移除。原电气状态全部保留，没有瞬时电流重置。

　　8项EnvPool模块短轨迹对拍通过，含两实例不同随机动作及非网格时间。完整118-v3 validation执行12项45秒场景通过，invalid为0；使用已从validation选出的固定倍率1/1，后端入口suite --electrical-backend envpool。产物envpool118_v3_complete_validation_v1。它与原Python候选0_0的完整轨迹对拍12/12通过，产物envpool118_v3_complete_alignment_v1。

　　预设对拍阈值保持频率1e−8Hz、相对相角2e−7rad、触点1e−10秒、功率0.5W、电压0.002V、电流0.002A。实际全套最大误差：频率3.2095e−11Hz、相对相角6.0448e−9deg、触点0、功率0.09952W、电压1.482e−7V、电流峰值3.756e−6A。运行源掩码、故障掩码、控制源映射和M/D记录逐项相等。回稳/存活率均为1，平均异常时间2.706191666664447秒与参照相同。限定为登记固定控制器的完整决策轨迹，不涵盖任意学习动作或未采样EMT峰值。

　　Python历史执行总评价耗时1259.90秒，EnvPool本次392.10秒，包含准备、接口及评分，混合保留各场景1ms/100μs积分。两个执行时间来自不同时间段，尚未做同时资源受控复测，也没有全训练吞吐声明。

　　EnvPool运行边界补充测试在准备后禁止Python事件、step及solver调用，C++完成4步和两个电气事件；测试通过。扩展加载记录实际已加载二进制摘要，后续文件变化时要求新进程。独立build入口将扩展、原生源码快照和构建manifest按二进制SHA归档，避免后续构建覆盖旧二进制证据。

　　新增33/33-TIE离线完整矩阵导出和代数电压投影。投影系数覆盖零并联电导外部母线的微分KCL，保留所有电感坐标。3项投影/导出测试通过；两张地图validation共10个模型已导出至envpool33_all_validation_offline_export_v1。当前33 C++运行仍未接入，这些离线导出不作为原生运行或训练证明。首次5项导出envpool33_offline_export_v1保留。

　　全目录159项测试通过，用时50.90秒；另补充运行边界与加载摘要测试后执行针对模块检查，日志archive_and_boundary_tests.log。下一步接入33/33-TIE原生积分及投影、原生电气状态续训快照、训练批量调度和冻结学习控制器评价。39稳态/事件、新地图、混合网和正式多seed实验仍属于原目标。

　　归档与加载摘要校验完成后，18项EnvPool/离线33投影/完整轨迹对拍门槛/数值资格模块复测通过，用时16.45秒。

## 33与33-TIE EnvPool原生运行

　　独立SparsePlant已支持33/33-TIE的315/318电气坐标。模型提供各地图功率/电压/阻抗基值、外部电网索引、故障参数及各事件时段矩阵。每网监测3个电源，控制2台VSG；适配层将2台VSG物理参数映射到完整3源数组，外部电网保持固定频率。原生电气子步完成拓扑、故障接点、代数电压投影和运行源失步监控。电源退出后保留电感状态与计算振荡器，并移出运行源范围。

　　15项真实33扩展测试和10项118回归检查通过，包含双实例不同随机参数、无扰动、故障、负荷/功率脉冲、线路退出恢复、VSG退出、外部电网退出及25μs积分。原生代数电压使用SuperLU求解常规/微分KCL投影，保留所有电感坐标；预计算线性映射保留作诊断。

　　完整33已资格validation首轮4/5通过。故障的频率1.599e−8Hz和功率0.62859W越过预登记门槛，失败产物envpool33_complete_qualified_alignment_v1保留。LU替换单独没有解决差异，envpool33_qualified_fault_lu_v1及gate保留失败事实。进一步发现33剩余子步舍入导致载波时钟累计相差8.24e−11秒。修正33剩余步长处理及12位缓存步长后，原门槛下完整5/5通过。

　　最终产物envpool33_complete_qualified_validation_v2及envpool33_complete_qualified_alignment_v2。最大误差：频率2.7711e−12Hz、相对相角1.5633e−10deg、触点0、功率4.2126e−5W、电压3.7253e−8V、电流峰值3.5221e−9A。运行源/故障掩码、控制源映射和物理动作记录逐项相等。该证据沿用100μs及单故障25μs资格设置，比较完整登记固定控制器的决策轨迹，未覆盖未采样EMT峰值或全部学习动作。33-TIE当前已验证短轨迹，完整Suite资格和对拍仍待补齐。

　　冻结控制器执行首次发现source_voltage字段缺失，已补齐，错误产物envpool33_frozen_policies_execution_v1保留。v2及当前时钟修正后的v3均完成Kang PPO、Yang SAC、共同信息MAPPO-STAB的4步冻结探针对拍，动作记录逐项相同。该产物验证学习控制器入口，没有方法效果或正式训练声明。

　　新增1秒25μs积分时钟测试，逐决策与参照对比至1e−13秒并检查source_voltage，通过。最新全目录177项测试通过，用时81.89秒，记录envpool_build/full_native33_clock_tests.log。原生二进制及源码按SHA归档，早期失败版本保留。

　　下一步接入原生电气快照、完整续训和批量训练调度，随后补齐33-TIE完整资格、39稳态/事件、其他新增地图、混合网及正式多seed基线实验。当前goal仍未完成。

## EnvPool物理快照与单电网训练续接

　　SparsePlant快照保存完整电气坐标、相角/转速/初始参考、逐相接点和电流符号、事件时段及实际时刻、最大/首次失步、故障施加标记，以及求解器缓存键和首次分解实际步长。恢复重建矩阵/功率/运行源及因子，不执行积分或电压重投影。格式、物理计数、接点和事件信息在赋值前校验；快照操作要求同步池已接收全部结果。

　　EnvPoolElectricalBackend与checkpoint_state统一入口已连接。物理快照记录场景、数组、扩展、源码和适配摘要，float64 Tensor通过weights_only读取。当前批接口保持同步时钟/事件时段。Gym内部elapsed_step和队列没有序列化；完整benchmark runner保存其独立计数、随机数、观测历史、动作滤波和训练状态。合法快照可以恢复invalid transition，invalid状态自身拒绝保存。

　　10项真实物理快照检查通过，覆盖118/33/33-TIE、双实例不同随机动作、初态/故障期间/源退出后保存及无效输入。后续信号、事件日志和原生向量逐项相等。13项物理及训练续接复测通过。额外invalid恢复专项检查通过，合法快照恢复后与独立原生实例继续轨迹相等。

　　Kang PPO、Yang SAC及MAPPO训练函数新增--electrical-backend envpool和--envpool-threads；续接继承并校验登记运行配置。ScenarioSampler缓存原生后端，训练离开时关闭全部池。16步对6+10步、持久化32步对13+19步的三种方法均实现模型/优化器/经验池/观测历史/原生物理/采样器/随机数/pending rollout逐项相等。持久化产物envpool_native_training_continuation_v1。当前仍为单联合电网训练调度，尚未完成多电网并行训练。

　　ExperimentPlan登记统一电气后端与线程数，训练、validation选模、冻结test和固定控制均使用登记后端；不同运行配置不能混入同一比较。33_envpool_multiseed_execution_v2已完成三方法×两seed×4/8步候选流程，所有请求seed均评分。恢复执行后ledger与report字节不变。源码较早的v1保留，当前功能说明methods/ENVPOOL_CONTINUATION.md。

　　全目录190项测试通过，用时89.26秒；新增invalid恢复1项专项通过。早期full_snapshot_training_tests.log保留一次旧测试期望异常类型不匹配的失败记录；当前校验允许Python阶段提前拒绝，后续全目录复测通过。正式5seed长周期比较、原生批量训练、33-TIE完整资格、39及新增/混合地图继续实施，goal保持未完成。

## 多场景电网池与MAPPO批量训练

　　原生BenchPool新增model_files、model_id及局部模型切换，允许同形状地图内每实例选择不同完整场景、不同积分步长和不同事件进度。可变事件记录按Spec最大宽度填充，单实例视图仅读取自身长度。新模型及恢复快照先全部准备与核验，再提交；观测非有限时拒绝恢复。

　　NativeGridBatch已实现独立物理时钟、局部重置、模型身份核对和跨回合批量快照。NativeSlotView仅用于单槽因果观测。118/33/33-TIE分别3场景、3实例、2线程与独立单实例逐项对拍；局部修改槽位0时另2槽原生状态向量不变。不同模型/时钟恢复及无效恢复无部分提交通过，4项测试通过，记录batch_tests_v2.log。首个Meter列表遗漏actual_open的失败日志保留。

　　NativeMAPPOBatch独立维护每网动作滤波、任务确认窗/势函数/共同历史和回合指标。保存终止前转移后才局部重置，未重置终止槽则拒绝下一步。ScenarioSampler.choose分离采样与后端创建，保留原有均匀与课程规则，时钟按总电网联合步推进。

　　train_mappo_batch实现真实原生并行物理与共享MAPPO更新，预算为joint-grid transitions，vector ticks另列，支持完整物理/任务/优化器/随机数/pending rollout恢复。3电网60步与21+39恢复的policy、optimizer及runner逐项相同。持久化envpool_batched_mappo_execution_v1使用4电网/2线程、128电网步/32vector ticks，与52+76步恢复逐项相同。

　　当前并行训练覆盖MAPPO四profile。PPO/SAC批量更新、实验主入口批量调度、完整训练性能、正式多seed、39及新增/混合地图继续实施。详见methods/ENVPOOL_BATCH_TRAINING.md。

　　完整回归197项测试通过，用时106.20秒，记录envpool_build/full_batched_tests.log。原物理快照、单电网精确续训、验证选模及冻结评估保持通过，goal仍未完成。

## PPO与SAC并行更新及主实验流程

　　NativeIndependentBatch已提供多场景电网上的独立PPO/SAC局部观测与论文适配reward，没有使用STAB历史。不同实例独立动作滤波、回合历史、局部重置和物理失败判断。训练入口train_independent_batch以总电网联合步计数，PPO保留pending rollout，SAC完整保存各机组经验池/优化器/目标网络/熵系数。

　　SAC每批先收集全部动作，然后按槽位、机组顺序插入转移并更新；每条有效转移在经验达到batch后更新一次。机组退出转移标terminal，退出后停止新增样本。暖启动跨越批次预算时保留精确随机前缀/策略后缀。并行收集顺序与更新/数据比例在metadata登记。

　　两个方法3电网/2线程、含源退出的60步与21+39续接逐项相等，实际运行机组步数低于名义槽位。并行局部观测、reward、前后机组掩码与3份独立实例逐项核验通过。持久化envpool_parallel_independent_continuation_v1比较96步与39+57步，learner/runner逐项相等。首个随机场景退出覆盖不足及未匹配输出float32精度的测试失败日志均保留。

　　ExperimentPlan登记num_envs，METHOD/MODELING所有方法保持统一原生后端、线程和并行电网数，候选总联合步预算要求整除并行数。分别调度批量MAPPO或独立算法；validation/frozen test和固定控制继续使用原生评价。33_parallel_envpool_execution_v2已完成三方法、两seed及12/24步候选，恢复复用台账。33_parallel_modeling_common_execution_v1已完成四profile、两seed，实际容量/初始化/共同输入/算法契约审计通过，本配置均为1757参数；恢复台账不变。全部仍为execution_probe。

　　199项全目录测试通过，用时117.97秒，之后新增两项并行奖励核验通过。当前继续全目录复测。同时已启动33完整train/test共20场景的原生数值资格，冻结运行代码、2个工作子进程、100μs/25μs阶梯，输出33_sync_train_test_numerical_qualification_v1；应查询该实际进程/结果，不能仅按观察超时重新启动。

　　下一步推进完整场景资格与EnvPool对拍、正式5seed长周期训练，补齐33-TIE完整资格、39稳态和其他新增/混合地图。goal仍未完成。

## EnvPool正式实验登记与完整训练计时

　　完整并行管线201项测试通过，用时117.13秒，日志envpool_build/full_parallel_pipeline_tests.log。96步对39+57步的独立PPO/SAC持久化证明comparison.json已核验，两方法learner_state/runner_state均相等。

　　ExperimentPlan新增可选numerical_qualifications。登记时通过load_qualified_suites核验原生数值证据，再按split及完整scenario digest核对训练、validation和test覆盖。缺失工况、重复资格组、不同split或积分精度均拒绝；产物记录资格manifest/report/ledger摘要。固定控制数值证据与任意学习动作资格分列，numerical_qualification_complete不会因固定控制资格自动变为true。10项实验登记与管线测试通过，用时7.67秒。

　　33_sync_method_envpool_qualified_registered_v2及33_sync_modeling_envpool_qualified_registered_v3登记5seed、4096/16384/65536联合步候选、8电网/4线程，PPO rollout16 vector ticks对应128联合电网步。两计划使用已发布qualified_suite路径，完整train/test资格尚在执行，所以正式实验尚未启动。

　　tools/measure_training.py在独立进程逐项测量三种方法、1/4/16环境、2线程、512联合步、2轮，on-policy rollout保持128联合步，采用登记算法默认网络。计时包含初始化、策略更新、回合重置和保存，同时保留进程总耗时、各运行产物及日志。配置为0.04秒短回合执行工况，不能扩大为正式长回合吞吐或控制效果。

　　tools/align_qualified_envpool.py提供数值资格消费、已通过Python参照链接、完整EnvPool运行及严格迁移阈值对拍。支持摘要台账与中断恢复，重复执行核验链接目标。当前实际运行验证集5工况流程，完成状态以report.json为准。

　　数值证据登记改动后的完整回归203项测试通过，用时121.61秒，日志envpool_build/full_qualified_registration_tests.log。联络线地图完整train/validation/test共25工况已启动资格任务，输出33_tie_sync_numerical_qualification_v1，2个工作子进程及100μs/25μs精度阶梯；该任务与径向33训练/测试资格独立，尚未完成。

　　envpool_training_timing_v1已完成三方法×三环境数×两轮共18个实际训练运行，report.json/report.md已发布。512联合步、相同on-policy更新4次或SAC机组更新770次、128短回合，各产物保留。当前为短回合执行计时，不支持45秒正式训练吞吐或方法控制效果判断；同机资格任务仍在运行，结果包含负载变化。

## 冻结学习序列的独立原生重放

　　native_replay33已实现33/33-TIE记录控制输入的独立IDA/KLU重放，保持同一电气场景和实际区间M/D、外部电源固定频率及源退出规则。覆盖输入schema/时钟/参数和Modelica网络级控制表的1项检查通过，初次测试确认窗口超出短回合的失败日志保留。该检查在203项完整回归之后增加，未把单项检查宣称为204项全目录复测。

　　三个方法冻结短轨迹均通过原生重放gate。MAPPO/Kang PPO/Yang SAC最大频率误差分别2.42625e-5/2.63355e-5/2.39646e-5Hz，相对相角误差分别0.00032766/0.00035731/0.00032698度，实际接点时刻差约8.1e-11秒。包含0.04秒负荷、0.10–0.12秒短路及0.16秒源退出，回合0.2秒。这是记录输入的短轨迹数值证明，策略没有在IDA内部反馈执行，正式控制效果及长轨迹资格仍未完成。

　　envpool33_qualified_alignment_workflow_v1已完成完整validation5工况，invalid0，严格迁移gate5/5通过。径向33 train/test资格当前8/20完成并通过，33-TIE资格2/25完成并通过，实际后台任务仍在执行，后续查询对应progress/report和进程，不重新启动已有任务。

## 原39网周期运行点与独立原生初态验证

　　operating39.py求解同一原39 Modelica导出网络的282维电气周期响应，以及原控制器功率/阻尼平衡。保留逐机原M/D、Pset及电压幅值，得到共同频率60.098057Hz。第一个电源吸收23.2225MW，因缺少固定频率外部电源，这个同步候选初态未满足60Hz±0.05Hz额定频率域。原始source_startup分支继续保留。

　　probe39_periodic生成独立Modelica命名空间，完成2秒无扰动原生/快速对照。1e-8容差下功率差3277.44W，1e-10复测降至26.87785W，频差降至4.594e-10Hz，相对相角差7.552e-8度。记录为短期频率/相角初始化证据，功率读数差仍待完整范围核验，未发布完整电气gate。

　　PeriodicFaultPlant39已支持双实例周期推进及局部重置。相关运行点、生成初态、双实例和旧adapter拒绝规则共5项测试通过，用时2.00秒；不可变运行点数组修正后继续专项复测。初次tight复用二进制时工作目录不含init.xml的失败日志保留，使用构建工作目录后成功。33/118 backends.py已核对恢复原摘要，已通过33数值资格继续可消费。

　　当前径向33 train/test18/20工况、33-TIE8/25工况完成并通过，两父进程继续运行。后续消费最终report与发布套件开展完整EnvPool对拍及正式5seed实验；39 EnvPool、事件扩展与混合地图仍待实施。详见methods/ORIGINAL39_PERIODIC_INITIALIZATION.md。

　　运行点数组不可变处理后，39周期初态及旧adapter专项共5项复测通过，用时2.03秒，日志operating39_dynamic_tests_v2.log。径向33与联络线资格任务仍分别为18/20与8/25通过，父进程4017557、4121290已再次确认存活。

## 39原生EnvPool物理与正式实验冻结运行

　　独立扩展新增dense.h，复制自只读迁移库后在vsg_bench内扩展周期初始化及物理快照，原vendor未修改。pool.cc按Plant多态调度原39稠密谐波FOH及既有118/33稀疏SDIRK。原39 C++状态保留全部282个电气坐标、逐机相角/频率、触点符号及实际开断时刻。快照验证schema/模型/参考相角/触点/counters，池级恢复先准备全部实例再提交。初次编译缺少公共端点事件与快照验证接口的失败日志保留；补齐接口后构建成功并归档二进制。

　　envpool39.py提供原39的startup与periodic_original39两初态，支持零或一个31母线继承故障，其他事件显式拒绝。原生物理采样由真实AsyncEnvPool执行，Python从原生电气状态计算诊断电流。native_backend.py将评价、采样及多场景训练调度到相应原生实现。NativeSlotView按实际模板调度观测，39批量共享池支持独立初态、事件和局部重置。

　　原39双环境/2线程、startup与periodic两初态、1ms与100μs共4组随机动作短路对拍，快照续接及无效快照无部分提交通过，能力拒绝共5项通过。39/33/118池复测9项通过。原39两个场景池局部重置及三方法20步对6+14并行续训通过，learner/runner逐项相等，4项用时36.69秒。完整回归215项通过，用时172.49秒，日志full_native39_pipeline_tests.log；此后新增冻结运行专项1项通过，用时9.81秒，未将两次运行合并宣称为216项全目录测试。

　　tools/frozen_experiment.py冻结当前完整源码、实际EnvPool二进制、原39导出矩阵和解析后的绝对实验输入，只读引用vendor依赖。每次执行核验源码/二进制/输入摘要，使用独立子进程从runtime运行主实验，内部维持阶段台账和续训契约。33_frozen_parallel_execution_v1三方法两seed实际完成，resume复用台账；专项实际执行、resume及修改冻结源拒绝通过。原训练或数值资格任务不因后续工作区改动重启。

　　径向33 train/test20/20原生资格全部通过，train8与test12均使用100μs；validation5已通过，其中75ms故障为25μs。两份正式计划实际解析完整25工况数值证据成功。envpool33_complete_train_test_alignment_v1已完成train8/8严格对拍、invalid0，test12继续执行。联络线33资格当前20/25完成并通过，父进程继续运行。

　　已启动33_sync_method_envpool_frozen_formal_v1五seed正式METHOD任务，候选4096/16384/65536总联合步，8电网/4线程，三方法登记网络。当前仅启动，尚未完成候选训练/validation选模/冻结test，不能报告方法效果或排名。测试集EnvPool严格迁移证据同步执行，后续评分需结合其最终结果。MODELING、39完整事件/长轨迹与新增混合地图仍继续实施，goal保持active。

## 39源功率事件与冻结对拍

　　39 source_power已接入原生C++电气事件，源目标按原拓扑的直接机端测量定位，支持31/32/21/34/24/35/37/38/30母线。时刻对齐100μs；脉冲撤回、重复事件及不同源增量相加，端点观察同步当前命令。DensePlant快照schema3保存并核验命令阶段与实际时刻。双环境事件/故障随机动作对拍、完整物理续接和不同事件宽度池局部重置共7项通过，用时24.84秒；此后增加原生源表达式检查，专项及全目录复测继续执行。

　　独立原Modelica39命令参考native_events39已生成并启动2秒多源脉冲/重复事件，以及0.3秒命令/短路组合。最终错误/报告以对应产物为准，不把启动视为通过。原始源拓扑、设备参数与代码保持只读，当前39负荷/线路及其他故障位置仍待完成。

　　envpool33_complete_train_test_alignment_v1训练8/8严格通过，test6项完成通过，另6项因工作区扩展源码/构建身份变化被显式拒绝，invalid6。这是构建版本变更导致的执行无效，未转成电气失稳或数值误差；该根目录全部保留。tools/frozen_alignment.py新增私有源码/二进制副本执行，对拍期间后续重建不会改变其实现。已启动envpool33_frozen_train_test_alignment_v2，重新完整核验20工况，当前任务实际存活。

　　METHOD正式冻结训练已完成Kang seed1的4096联合步候选，用时22.40秒，validation仍在执行。MODELING四profile五seed正式冻结任务33_sync_modeling_envpool_frozen_formal_v1已启动，当前进程314893存活，尚无完成结果。两任务均冻结真实源码及二进制，后续工作区修改不影响续训。联络线33原生资格23/25完成并通过，剩余工况实际工作子进程仍运行。goal保持active。

　　39源命令2秒原生对照已完成，frequency-angle gate通过：最大频差8.636e-9Hz，相对相角差6.153e-7度，功率差26.87785W。0.3秒源命令/短路组合也通过频率、相角及触点门槛：最大频差0.00052815Hz，相对相角差0.022905度，触点差1.337e-12秒；功率差244555.77W单独记录，未称为完整电气gate。该组合下功率读数差异仍需要更精细电气验证。原生模型/日志/CSV及EnvPool轨迹保留于original39_source_commands_native_v1和original39_source_fault_native_v1。

　　联络线33完整train8/validation5/test12共25原生资格已全部完成并通过，load_qualified_suites后续消费以物理/评分摘要为准。envpool33_tie_frozen_complete_alignment_v1已启动私有源码及二进制完整25工况EnvPool对拍；当前仅启动，未称为对拍完成。MODELING正式任务mappo_tracking seed1的4096步候选已完成，后续validation正在运行；METHOD的第一候选同样完成，尚无完整5seed比较结果。

## 原39精度阶梯与冻结任务续行

　　源码功率事件及冻结运行改动后，全目录218项测试通过，用时199.70秒，日志full_source39_pipeline_tests.log。39源命令原生表达式/1ms命令时钟的专项4项通过，用时11.72秒。此后39细积分实施，正在完整复测，不把已过旧源码测试用于细积分新实现的全目录声明。

　　独立Python诊断保留100μs触点检测，将电气积分由100μs细化到50/25μs，短路组合功率差244555.77W降至101045.40/34770.47W。39原生支持新增50/25/12.5μs档位，原1ms/100μs仍可选；细积分始终保留继承触点时钟。离线准备按原矩阵哈希导出各mask细积分谐波transition，C++按该h推进。精度诊断工具tools/precision39真实执行四档，对独立Modelica参考产生完整NPZ及摘要。

　　实际原生100/50/25/12.5μs阶梯最大频差0.00052815/0.00021810/0.00007500/0.00002167Hz；功率差244555.77/101045.40/34770.47/10051.89W。参考时刻、故障阻抗、源命令、M/D均一致。最细积分仍有10.05kW功率差，当前只判定频率/相角/触点门槛通过，功率精度及长轨迹继续核验。产物original39_native_precision_ladder_v2/report.md和逐档原始记录。

　　径向及联络线33完整EnvPool对拍在独立冻结源/二进制中继续运行。METHOD进程269714及MODELING进程314893已再次核验存活。正式训练当前处于首个候选validation阶段；没有完整seed比较结果。39负荷/线路、新增混合网及正式故障时长比较继续实施，goal仍active。

　　39细积分随机动作、精确恢复及能力拒绝复测10项通过，用时39.60秒，日志refined39_tests.log。冻结径向33对拍当前train8/8通过、invalid0，test继续执行。METHOD Kang seed1累计16384步候选已完成，首个4096候选validation完整5工况、invalid0、survived_rate1.0。该单seed候选不能扩展成方法效果结论；其他候选、seed及算法继续运行。

## 原39多节点恒阻抗负荷准备

　　export39_load.py基于原Modelica线路/变压器/负荷网络导出多节点附加纯电阻负荷的完整电气矩阵。每节点附加导纳按已求周期初态的实际线电压校准名义MW，未使用MATPOWER母线值或固定电压假设替代。事件时刻消费及运行期矩阵切换尚未接入，所以该产物属于离线准备，不能作为完整39增载scenario已实现的证明。

　　original39_two_load_matrix_export_v1实际导出4母线+10MW、8母线+26.1MW，mask0；原282电气状态、30输入、180输出的名称与顺序全部保持。实际初始线电压分别306391.72V与309342.81V，对应增加导纳0.000106524S与0.000272747S。原Modelica组件副本、导出模型/日志及matrix.npz均保留。1项附加负荷功率校准/节点映射检查通过，用时0.65秒。源码摘要字段之后新增，旧实际产物仍保留原内容，不声称其已有新增字段。

　　下一步推进该完整矩阵的运行期事件切换、原生动态增载对拍，随后39线路开断与其他故障位置。当前全目录细积分复测仍在执行；不据局部检查更新完整回归计数。goal保持active。

## 原39多节点增载运行期接入

　　39精度阶梯实现的完整回归221项通过，用时205.28秒，日志full_refined39_pipeline_tests.log。之后新增运行期load_z，正在新一轮完整回归，不能把221项旧回归扩大为新实现全目录验收。

　　load39_networks.py按内容摘要冻结缓存各负荷组合及故障mask的原Modelica矩阵。缓存identity包含生成模型、原导出manifest/mask0、导出器、解析器与Components摘要；已有矩阵再次读取验证SHA。有实际短路时导出8种接点mask，无短路只准备mask0；每阶段保持原状态名称及顺序。新矩阵被导出为C++阶段数据，DensePlant在登记时刻选择对应完整transition/output矩阵，继承所有原电气状态而非重置。

　　Native39Backend支持正名义MW的load_z阶跃、脉冲、多节点同刻投入和与source_power/继承短路组合。负荷幅度按周期初态实际线电压校准恒阻抗；撤销增量恢复该阶段应有的原网络。Python EventPlant39独立选择同一物理阶段，不参与原生运行期积分。诊断电流按当前阶段输出矩阵读出，当前上下文与实际时刻日志同步。负幅度和线路/源退出仍拒绝，后续扩展继续实施。

　　两环境/2线程的bus8+26.1MW、bus4+10MW脉冲及source31+5MW组合，随机M/D的C++/Python频率、相角、功率、电压对拍和中途完整物理恢复通过。修正原生连接位置及测试branch_index单位后，12项相关检查通过，用时42.07秒，日志load39_runtime_tests_v2.log；旧失败日志保留。

　　original39_two_load_runtime_native_v2实际独立Modelica动态参考0.4秒通过频率、相角门槛：频差7.134e-9Hz，相对相角9.135e-8度，功率差26.87785W。两节点负荷在0.123秒投入、0.2345秒撤回，源31在0.1567秒+5MW。原生模型/编译/CSV与原生EnvPool轨迹全部保存。v1生成连接落在initial equation而被编译器拒绝，保留错误产物，修正为常规方程后v2通过。

　　ExperimentPlan允许GRID39-A10原生物理快照主流程，Python39因尚无完整快照继续拒绝。39_parallel_load_execution_v1配置三方法两seed、12/24联合步候选、2电网/2线程，train/validation/test各采用不同节点及幅度。冻结v1缺少原拓扑JSON而终止，worker_status返回码1及失败记录保留。冻结工具补齐该数据与摘要后，39_parallel_load_frozen_execution_v2真实运行，Kang seed7的12步候选已完成，其他训练/validation/test继续进行，当前仍execution_probe。

　　联络线33冻结EnvPool对拍train8/8与validation5/5通过，invalid0，test12继续执行；径向33test对拍、METHOD/MODELING五seed任务继续实际运行。下一步增加39负荷/短路组合原生证据、线路/源退出及新增混合地图。goal仍active。

　　39_parallel_load_frozen_execution_v2已完成三方法×两seed、12/24步候选、validation选模和冻结test，all_requested_seed_runs_scored=true，worker返回码0。当前仍为execution_probe，尚未报告正式控制效果。完整恢复复用检查已启动，最终resume_verification.json为依据。同时启动原39两节点增载/源功率/31母线短路的0.4秒原生动态对照，输出original39_load_source_fault_native_v1；完整8种负荷接点矩阵会先离线导出，当前仅启动，未称为通过。

　　增载事件接入及主流程改动后的完整回归224项通过，用时214.78秒，日志full_load39_pipeline_tests.log。39小预算流程恢复复用检查完成，resume_verification.json显示ledger字节不变且全部请求seed成功评分。

　　envpool33_frozen_train_test_alignment_v2已完成train8/test12共20工况严格对拍，20/20通过、invalid0，冻结worker返回码0。结合已完成的validation5工况对拍，径向33全部25工况具备登记固定控制的原生资格及EnvPool迁移对拍证据；任意学习动作轨迹、电磁未采样峰值与正式控制效果仍单独验证。联络线test对拍、两条正式训练及原39增载短路组合参考继续运行。

## 联络线全套对拍与SG混合网构件

　　envpool33_tie_frozen_complete_alignment_v1已完成train8/validation5/test12共25工况，25/25严格迁移对拍通过，invalid0，报告run/report.json。该证据范围为登记固定控制完整决策轨迹，不包含任意学习动作、电磁未采样峰值或正式方法效果。径向33对应全部25工况也已具备固定控制资格和迁移证据。

　　original39_load_source_fault_native_v1的0.4秒增载/源命令/短路组合通过频率、相角及触点门槛：最大频差0.00079571Hz、相对相角0.034209度、触点差1.529e-12秒；最大功率差365810.63W单独保留，未称完整电气量一致。启动original39_load_fault_precision_v1的25/12.5μs实际C++复测，原100μs触点检测保持不变，最终结果以report为据。

　　synchronous_machine.py新增经典SG转子及一阶机械功率调速器，三状态为相角、频率偏移、机械功率。转子惯量、速度阻尼与调速器下垂分别登记；调速器具有机械功率上下限，固定内部EMF，无励磁/磁链衰减/PSS，角色为非RL控制SG。两项独立矩阵指数、功率限值与稳态平衡测试通过。独立Modelica5秒、1秒电气负荷+100MW组件对照通过，频差3.002e-9Hz、相角6.811e-9rad、机械功率差0.43586W；产物classical_sg_governor_native_v1。该构件尚未接入混合电网运行期。

　　mixed39.py准备标准MATPOWER39的10SG+5VSG地图，VSG在4/12/18/21/26母线，各30MVA、15MW。全RLC357电气坐标及潮流已求解，初始电气残差8.533e-14pu，SG与VSG监控/动作槽位分列。负无功负荷以电容表示，所有储能矩阵系数非负；初版负无功拒绝记录保留。原SLX39网络未替换，当前map_id为GRID39-K5_PREPARATION，未加入可执行ScenarioSpec。

　　统一1pu电压设点的v2准备曾导致VSG视在功率74.31/19.03/108.85/180.75/276.43MVA，超30MVA，已记录不可用于运行期。v3沿用未添加VSG前的原潮流母线电压，新增VSG初始视在功率16.11/15.10/15.00/15.00/15.11MVA，容量门槛通过。SG1000MVA为声明的控制器基准，第10SG初始视在功率超过该基准；SG物理容量尚未核验，report明确sg_physical_apparent_rating_verified=false，不将其作为完整动态可行初态。所有新增H/下垂/时间常数为bench假设，不伪称论文原参数。

　　SG构件及混合39初态共3项专项复测通过，用时0.44秒，日志mixed39_components_tests_v2.log。当前启动全目录回归；此前224项通过仅支持增载主流程版本。METHOD首seed已有3个训练候选，MODELING首seed已有2个候选，冻结任务继续运行，尚无完整5seed结果。下一步完成SG与网络耦合、物理容量与原生混合网验证，39线路/源退出及剩余地图继续建设，goal保持active。

　　原39增载/短路组合细积分复测完成：25/12.5μs最大频差0.00011693/0.00003415Hz，相对相角0.005027/0.001468度，功率差53751.44/15698.09W。触点100μs检测时钟保留，频率/相角/触点门槛通过，最细档功率差仍未授予完整电气gate。产物original39_load_fault_precision_v1。

　　混合39准备新增可复现CLI，mixed39_k5_electrical_preparation_v4保存源码副本、摘要、原潮流、完整E/K/B数组及角色索引。文档methods/MIXED_MAPS.md说明独立SG组件与准备地图的范围；耦合运行期、SG物理容量、Q/热限值与完整混合网事件尚未验收。当前全目录回归仍执行，只有3项专项组件/初态检查通过，goal未完成。

## SG与混合39全电气网络耦合

　　SG与混合初态准备版本全目录227项测试通过，用时199.64秒，日志full_mixed39_preparation_tests.log。之后新增实际耦合和原生参考，不把旧227项证据扩大为耦合版本全目录验收。

　　mixed39_plant.Mixed39Plant实现357维完整电气状态与15源相角/频率耦合，机械功率状态覆盖10台SG；仅5个VSG槽接受物理M/D动作。SG转子使用真实机械功率，调速器依自身频率和给定推进，不接受RL动作。源输出全部进入观测及运行机组相角失步监测。沿用登记电气事件接口，控制/源监测槽位分离。当前为独立Python参考原型，未接入EnvPool或ScenarioSpec可执行混合地图。

　　投影函数仅更新零储能代数变量，保留具有电容和电感的全部存储状态。对无导纳KCL使用微分约束确定代数电压，不添加人工电容。实测投影前后所有E>0坐标逐项相同。稳态0.1秒最大频率偏差3.766e-13Hz，载荷响应产生SG机械功率变化。稳态、动作仅5槽、储能投影、限值及事件日志共2项通过；相关构件/运行点复测5项通过，用时1.12秒。

　　native_mixed39生成独立357坐标Modelica/IDA-KLU网络，SG与VSG采用不同源方程，机械功率独立动态。0.3秒无扰动对照频差2.339e-9Hz、相对相角1.162e-8度，功率差60.826W，机械功率差0.00973W。0.3秒负荷bus2+100MW、0.05秒投入的独立对照通过频率/相角门槛：最大频差1.209e-6Hz、相对相角2.374e-5度，电气功率差28769.74W、机械功率差33.995W。SG机械功率最大变化2454846.44W，验证了实际调速响应；其他电气量、物理容量与长时段资格尚待验证。两个原生产物mixed39_sg_vsg_steady_native_v1与mixed39_sg_vsg_load_native_v1保留完整源、编译/CSV及双后端NPZ。

　　mixed39_coupled_python_events_v1记录双实例不同VSG参数、100MW增载脉冲及4母线VSG退出，运行源15降14，SG机械功率有响应，最大源频差0.128785Hz。该退出事件尚无独立原生对拍，产物明确仅Python原型。SG物理容量、励磁/PSS和风场方程仍待核验或实现。

　　当前启动耦合版本完整回归full_coupled_mixed39_tests.log。METHOD首seed已完成3个训练候选与3个validation，MODELING首seed已完成3个训练候选、validation继续执行；冻结正式任务仍存活，无完整5seed比较结果。下一步迁移混合源机械状态至EnvPool并完成角色/快照/原生对拍，SG物理容量、更多地图及39线路事件继续建设，goal仍active。

## 混合网真实EnvPool耦合与多事件参考

　　Python耦合版本全目录229项通过，用时203.31秒，日志full_coupled_mixed39_tests.log。后续新增专用kind34的C++机械功率状态及通用零储能投影，旧回归计数仅支持其当时版本。

　　envpool_models_mixed39.py导出357维完整电气网络、15源角色和10个SG机械状态。SparsePlant按独立调速方程推进SG，禁止SG槽接受VSG参数变更；5个控制槽仅对应VSG。原kind33及kind2保留各自积分规则。机械功率进入schema4物理快照，跨实例恢复先校验全部内容，再提交状态；损坏机械状态被拒绝，所有实例保持原状态。

　　两实例、两线程随机参数下，增载脉冲、VSG退出及三相短路，与独立Python参考的频率、相角、功率、电压、源电流及机械功率一致，恢复后轨迹逐项相同。初版三项专项测试通过，用时6.00秒；旧网络物理回归20项通过，用时38.55秒。新增角色覆盖及初始机械功率校验后已重新构建。期间一次全量回归遇到源码/二进制身份冲突，结果49失败、183通过，日志full_native_mixed34_tests.log保留；该结果不可用于验收。版本固定后的完整回归日志为full_native_mixed34_stable_tests.log，最终计数随后记录。正式实验冻结副本未受工作区重建影响。

　　mixed39_envpool_load_native_alignment_v1记录真实C++与独立Modelica的100MW增载对拍，最大频差1.209e-6Hz、相角2.374e-5度，电气功率差28769.74W、机械功率差33.995W。频率及相角门槛通过，其他电气门槛单独保留。

　　native_mixed39.py的独立Modelica参考新增显式多节点负荷与SG/VSG功率命令。mixed39_multi_event_native_v1实际运行0.5秒：bus2+100MW在0.0523–0.1545秒，SG30+50MW在0.0867–0.2123秒，VSG4+5MW在0.1234–0.2345秒，bus18+20MW在0.1723–0.3145秒。负荷保持恒阻抗定义，SG命令进入调速目标。真实C++对照mixed39_envpool_multi_event_alignment_v1最大频差2.073e-6Hz、相角2.474e-5度、电气功率差151361.31W、机械功率差26.810W，SG机械功率变化5.819MW。通过频率及相角门槛，未授予完整电气量资格。

　　METHOD Kang PPO seed1已完成全部候选、validation选模及冻结12工况test，recovered与survived均10/12，invalid0。该结果尚无其他方法或多seed配对比较，不能宣称优于其他方法；METHOD seed2及MODELING seed1继续运行。混合网物理容量、长时段、原生开断/故障参考和生产地图登记继续实施，goal保持active。

　　角色/机械初态校验构建完成后的稳定版本完整回归232项通过，用时208.57秒，日志full_native_mixed34_stable_tests.log。此前版本身份冲突的失败日志保留，不替换为通过。完整回归覆盖当前C++机械状态实现；Modelica多事件扩展另有实际原生运行证据。

　　额外核验原MATPOWER设备P/Q字段，混合网37母线SG初始无功约−2.1289Mvar，低于其0Mvar下限。该准备初态不具备全部设备限值可行性。后续准备受无功限值约束的候选运行点，保留原历史地图及其参考产物，限值修正需独立登记后重新对拍。

## 声明限值初态与混合网主流程接入

　　operating_limits.py以原P/Q、电压及支路rateA审计初态，单列缺失额定值，不将mBase解释为物理视在容量。无功越限的PV源按界值Q转为PQ并重求潮流，源电压设点另按原母线范围限制。原混合点还存在36母线1.0636pu超过1.06pu的问题。mixed39_limited_initial_candidate_v1保存两个显式变更：36母线1.06pu、37母线0Mvar。全部已声明初态限值及新增VSG30MVA检查通过，原初态保持独立。两项潮流限值/独立线路损耗测试通过，用时0.40秒。

　　Mixed39Circuit/Plant和EnvPool原型新增显式declared_limits_prepared初始化，模型和快照身份保留该选择。8项原混合网与新初态检查通过，用时5.49秒；加入两个初态的随机动作/短路/退出恢复参数化检查后，7项专项通过，用时8.09秒。该证据仍未核验SG物理视在容量及完整能力曲线。

　　新初态独立Modelica/Python10秒参考mixed39_limited_300MW_native10s_v1在2秒投入bus2+300MW，SG机械功率最大变化16.745MW；真实C++对照mixed39_limited_300MW_envpool10s_v1最大频差5.639e-6Hz、相角7.676e-5度、电气功率差56.012kW、机械功率差101.00W。频率/相角门槛通过，未授予45秒整套资格或全部电气门槛。

　　旧初态多事件对照新增25μs真实C++结果mixed39_envpool_multi_event_25us_alignment_v1：最大频差1.500e-7Hz、相角1.551e-6度、功率差4844.51W、机械功率差1.707W。与100μs的151.36kW功率差相比有所降低；触点命令100μs时钟保持。没有据此推定任意动作或所有事件已通过原生资格。

　　可执行GRID39-K5入口采用新初态及不超过100μs积分，Python统一后端显式拒绝，避免误入118适配。EnvPoolMixed39Backend将15源监测和5动作槽接入统一场景、冻结评价、事件日志与物理续接。NativeGridBatch传递机械功率，每槽保持独立模型、时钟及局部重置。冻结评价NPZ新增SG机械功率诊断。11项混合入口、多电网及已有池回归通过，用时19.23秒。

　　三方法的连续32联合电网步与6+26分段训练，真实SG机械状态、policy/learner、optimizer、采样状态及pending rollout逐项相同。3项通过，用时15.12秒，日志mixed39_training_exact_tests.log。mixed39_parallel_frozen_execution_v1已完成PPO/SAC/MAPPO-STAB三方法×两seed、12/24联合步候选、validation选择及冻结test，all_requested_seed_runs_scored=true，worker返回码0。该0.1秒小预算为执行预检，未报告控制效果。

　　主流程接入后的完整回归日志为full_mixed39_benchmark_tests.log，当前运行；前述232项完整回归仅覆盖此前稳定C++混合原型版本。新增地图文档maps/GRID39-K5.md登记设备简化、初态变化及资格缺口。正式33的METHOD和MODELING任务仍使用原冻结副本运行，完整5seed比较未完成。下一步补齐混合网原生开断/故障与较长场景、39线路扩展及其他地图，goal保持active。

　　混合网主流程版本完整回归238项通过，用时214.34秒，日志full_mixed39_benchmark_tests.log。之后独立追加的三方法32步精确续训测试另有3项通过，未将其计入该238项历史运行。新增参考事件生成后，混合入口、三方法续训及实验协议13项回归通过，用时21.37秒，日志mixed39_main_workflow_regression_tests.log。

## 混合网较长清单与开断短路对照

　　catalog_mixed39_v1登记8训练/5验证/12测试工况，统一45秒，末次命令后至少37秒。内容包括100–300MW增载、SG/VSG功率命令、SG/VSG永久退出、线路开断/恢复、50/75ms三相短路与增载短路组合。跨split电气身份排重通过，manifest明确pending_all_cases；该清单尚未完成原生数值资格，未启动正式学习效果比较。具体幅度、位置、时刻与定义见maps/GRID39-K5.md。

　　native_mixed39.py新增完整Modelica线路开断/恢复、SG/VSG退出及逐相过零短路；输出增加39电压、15源RMS/峰值电流、运行mask及实际清除时刻。modelica_ground_fault.py保持100μs开断检查，独立IDA求解与原生C++积分分别执行。

　　mixed39_switch_fault_native_v1实际运行0.5秒，增载bus2+100MW在0.0523–0.1545秒；第1线路在0.0867–0.2123秒开断后恢复；bus18三相短路0.12–0.17秒；VSG4在0.2523秒退出，SG30在0.3123秒退出。100μs Python/Modelica全源频率/相角门槛失败，最大频差7.618Hz、相角509.11度，最大差异为已退出SG30；运行VSG短路误差也略超频率门槛。失败产物保持，未授予该组合全源资格。逐相清除时间0.1703/0.1755/0.1729秒，与参考差约6.65e-12秒，运行mask一致。

　　mixed39_switch_fault_envpool25us_v1采用真实C++25μs积分，保存全部源误差，同时另列运行源配对相角与触点门槛。运行源最大频差0.00016563Hz、配对相角0.00104576度、触点差6.66e-12秒，该范围门槛通过。全源最大频差1.90425Hz、相角127.29度仍失败，电气功率差198.52kW、机械功率差37.15W、电压差45.27V、源RMS/峰值电流差1.147/1.611A均保留。运行源通过没有替代全源失败或完整电气量资格。

　　已退出SG的转子目前使用端口瞬时电气功率，有限电阻开断时快速电感释放过程存在积分误差；100→25μs时误差约降至四分之一。该机制仍需更细积分和功率方程复核，不能仅通过mask移除后宣称完整动力学已验证。后续核对SG气隙功率、定子损耗与机械初态的物理定义，保持原有模型/数据版本。原生短路对照现已具备，但45秒整套资格及工程限值仍未完成，goal保持active。

## 开断电感层的实际积分修正

　　switch_resolution.py按开断支路L/R生成明确的积分边界：首步τ/100，按整数皮秒、1.2倍几何间隔增长至1000τ，窗口不超过决策期十分之一。支路电感取完整电气矩阵的储能系数，开断电阻取EventSpec。线路和源投切应用该时间细分，不增加设备斜坡或重置储能状态。Python独立参考及C++kind34使用相同登记边界，Modelica/IDA保持自身自适应积分，不消费这些边界。

　　真实重建后的mixed39_switch_resolved_envpool25us_v1对照同一独立Modelica参考，退出SG的大幅误差消除。全源最大频差0.000165633Hz、相对相角0.001034734度、运行源配对相角0.001045762度、触点差6.66e-12秒，全源频率/相角及运行源/触点门槛均通过。功率差198580.93W、机械功率差36.763W、电压差45.270V、源RMS/峰值电流差1.147/1.611A仍单独保留，未授予完整电气量资格。前两版失败/不完整资格产物保持原内容。

　　随机动作物理对照新增SG30退出，运行源15降13；两个初态、短路、SG/VSG退出、原子快照及三种学习器精确续训共10项通过，用时26.39秒，日志mixed39_switch_resolution_tests.log。此前混合小预算两seed执行预检保存旧二进制冻结副本，该结果继续属于当时版本。

　　native_mixed39.run_native接入统一ScenarioSpec、FixedController及终止评分产物。Modelica新增原生子步失步记录，完整原生轨迹与终止前signals分开保存；45秒参考生成可跳过Python对拍循环，快速侧使用真实EnvPool。资格工具新增混合网源/二进制冻结与只读vendor依赖，数值与评分源摘要覆盖SG/网络/开断积分规则。扩展初版回归有1项synthetic orchestration失败，原因是给既有Python调用增加了无用关键字；恢复原调用约定后5项资格协议测试通过，用时2.07秒，失败日志保留。

　　mixed39_native_workflow_probe_v1为0.4秒独立Modelica短路加SG退出的统一评分参考，真实EnvPool对照mixed39_native_workflow_probe_fast_v1在25μs下最大频差0.000225208Hz、相角0.001451500度、触点差6.67e-12秒，survived/recovered标签相同，统一validate门槛通过，产物mixed39_native_workflow_probe_gate_v1.json。

　　mixed39_complete_numerical_qualification_v1已启动8/5/12共25个45秒工况的完整资格流程，两独立worker、100/25μs精度阶梯，使用独立冻结源码/二进制，结果尚未完成。全目录新回归日志full_mixed39_switch_resolution_tests.log正在运行，未更新完整通过计数。正式33的METHOD/MODELING冻结任务继续执行，当前仅各第一组seed1完成test，完整多seed比较未完成。goal保持active。

　　开断积分规则及混合主流程最新版本完整回归241项通过，用时232.70秒，日志full_mixed39_switch_resolution_tests.log。完整资格首两个45秒训练工况已通过100μs阶梯，case_0/1均qualified；其他23工况继续执行，不能据此发布完整套件。100μs开断细分对照mixed39_switch_resolved_envpool100us_v1全源频差0.00105151Hz，频率门槛略未通过，25μs版本通过；两档结果保持独立，开断局部细分不能替代短路常规精度阶梯。

　　mixed39_parallel_frozen_execution_v1在后续工作区源码/二进制改变后仍使用其原冻结副本恢复复用，resume_verification_v2.json核验1个真实ledger.json字节摘要未变，all_requested_seed_runs_scored=true。初版验证错误搜索phase_ledger.json而得到0文件，其产物保留且不作为ledger复用证据。v2使用真实文件名并要求清单非空。该验证限定历史执行预检副本，没有把旧结果扩大为最新开断积分版本的控制效果。

## IEEE9四VSG地图及基线执行

　　Mixed39Circuit与机械耦合/Modelica参考从固定源数改为地图声明的角色数，默认39参数与方程保持，GRID9-G4保留原3SG在1/2/3，补充4VSG在4/5/7/9。9母线、9支路、7源、4控制槽、84电气坐标，VSG各50MVA/10MW、SG控制器基准500MVA及机械功率上限500MW。储能位置和容量为明确补充假设，未声称论文数值复现。初态残差9.413e-12pu，原P/Q、电压、rateA及新增VSG容量检查通过。

　　13项既有混合网与资格协议回归通过，用时12.83秒。IEEE9随机双实例动作、短路、SG/VSG退出及独立池恢复2项通过，用时7.05秒。后续9网物理与三方法精确续训、39续训回归共8项通过，用时29.85秒，日志mixed9_training_continuation_tests.log。没有据此宣称学习效果。

　　mixed9_load5_native_v2为0.5秒独立Modelica参考，5母线在0.05秒+20MW。真实EnvPool对照mixed9_load5_envpool_alignment_v1频差5.312e-6Hz、相角2.578e-6度、机械功率差0.346W，频率与相角门槛通过。功率差118.049kW、电压差25.356V、RMS/峰值电流差3.753/5.097A单独保留。初版mixed9_load_native_v1在零储能/零并联导纳的2母线增载导致Modelica初始化除零，失败记录保留；该类约束阶数变化事件在物理入口显式拒绝，需单独动力学模型，未静默替换负荷位置。后续5母线case是另行登记的独立预检。

　　mixed9_parallel_frozen_execution_v1完成三方法×两seed、小网络、12/24联合步候选、validation选择及冻结test，worker返回码0、all_requested_seed_runs_scored=true，仍为执行预检。catalog9_v1登记8训练/5验证/12测试、45秒、最后命令后至少38秒，包含10–50MW增载、减载、SG/VSG功率命令、设备退出、切线和短路。独立冻结mixed9_complete_numerical_qualification_v1已经25/25通过；该资格属于其冻结源/二进制。后续弱网扩展改变源码和扩展摘要，当前严格资格消费需重新核验，不能把历史通过扩大为新版本资格。地图文档maps/GRID9-G4.md登记完整范围。

　　混合39资格中12母线100MW、2–7秒脉冲的100/25μs精度阶梯失败，最大频差0.004664/0.001157Hz；恢复标签一致。独立追加mixed39_train05_12p5us_precision_v1使用12.5μs真实EnvPool，最大频差0.000448541Hz、相角0.003434368度、标签一致，门槛通过。复用参考前比较了当前生成Modelica文本与既有参考源码，逐字相同，registration.json保留输入摘要。原完整资格中的失败记录没有被改写，整套发布仍待补齐。

## 参数化弱网及固定外源角色

　　weak_grid.py新增明确星形WEAKGRID-Y2/Y4/Y8，分别3/5/9母线、2/4/8支路、3/5/9源监测、2/4/8动作槽、30/54/102三相电气坐标。VSG50MVA/10MW、H2秒、下垂5%，每并网点10MW/5Mvar需求。1母线为固定60Hz的Thevenin外源，没有SG机械调速状态。SCR按50MVA基准计算每个并网点的外网Thevenin阻抗，包含外源串联0.01Ω/1mH和线路阻抗；其他VSG不计入名义SCR，其实际耦合仍保留。SCR与X/R明确写入初始化及地图哈希，不伪称论文缺失的电气拓扑。

　　CPPkind34角色检查增加独立外源角色，SG/VSG/外源互斥，禁止外源M/D变更。外源频率方程固定，退出使用有限电阻接点，岛内VSG继续原方程。Python独立参考同步固定外源加速度。两种SCR及2/4/8规模潮流与容量通过；5项SCR/XR、全电气状态、外源/机组退出、局部重置和精确快照检查通过，用时9.80秒，日志weak_grid_native_tests.log。弱网三方法精确续训及既有33/118原生回归35项通过，用时77.37秒，日志weak_grid_training_old_backend_tests_v2.log。首次回归命令包含不存在文件而未执行，日志保留，未计入通过。

　　4VSG、SCR2/XR10、5MW增载在0.05秒投入的0.5秒独立参考weak4_scr2_load_native_v3，以及真实C++对照weak4_scr2_envpool_alignment_v2，最大频差1.305e-5Hz、相角0.000296446度、功率差451.805W、电压差0.000836948V、源RMS/峰值电流差0.012753/0.017879A。频率/相角门槛通过，SG机械状态数为0。首版空机械状态的Modelica数组构造式被编译器拒绝，保留错误产物；无SG时不声明该数组。v2原采样在事件根偏移处读取了投入前代数电压，导致6.866kV差异，原CSV与NPZ保持。v3采用统一重复事件组右极限采样，原生根时刻0.05000000000010567秒对齐至0.05秒，未修改方程。

　　weak4_parallel_frozen_execution_v1完成三方法×两seed、12/24步候选及validation选择/冻结test，worker返回码0，仍为0.1秒小预算执行预检。每个规模各8/5/12个45秒工况，训练SCR2/5、验证3、测试1.5/10，X/R10，涉及增减载、功率命令、外源/VSG退出、线路投切和短路。弱网4完整资格weak4_complete_numerical_qualification_v1已启动，2与8的完整资格尚待执行；地图文档maps/WEAKGRID.md记录参数、SC定义和事件。

　　当前全目录回归full_mixed9_weak_grid_tests.log继续运行，不能把上一版241项结果扩大为新增地图验收。混合39和弱网4资格、正式33 METHOD/MODELING冻结实验均继续执行；完整目标仍包括剩余混合地图、原39线路/源退出及其他电气任务，goal保持active。

　　新增9网和弱网版本完整回归254项通过，用时271.60秒，日志full_mixed9_weak_grid_tests.log。无测试失败。独立原生采样修正另有真实参考/EnvPool对照产物，完整电气门槛仍按登记范围评价。

　　IEEE9 METHOD五seed正式实验9_sync_method_envpool_frozen_formal_v1已启动，三方法、8独立电网/4线程、4096/16384/65536累计候选、validation选择及冻结test。准备工作区mixed9_qualified_execution_workspace_v1复制完整资格的不可变runtime，保留其原源码及扩展；为冻结工具补充只读原39背景拓扑/导出，不改变9网方程。registration.json登记资格manifest/report与正式plan摘要。最终实验再从该工作区建立独立冻结副本，严格资格源/二进制核验通过，未放宽当前资格消费的摘要要求。原qualification/runtime及25项原证据未修改。

　　正式9实验启动，尚无完整seed方法效果。正式33METHOD当前Kang seed1/2已有冻结test，MODELING仍继续；尚无三方法或四建模组完整5seed配对比较。混合39资格的12母线脉冲12.5μs复测门槛通过，原25μs失败仍保留；整套资格仍需版本一致的精度扩展与重发布。

　　正式9首次冻结启动在只读依赖路径检查处终止，未进入worker：准备工作区的实验室符号链接经过两层解析，与冻结登记字面目录不同，错误日志保留。仅调整新执行工作区envpool_openmodelica_lab为独立目录，vendor符号链接仍指向原只读厂商依赖；dependency_layout_fix.json记录变化，原资格目录和原实验室未修改。从同一冻结capsule恢复后真实experiment worker1398295已核验存活，资格核验仍严格执行。

　　弱网4的独立冻结weak4_complete_numerical_qualification_v1已25/25通过，complete=true、固定倍率1/1。该版本在原生采样修正之前冻结，资格仅涵盖声明频率/相角/触点及恢复标签，未授予完整电气量一致性或当前不同源码版本的无条件消费。弱网2/8完整资格与当前版本证据消费继续推进。

　　weak2_complete_numerical_qualification_v1及weak8_complete_numerical_qualification_v1已启动，各25个45秒工况、两独立worker、100/25μs阶梯，冻结当前右极限采样版本及扩展。当前load_qualified_suites核验实际拒绝跨版本消费9网旧扩展和弱网4旧物理/评分源，分别返回extension differs与electrical/scoring differs。该拒绝属于预期的证据边界；9正式实验使用资格版本副本，未通过关闭检查替代。混合39已有14个工况记录、13个通过，12母线脉冲的原阶梯失败及独立12.5μs通过保留，其他工况继续执行，完整组尚未发布。

## 原生参考的严格导入与精度补充

　　tools.import_native_reference新增独立原生CSV导入。导入前核对完整场景、固定控制器、当前生成Modelica文本与原参考逐字一致、原生成功完成日志、完整时间范围及有限信号。原场景/CSV/日志/模型/编译日志摘要写入reference_import.json，原证据只读，新产物明确imported_original_independent_CSV。当前右极限采样和统一评分重新执行，未声称再次运行Modelica，也未据导入授予EnvPool资格。

　　mixed39_train05_current_native_import_v1实际导入12母线100MW、2–7秒脉冲的45秒原生CSV，方程文本一致，统一评分仍survived/recovered均true。case_worker新增显式native_reference参数及输入摘要合同；CLI仅允许在明确case worker中使用该入口。mixed39_train05_current_12p5us_qualification_v1已启动当前版本真实EnvPool12.5μs复测，未覆盖原完整资格的失败记录。

　　5项既有资格/正式实验资格协议回归通过，用时以native_reference_import_protocol_tests.log为据。另以真实原生证据的临时副本验证场景不符、控制器不符及方程文本改变均在创建输出前拒绝，产物native_reference_import_rejection_checks_v1.json。该检查仅支持导入合同，不构成新增物理资格。后续完整资格精度扩展仍需逐工况验证，goal保持active。

## 整套参考组导入与当前版本资格

　　qualify协调器新增native-reference-group，核验上游已提交case台账、完整原生输入摘要、控制器、精确场景覆盖及来源唯一性，再由冻结worker逐个核对当前生成方程文本。原参考组只读，新组重新执行当前EnvPool、精度gate、台账及发布流程。resume-manifest登记并恢复同一参考组。消费导入资格时也核验当前原生导入器源码，未取消原物理/评分/扩展身份检查。

　　9_weak4_current_numerical_qualification_v2已启动IEEE9及4VSG弱网两张地图共50工况当前版本重验证，4个独立worker，复用方程一致的独立ModelicaCSV，重新运行100/25μs精度阶梯。当前已有36工况通过，仍未发布完整组。旧9/弱网4的25/25记录与正在运行的原正式9实验保持原版本，没有修改原证据。

　　混合39负荷脉冲mixed39_train05_current_12p5us_qualification_v1已qualified，真实12.5μs最大频差0.000448541Hz、相角0.003434368度、标签一致。原整套25μs失败未改写，整套混合资格仍待精度扩展及版本一致重发布。弱网2与8独立冻结组均25/25通过；任意学习动作、完整电气量及方法效果仍未由固定控制资格覆盖。

　　新增来源覆盖/歧义/控制器/台账篡改测试使用明确的synthetic合同数据，无原生仿真结论。首次新增测试因缺括号而收集失败，错误日志保留；修正后6项协议测试通过，用时2.97秒。补充只读缺失台账拒绝后6项通过，用时1.93秒，日志native_reference_group_readonly_tests.log。缺失上游台账在调用可归档的PhaseLedger.run之前拒绝，测试证明原目录及内容保持、没有产生interrupted目录。当前完整回归full_native_reference_import_tests.log仍运行，不能把历史254项通过扩大为新版本全目录验收，goal保持active。

　　9_weak4_current_numerical_qualification_v2已50/50通过，complete=true。当前load_qualified_suites严格核验实际通过，发布六个suite覆盖两图各8/5/12工况，没有放宽源码、导入器、扩展或精度gate。整套参考导入版本完整回归255项通过，用时245.87秒，日志full_native_reference_import_tests.log。之后新增学习动作重放模块，旧255项不能扩展为新模块全目录验收。

## 记录学习动作的独立Modelica重放

　　native_action_replay.py消费冻结评价的实际applied_parameters、时间与控制源索引，使用Modelica CombiTimeTable的ConstantSegments按原时间保持绝对M/D。只替换VSG参数方程，SG机械功率及固定外源角色保持，退休VSG恢复baseline。独立IDA/KLU重放完整记录期限，保留动作表、原评价与checkpoint摘要、Modelica源码、编译/执行日志、CSV与统一评分。策略不基于原生观测重新决策，所以该证据属于单条开环动作轨迹，未声称原生策略反馈闭环或整个动作空间资格。

　　grid9_kang4096_load5_native_action_replay_v1实际重放正式9 METHOD中Kang seed1、4096候选的45秒5母线负荷validation轨迹。最大频差6.984e-6Hz、相角1.464e-6度、恢复标签一致，gate通过；电气功率差91.279kW、电压差19.595V、RMS/峰值电流差2.899/3.914A、SG机械功率差1.936W单列，未授予全部电气门槛。该验证没有改变checkpoint选择或原评价产物。

　　同候选的7母线50ms短路轨迹grid9_kang4096_fault7_native_action_replay_v1已实际重放，频差0.001290344Hz超0.001Hz门槛，相角0.005269212度、触点差1.93e-11秒、恢复标签一致。gate明确failed，电气功率差2.156MW、电压差281.55V、源RMS/峰值电流差24.941/48.323A、机械功率差414.151W保留。该结果说明固定参数资格没有覆盖该条实际学习动作。

　　tools.replay_fast_actions以同一记录动作、不给策略新观测、不改变参数，重新执行真实EnvPool精度阶梯并与独立原生重放比较。12.5μs补充grid9_kang4096_fault7_envpool12p5us_replay_v1当前运行。首次CLI因多行条件括号缺失未执行，日志保留，修正后启动实际积分；没有改写原登记步长的失败轨迹。3项Modelica控制槽/退休/固定外源结构测试及来源合同检查共7项通过，用时0.63秒，日志native_action_replay_model_tests.log。包含动作重放模块的全目录回归full_native_action_replay_tests.log正在运行，goal保持active。

　　该条短路原评价scenario.json实际登记100μs，已核验，未将catalog最初25μs设定误当实际发布精度。细化到12.5μs的真实EnvPool重放完成：频差0.000086514Hz、相角0.000605436度、触点差2.27e-11秒、标签一致，gate通过。动作和策略均未改变；原100μs失败产物保持。未据此推定原生反馈闭环或其他学习轨迹已经通过。

　　动作重放版本完整回归258项通过，用时232.23秒，日志full_native_action_replay_tests.log。固定控制的当前版本IEEE9/弱网4共50资格已完成且严格消费验证通过；弱网2/8各25资格也已在其冻结版本通过。混合39原组24/25完成、23通过，剩余case_11已确认原生CSV达到45秒，实际快速精度步骤继续执行，未因观察等待而重启。原脉冲的25μs失败与当前12.5μs单case qualified保持独立，整套混合组需要后续版本一致的精度扩展。

　　混合39原完整资格最终25个工况全部执行，其中24个qualified，12母线负荷脉冲原100/25μs阶梯未通过，完整组不发布为complete。当前mixed39_current_complete_numerical_qualification_v2已启动独立新组，复用逐字相同的原生方程/CSV，重新执行100/25/12.5μs阶梯，4worker、25个45秒工况。原失败没有覆写，单case12.5μs通过没有替代新整套验证。正式33及9冻结任务继续运行，goal保持active。

## 混合网整套资格与真正原生反馈

　　mixed39_current_complete_numerical_qualification_v2已25/25通过，complete=true，三split发布qualified_suite.json。当前load_qualified_suites严格消费实际通过，保留原100/25μs失败和新精度阶梯证据。mixed39_sync_method_envpool_frozen_formal_v1已启动三方法×5seed、4096/16384/65536联合电网步候选、8独立电网/4线程、validation选模/冻结test，真实worker1800619已核验存活。初始准备命令完成plan写入及resolve，但误将其tuple返回值当dict打印而报错；正式冻结入口随后独立完成严格登记，不据该打印误差声称失败或跳过核验。

　　fmu_mixed.py新增独立FMI2反馈模型及FMUMixedBackend，原生模型只接受VSG当前M/D输入，SG机械动态及固定外源不接受动作。冻结策略逐决策读取原生观测并重新计算动作，未消费EnvPool电气状态或已记录动作表。evaluate的native-fmu分支按地图选择独立后端，主训练继续使用EnvPool；FMI无训练精确快照或批量训练资格。

　　首个grid9_fmu_feedback_load_export_v1导出得到FMU，但setCommandLineOptions拒绝fmiFilter=all。本地omc --help核验有效枚举为none/internal/protected/blackBox；改用none，并对导出Error显式拒绝。v2选项返回true，错误日志为空。归档resources/Network_flags.json实际含s=cvode，v1与v2都存在该标志，但v1过滤/其他选项没有完整接受，未用于评价。后续导出器检查归档solver标志，manifest记录验证字段；历史产物不改写。118导出入口同步修正过滤与错误检查，补充54个源与控制槽的显式接口，便于当前FrozenPolicy使用。

　　9_fmu_feedback_load_probe_v1采用0.4秒、5母线+20MW在0.05–0.2秒。独立FMU固定控制及Kang PPO4096候选反馈均真实运行，随后相同场景/权重由EnvPool重新闭环，未使用原记录动作。固定gate最大频差9.266e-6Hz、相角0.000105385度；Kang gate频差1.042e-5Hz、相角0.000087160度，survived/recovered标签一致，均通过。源监测7、动作槽4，原生日志确认CVODE/BDF及稠密数值Jacobian。产物grid9_fmu_feedback_fixed_probe_v1、grid9_fmu_feedback_kang_probe_v1及两个EnvPool对照保留全部轨迹和checkpoint摘要；短时接口证据未扩大为长期或工程稳定性。

　　45秒grid9_kang4096_load5_fmu_closed_loop45_v1真实原生反馈已启动，使用正式9 METHOD的validation场景及同一4096候选权重，独立FMU导出grid9_kang_load5_fmu45_export_v1归档solver标志已核验。当前未完成结果，不据0.4秒预检推定45秒通过。新增3项输入/SG/外源/退休结构测试及原FMU manifest合同共4项通过，用时0.65秒，日志fmu_feedback_contract_tests_v3.log。首次专项命令引用不存在测试文件而未执行，其日志保留，没有计入通过。全目录full_fmu_feedback_tests.log当前运行，完整goal仍未完成。

　　45秒Kang负荷原生反馈已完成，survived/recovered均true，与EnvPool原评价一致。gate频差1.073e-5Hz、相角2.292e-5度通过，原生墙钟33.715秒。每个后端各自根据当前观测决策，实际M/D最大差8.988e-10，SG机械功率差20.843W。产物grid9_kang4096_load5_fmu_closed_loop45_gate_v1.json保留；没有据此扩大为其他策略、短路或整套原生闭环资格。

　　原生反馈版本完整回归261项通过，用时236.39秒，日志full_fmu_feedback_tests.log。IEEE9验证7母线50ms短路的45秒独立FMU导出grid9_kang_fault7_fmu45_export_v1已启动，后续反馈验证继续实施；正式33 METHOD/MODELING、9 METHOD及混合39 METHOD的冻结任务仍运行，无完整多方法5seed科学比较结论，goal保持active。

## 学习短路闭环精度复核

　　Kang4096候选的45秒7母线50ms短路原生反馈已经完成。100μs普通协同的频差0.004940762Hz，25μs协同与12.5μs EnvPool反馈的频差0.001838861Hz，两项未通过0.001Hz门槛，标签均为存活且恢复，失败记录保留。

　　FMU原生日志为CVODE内部root finding NO。新协同调度读取原生fault.nextCheckTime，在其边界分段并加入1ns浮点越界余量，保持原生100μs零交越检测方程。grid9_kang4096_fault7_fmu_nativeclock_closed_loop45_v1真实完成45秒，用时40.226秒；与独立重新决策的12.5μs EnvPool相比，频差0.000122832Hz、相角0.000602630度、逐相开断时间差5.900e-8秒，登记门槛通过。实际M/D差6.515e-8，功率、电压、机械功率差分别单列，没有声明未采样电气峰值资格。

　　该原生结果与原正式100μs validation相比仍有0.001329133Hz频差，未通过门槛。固定控制资格未推广为学习策略资格，正式训练及原validation产物保留；后续方法比较需要选定冻结策略的精度复核。机器可读汇总grid9_kang4096_native_feedback_evidence_v1.json保存五组通过或失败gate及摘要，范围仅一个候选、一种子、两项validation工况。

　　FMU加载新增归档源码摘要及当前生成方程一致性拒绝检查，接点时钟合同及既有manifest专项共6项通过，用时1.60秒。当前完整回归full_fmu_native_clock_tests_v1.log运行中；此前完整261项通过对应加入这两项检查前的版本，证据范围分别记录。

　　当前版本完整回归已完成，263项通过，用时239.58秒，日志full_fmu_native_clock_tests_v1.log。该版本包含归档源码与当前方程一致性核验、原生接点时钟分段及全部既有回归。正式多种子任务仍继续运行，完整goal保持active。

## 原39被动减载扩展

　　load_z负值新增为原电阻负荷减少，按周期解实际母线电压校准名义MW。load39_reduction.py从原网络十九个负荷声明及三相连接建立清单，逐阶段校验重叠减载，不允许超过原有纯电阻负荷。离线矩阵更新既有负荷P，独立Modelica更新既有负荷剩余G；无负电导注入或Python运行积分。原282维电气坐标顺序保持，原生kind1继续承担批量物理推进。

　　8母线-26.1MW与4母线-10MW、0.1–0.25秒脉冲、0.4秒观察的独立IDA/KLU对照通过，频差4.088e-10Hz、相角2.415e-8度，功率差26.878W单列。专项11项通过，用时46.35秒，覆盖真实减载并行推进、随机M/D、快照恢复、正增载回归及重叠越界拒绝；日志original39_reduction_tests_v2.log。

　　45秒登记验证采用2–7秒减载、两秒确认窗。EnvPool完整评价original39_two_load_reduction45_envpool_evaluation_v1已完成，独立原生original39_two_load_reduction45_native_gate_v1真实进程2007025仍运行。当前原生尚未完成，不发布45秒数值资格。完整回归full_original39_reduction_tests_v1.log运行中。模型、参数与单位见methods/ORIGINAL39_LOAD_REDUCTION.md。整体goal仍active，原39线路/源退出、整套原生资格及剩余地图继续实施。

　　减载版本完整回归已完成，266项通过，用时242.12秒，日志full_original39_reduction_tests_v1.log。EnvPool45秒评价survived/recovered均true、最大频率分散0.0066984Hz、墙钟109.771秒；独立原生仍运行，尚未形成该45秒数值gate。原生实际二进制2009319与worker2007025均已核验，正式四组冻结任务保持运行。

## 原39统一原生资格与25工况登记

　　native39.py新增完整诊断与统一评分：十源频率/相角/功率、39母线电压、源电流代理、逐相实际触点、原生首次失步，保留完整诊断与终止前主评价轨迹。固定控制倍率写入原控制器绑定，电气网络与共同周期初态保持原模型合同；常数PQ、线路/源退出或其他短路母线仍未接入。

　　qualify接受原39并使用实际EnvPool候选；冻结副本增加原矩阵和拓扑，原39物理源码合同单独登记。短时original39_reduction_qualification_probe_v1已complete=true，100μs候选频差4.543e-9Hz、相角9.610e-8度、标签一致，严格消费实际通过。原生生成、终止评分、物理源码与资格/清单协议专项9项通过，用时4.20秒；该计数包含合成评分fixture，物理证据来自独立真实资格任务。

　　catalog39_sync_v1登记8train/5validation/12test，45秒同步任务；增减载和源功率均2秒开始，脉冲7秒恢复，短路为31母线50/75/100/125/150ms。exact split去重及被动减载额度验证通过。original39_complete_numerical_qualification_v1已启动25项独立原生资格，worker2114378与四个真实case worker核验存活，100/25/12.5μs阶梯，当前未完成。完整full_native39_qualification_tests_v1.log运行中。详情见methods/ORIGINAL39_QUALIFICATION.md。

　　上述当前版本完整回归269项通过，用时256.84秒，日志full_native39_qualification_tests_v1.log。此前45秒双母线减载原生任务original39_two_load_reduction45_native_gate_v1已完成并通过，最大频差6.965e-9Hz、相角2.320e-6度，功率差50.088W单列，原始Modelica积分成功日志和两后端轨迹保留。该任务属于单项长时门槛验证，未扩大为25工况资格或任意学习策略资格。整套25工况及正式多种子任务仍运行，goal保持active。

## 118整套原生资格改为EnvPool候选

　　qualify当前对全部受支持地图使用EnvPool快速候选，case_manifest显式记录后端。冻结副本统一携带私有扩展、矩阵背景和源码合同；历史33/118 Python资格及EnvPool迁移产物保留。118和33物理源码合同补充EnvPool适配与C++依赖，防止只校验Python参考后误消费已变化的原生运行实现。

　　native118独立模型增加118母线电压、54源电流代理及实际faultActive，进入完整诊断和统一安全/终止评分。FMI118之前重复生成firstSlip声明及监控的路径已修正，与独立原生共享一项sticky监控；电压诊断也共享一份方程，generate_feedback_reference可进行结构核验。专项12项通过，用时2.18秒，包含后端选择、源码合同和FMI结构，日志native118_envpool_qualification_contract_tests_v2.log。

　　native118_diagnostic_qualification_probe_v1真实0.1秒负荷脉冲冻结资格complete=true，频差1.037e-7Hz、相角1.464e-6度、标签一致，严格load_qualified_suites消费通过。修正后的native118_diagnostic_feedback_fmu_export_v1已经真实导出，原生固定控制闭环probe运行中，尚未发布该FMI gate。

　　118_complete_envpool_numerical_qualification_v1已登记并启动v3全部54工况，21train/12validation/21test，各45秒，8个独立worker，100/25/12.5μs阶梯。真实worker2209230与case worker核验存活；整套结果尚未完成。完整回归full_native118_envpool_qualification_tests_v1.log运行中，原39整套及四组正式多种子任务继续运行，goal保持active。

　　修正后的native118_diagnostic_fmu_closed_loop_probe_v1真实完成0.1秒独立闭环，54监测源，存活及恢复标签与EnvPool相同。gate频差3.202e-7Hz、相角8.344e-6度，通过；FMI墙钟105.809秒，日志为CVODE/BDF密集求解。该短时固定控制接口证据不扩展为45秒、短路或学习策略资格。实际独立模型中的电压及firstSlip各只有一项声明/监控，导出及FMI推进均已执行验证，历史重复生成问题的产物保持原范围。

　　当前完整回归270项通过，用时261.69秒，日志full_native118_envpool_qualification_tests_v1.log。118整套worker2209230、原39整套worker2114378及四组正式冻结训练实际进程核验存活；当前未发布54工况完成或完整五种子比较。所有主训练与批量评价继续采用EnvPool，goal保持active。

## EnvPool故障网格与粗细步长核验

　　frontier扫描当前默认EnvPool，显式记录后端、线程和case目录，原生数值资格默认为false。compare_frontiers新增相同冻结控制器/模板/网格的粗细对照，拒绝权重不同，保存频率/相角/实际触点gate、precision_sensitive及双边界。比较时间覆盖不足、无效case和标签变化均保留，未据粗细一致宣称原生资格或精确CCT。

　　协议7项通过，用时0.13秒；标签改变及权重拒绝采用合成fixture，真实IEEE9预检使用验证选定Kang65536权重，0.2秒观察、0/20/40ms网格、100与12.5μs，三项精度gate通过，最大频差0.000629423Hz，标签一致。产物grid9_selectedkang_frontier_interface_comparison_v1，不作为正式边界效果。

　　45秒固定与选定Kang存活扫描已启动，7母线2秒故障，0/50/100/200/400/800/1200ms、12.5μs，真实worker2317090与2317091核验存活。当前未发布边界或优势，后续原生gate与多种子比较分别完成。完整full_envpool_frontier_precision_tests_v1.log运行中，原39/118资格及正式训练继续运行，goal保持active。

　　原39冻结资格组当前前4项case_record均为qualified，尚未完成25项；118组当前仍生成和执行首批原生参考，无完整case记录。45秒固定存活扫描已完成3个时长，选定Kang完成2个时长，整体扫描未完成，未据局部结果发布边界。四组正式方法/设计实验均保持运行。

　　当前完整回归273项通过，用时261.42秒，日志full_envpool_frontier_precision_tests_v1.log。源码接口、边界比较及既有回归覆盖已通过；长时边界扫描、独立原生资格、多方法多种子效果仍继续执行，完整goal保持active。

## 简化GFL风场组件准备

　　gfl_current.py及components/gfl_current.cc新增理想本地电压坐标中的PQ电流注入、有功指令一阶状态、可用功率限制、径向视在功率/电流限幅和低压正则化。三相电流向电网投入，零序注入为零，风场不成为VSG的M/D动作槽。C++批次组件按源码摘要冻结构建并核验库摘要，没有重建既有EnvPool扩展，当前envpool_integration_complete=false。

　　独立Modelica组件gfl_current_native_component_probe_v2真实执行0.4秒，含PQ变化、可用功率、5%电压/零电压和使能切换。状态差0.03365W、电流差9.865e-7A、有功差0.02859W、无功差0.000406var，通过组件门槛；源码、CSV、二进制摘要和双方轨迹保留。四项组件测试通过，用时1.50秒，覆盖功率守恒、非平衡电压、限流/使能、ZOH组合及库损坏拒绝。components源码已进入provenance快照。该证据未扩大为完整电网、PLL/内环/DC能源、物理断路器重接或论文参数复现，GRID39-Y8与KUNDUR16-Y4仍继续实施。

　　当前完整回归277项通过，用时263.13秒，日志full_gfl_component_tests_v1.log。45秒固定与选定Kang的IEEE9扫描都已完成，7个网格点到1.2秒均通过，invalid_count=0；仅给测试范围内下界，两者当前未显示边界优势，numerical_qualification_complete=false。原39与118冻结资格当前各8项qualified，整体分别25/54项尚未完成，正式多种子实验继续运行。完整goal保持active。

## GRID39-Y8风场混合地图准备

　　Wind39Circuit已建立2SG、8GFL风场和8储能VSG的342维全RLC运行点。角色与位置由wind39.py固定，物理正负负荷仍来自原MATPOWER39表；31母线有功超限通过公开的平衡源和有功裁剪准备解决。无事件初态残差3.1575e-13pu，GFL C++初始电流误差2.665e-15pu。

　　native_wind39.py将GFL模型设置为10Hz PLL、5ms电压状态、2ms电流状态、0.1s有功状态，保留P/Q容量与1.2pu电流限制。无事件2秒IDA/KLU探针频率误差4.230e-9Hz、firstSlip=-1，通过短时门槛；W2在0.1s退出的1秒探针完成，P/Q注入均为零。两个真实产物wind39_native_steady2s_pll_diagnostics_v4、wind39_native_w2exit1s_pll_diagnostics_v4保留源码、CSV、信号和注册信息。

　　风场模型当前为独立原生准备，envpool_integration_complete=false。GFL状态尚未接入EnvPool SparsePlant、快照、观测和RL动作，未登记GRID39-Y8的8/5/12 scenario split，也未形成45秒或多种子baseline。低SCR、LVRT、PWM/LCL、风轮/DC能量、热限幅和断路器重接仍属于待实现边界。完整回归在GFL接口新增后继续核验，长任务及39/118整套资格仍运行。

　　旧版本资格组因源码合同变化拒绝resume，16/25原39和24/54原118结果保留为历史版本。当前版本已启动original39_complete_numerical_qualification_v2及118_complete_envpool_numerical_qualification_v2，分别使用2个worker和当前源码新建全部case，避免混入旧物理合同。当前新组尚未完成，未发布qualified_suite。

　　当前v2首批原生CSV仍在推进45秒期限，最新观测约推进到原39 6.61秒、118 6.96秒；case_record尚未写入，worker未退出。没有依据部分CSV提前判定gate或资格。磁盘剩余约106GB，当前运行继续使用2个worker以控制资源。

　　GRID39-Y8准备清单已登记为catalog_wind39_y8_preparation_v2，train/validation/test为8/5/12，事件包括负荷脉冲、三相短路和风场退出。清单状态明确为registered_preparation_not_executable，要求EnvPool GFL状态、快照、观测及同源原生参考全部接入后才能执行；该清单不参与当前资格worker。

## 当前源码资格台账修正

　　此前记录中“33-TIE完整25项资格已完成”的表述对应旧源码版本。对当前工作区执行`load_qualified_suites(outputs/vsg_bench/33_tie_sync_numerical_qualification_v1)`时，源码摘要核验返回`Current electrical/scoring implementation differs from qualification`，因此旧目录只能作为历史证据，不能用于当前实验登记。

　　当前源码下的`33_tie_sync_numerical_qualification_v2`已完成25/25个case，三个split均发布`qualified_suite.json`，并由当前源码的`load_qualified_suites`严格消费为train 8、validation 5、test 12。当前39与118资格组继续运行；它们仍未完成整套当前源码资格。

　　当前33-TIE资格套件曾启动`envpool33_tie_current_alignment_v1`全量EnvPool执行与逐case对拍，早期执行状态记录为首个train split已写入2个结果；最终状态见下段。

　　`envpool33_tie_current_alignment_v1`现已完成25/25项全量对拍，train/validation/test分别为8/8、5/5、12/12，三组invalid均为0，最终`report.json`标记`passed=true`。对拍范围为登记固定控制器的记录决策轨迹，不扩展到任意学习动作或未采样EMT电流峰值。基于当前资格与对拍证据，新增`configs/experiments/33_tie_sync_method_envpool_qualified_registered_v1.json`，并完成resolve-only登记；正式五seed训练尚未启动。

## 33-TIE三方法EnvPool执行探针

　　`configs/experiments/33_tie_sync_execution_probe_v1.json`已完成单seed、4与8个joint steps的执行探针。Kang PPO、Yang SAC和MAPPO-STAB均生成checkpoint、validation-4、validation-8及12项test结果；固定控制器对照也完成12项test。三种方法和固定控制器均使用当前源码下的33-TIE数值资格套件与EnvPool后端，结果目录为`outputs/vsg_bench/33_tie_sync_execution_probe_v1`，总账本记录16个阶段。

　　该探针用于核对训练、冻结评价、指标聚合和产物链路，训练步数属于smoke级执行量，不构成方法效果结论。MAPPO-STAB test聚合中12个场景的recovered_rate和survived_rate均为0.6667，固定控制器对应值也为0.6667；MAPPO的settled_success_mean_s为5.5825，固定控制器为5.6238，frequency_ise_mean_hz2_s分别为1.8906和1.9155。其他指标及三种方法的完整逐场景结果保留在各自`aggregate.json`，不能据此替代正式多seed训练。

　　执行器在全部结果落盘后停留于EnvPool线程收尾，已结束该收尾进程并移除遗留锁文件；已生成的结果、源码快照、工作树补丁和账本保持不变。正式五seed、多joint-step训练以及39/118当前源码资格仍未完成，goal保持active。

　　最近一次核心回归覆盖cases、catalog、checkpoint、compare、curriculum及EnvPool 39/33/风场接口，共60项通过，用时67.50秒。当时记录为原39 20/25、IEEE118 19/54；原39随后已完成，IEEE118仍由资格主进程及原生case worker继续运行。

　　原39当前源码资格任务现已完成25/25，train/validation/test为8/5/12，三个`qualified_suite.json`均已生成。消费核验通过；期间新增的GRID39-Y8注册只涉及`specs.py`的精确追加行，`qualify`现以受限兼容规则允许该无关地图注册漂移，其他电气或评分源码变化仍拒绝消费。`test_qualify.py`新增该兼容规则的正反例，资格套件实际由`load_qualified_suites`加载通过。

　　`original39_current_alignment_v1`现已完成25/25项当前EnvPool对拍，train/validation/test分别为8/8、5/5、12/12，三组invalid均为0，`report.json`标记`passed=true`。该证据覆盖登记固定控制器的记录决策轨迹，仍不扩展到任意学习动作或未采样EMT峰值。

## 当前冻结训练与原39登记

　　新增`configs/experiments/original39_sync_method_envpool_qualified_registered_v1.json`，引用当前原39资格train/validation/test三组套件，五seed及4096/16384/65536 joint steps。resolve-only通过，产物`original39_sync_method_envpool_resolved_v1.json`；此配置尚未执行正式训练。

　　`33_tie_sync_method_frozen_v1`已启动五seed、三方法的正式预算执行，使用私有冻结源码和EnvPool二进制。当前Kang PPO seed-1与seed-2已完成三档训练、validation及test；seed-3已完成三档训练与validation，test进行中。其余seed及Yang SAC/MAPPO-STAB尚未完成，不发布完整方法比较结论。冻结worker当前PID1116925及launcher1116356经进程核验存活。

　　IEEE118资格当前38/54项case记录，尚无完整qualified suite；资格主进程2794845及case worker仍运行。整体goal保持active。

## 原39冻结执行探针

　　新增`configs/experiments/original39_sync_execution_probe_v1.json`，引用原39当前资格套件，单seed、4/8 joint steps，Kang PPO/Yang SAC/MAPPO-STAB均采用2个并行环境及2线程EnvPool。`original39_sync_execution_frozen_v1`已冻结源码与二进制并启动，实际worker2423761经核验存活，Kang checkpoint-4已生成。此探针验证接口与产物链路，未完成整套评价，不能作为算法效果比较。

　　资格消费与实验登记专项7项通过，用时1.85秒。33-TIE五seed正式冻结实验worker1116925和IEEE118资格主进程2794845继续运行，IEEE118当前记录38/54。新增混合风场EnvPool集成与KUNDUR16地图仍待实现；整体goal保持active。

## 风场PLL C++动态核心

　　新增`components/gfl_pll.h`七状态PLL/GFL核心，对应原生`GFL_PLL_MODEL`连续状态方程与电流输出；保留功率、电压、电流滤波以及PLL积分抗饱和。C++编译执行不变量测试1项通过，用时0.72秒。当前仍未接入SparsePlant、EnvPool快照或批量观测，GRID39-Y8继续标记preparation，尚未执行耦合动态资格。

## PLL组件动态原生对拍

　　`gfl_pll_probe.py`已真实编译独立Modelica PLL模型和七状态C++核心，0.4秒轨迹包含电压跌落、零电压、P/Q命令与可用功率变化、相位跳变和退出/恢复。两侧10μs最大积分步长、1ms输出采样；C++为独立RK4组件积分，Modelica采用IDA。当前v2通过全部预设门槛，最大相角差1.484e-10rad、电流差0.02280A、有功差567.780W、无功差326.195var。

　　产物`gfl_pll_native_component_probe_v2`保存双方CSV、signals、源代码、二进制、事件对齐与摘要。它验证独立组件动态实现，未验证SparsePlant耦合、EnvPool快照、风场电网短路或学习动作。GRID39-Y8仍属preparation，下一步完成GFL电流注入和七状态与电气求解器的共同推进。

## GFL旋转坐标注入与状态接口

　　`components/gfl_bank.h`新增多端口GFL状态容器，将母线旋转复数电气坐标还原为瞬时三相电压，以与原生相同的sqrt(2/3)电压/电流基准进行Norton电流注入，输出各端口七状态导数和电流/功率诊断。母线端口使用零基索引，未注入的电气坐标保持零；在线掩码仅控制端口电流。当前合同为60Hz共同电气基准，其他频率明确拒绝。

　　容器提供重置及七状态快照/恢复，恢复先核验维度与有限性再更新状态。`test_gfl_bank.py`与`test_gfl_pll.py`两项真实C++编译执行通过，覆盖旋转坐标回代的70MW功率、非目标母线零注入、退出零注入和错误快照拒绝。接口尚未接入SparsePlant子步、projection或EnvPool模型导出，不能据此声明GRID39-Y8可执行或已通过耦合资格。

## 风场SparsePlant实际耦合首项验证

　　SparsePlant已加入可选GFL端口，七状态与电气子步共同推进，状态导数采用预测/校正，端口电流进入母线电压方程及代数投影。风场端口要求正电容储能；新风场快照schema5追加56个GFL状态，无风场保持原schema4/1。`envpool_wind39_probe.py`导出2SG、8VSG、8GFL完整模型并使用私有扩展执行；默认EnvPool二进制尚未替换。

　　首轮注入仅保留瞬时电流，耦合轨迹出现电压/功率较大误差，未作合格证据。已改为从alpha/beta电流重建正序复数注入，保留正交分量；新增旋转坐标稳态RHS不变量测试通过。修正后`wind39_envpool_steady100ms_v3`与`wind39_native_steady100ms_coupling_v1`真实对拍通过，10μs积分、0.1秒无事件：频差3.211e-9Hz、相角3.510e-10rad、功率差7.811W、电压差0.001894V、GFL七状态原始最大差1.015e-5。全部电气/机械/GFL状态快照重放逐值一致。

　　当前新增源码与私有扩展尚未完成既有地图整套回归，当前工作区的旧资格消费会因电气源码变化拒绝；既有冻结任务保留其私有源码和旧扩展继续运行。风场退出、短路、长时、完整观测与正式suite仍待验证，不声明GRID39-Y8正式可执行资格或论文复现。整体goal保持active。

## 风场退出扰动精度阶梯

　　新增`compare_wind39.py`，对同初态、同事件、同时间网格的独立Modelica/EnvPool记录进行完整电气与七状态对拍，检查非有限值、快照重放，并冻结产物摘要。频率门槛0.001Hz、相角0.1度、功率10kW、电压1V；七状态按字段分别设门槛。协议测试使用合成fixture验证电压失败保留、事件不匹配及非有限轨迹拒绝；与GFL C++不变量合计4项通过，用时1.60秒。

　　W2在0.05秒退出、观察至0.1秒的真实耦合对拍，10μs和1μs均未通过功率/电压门槛，失败记录完整保留。步长降至0.5μs后通过全部门槛，最大频差1.336e-7Hz、相角差6.218e-10rad、功率差4042.601W、电压差0.53760V，七状态也通过，快照重放一致。通过产物为`wind39_envpool_w2exit100ms_0p5us_v1/comparison.json`，参考`wind39_native_w2exit100ms_coupling_v2`。

　　该结果仅验证0.1秒固定动作W2退出，不能扩展为长时、任意事件位置、短路或学习策略资格。退出瞬态需要比无事件更细的积分步长，正式suite需逐场景精度验证；性能与训练预算尚待评估。默认扩展未替换，冻结历史任务继续运行。

## 0.5秒退出对拍与既有地图回归

　　私有源码副本`wind_extension_regression_v1/runtime`使用新增风场扩展，既有33/39/118/混合网推进与快照专项47项通过，用时71.69秒，日志`wind_extension_regression_v1/pytest.log`明确记录实际导入副本路径。该回归对应冻结物理实现，尚未替换默认扩展或重新发布当前源码整套资格。后续已把GFL头文件纳入实验和电气快照源码摘要，避免遗漏编译依赖。

　　W2在0.2秒退出、观察到0.5秒的真实对拍使用0.5μs步长，通过既定电气与七状态门槛：频差1.328e-7Hz、相角差3.497e-9rad、功率差4051.852W、电压差0.53761V，快照重放一致。时钟最大累计差3.320e-12秒，比较器按既有1e-9秒事件容差核验并记录，不修改电气门槛；协议测试覆盖微小浮点差接受与微秒采样错位拒绝。产物为`wind39_envpool_w2exit500ms_0p5us_v1/comparison.json`。该证据未扩大到长时、短路或正式suite。

## 风场EnvPool诊断与退出边界

　　原生State与EnvPool输出新增wind_state、wind_power、wind_reactive、wind_frequency、wind_current_rms、wind_current_peak，无风场模型字段维度为零。风场探针从info读取诊断；快照重放同时核验新增字段。退出在线状态按皮秒时间格点判定，修复0.05秒边界因舍入误差仍显示在线的问题。

　　`wind39_envpool_diagnostics_w2exit100ms_0p25us_v1`真实退出对拍通过扩展的全部电气/GFL诊断门槛，退出时刻及之后P/Q/电流为零，重放一致。0.5μs新增无功门槛未通过，保留失败记录；0.25μs下GFL有功差1773.359W、无功差3176.032var、PLL频差1.213e-6Hz、峰值电流差5.397e-5A。参考同前100ms独立Modelica退出轨迹。

　　私有全量回归v2为286通过、1项冻结依赖符号链接核验失败，随后退出段错误；登记依赖解析路径修复后，v3为287项通过，但进程仍在退出阶段段错误。因此未声明干净全量通过或默认扩展可替换。调试器下47项电气/快照专项通过并正常退出，全量调试器复现已启动，等待调用栈。现有冻结任务继续运行，整体goal保持active。

## 全量退出段错误根因及修复

　　调试器以四项GFL测试复现退出SIGSEGV，栈顶为动态链接器`_dl_fini`；全量旧副本同样复现。根因是库损坏fixture使用write_bytes截断重写已经ctypes加载的共享库，破坏仍被映射的退出数据。测试现改为另建损坏副本并原子替换路径，保留已加载inode，同时继续验证摘要拒绝及旧kernel可调用。四项专项修复后通过且退出码0。

　　`wind_extension_regression_v4`当前源码和诊断扩展的完整测试套件287项通过，用时276.04秒，实际进程退出码0，worker_status.json已保存。历史v2/v3的测试通过数与退出异常日志保留。默认扩展新构建已启动；旧资格不能自动迁移到当前电气源码。既有冻结训练和118资格继续使用其私有版本，整体goal保持active。

　　默认EnvPool扩展构建现已完成，源码摘要与当前native_sources一致，二进制摘要c78cc71081257b9f25252b004e58709829d307c797612011541182b13b601b67与通过287项回归的私有扩展逐字节相同。历史二进制归档保留，三组既有冻结进程核验存活；118冻结资格当前42/54，尚未迁移为新源码资格。

## 跨地图原生参考精确复用

　　`tools/import_native_reference.py`现在支持33、原39与118，原有混合网路径保留。复用前逐字核对当前生成Network.mo，并检查118的Components.mo、原39的Components.mo/Controls.mo；共同检查scenario、固定控制器、完整期限及原生成功日志。复制原CSV后用当前右极限采样/评分形成新证据，结果明确记录imported_original_independent_CSV，不宣称重新执行Modelica。资格注册摘要现在包含所有支撑Modelica文件，避免只登记Network.mo。

　　33/原39/118各一项真实参考导入已成功。原39首次多线程BLAS生成的潮流初态末位差异导致精确方程拒绝；统一至原任务单线程BLAS后逐字匹配，未放宽比较。方程变化及118支撑组件变化拒绝测试、资格编排与采样专项共13项通过，用时2.18秒。33/118原生采样评分抽为共享函数，原生运行与导入复用同一实现。

　　`33_tie_sync_imported_numerical_qualification_v3`与`original39_imported_numerical_qualification_v3`已启动当前源码各25场景资格，复用只读独立原生证据，重新执行EnvPool100/25/12.5μs精度阶梯，不沿用旧快速后端通过标签。当前整套仍在运行；旧118资格主进程继续执行其冻结版本，完成后再判断参考可复用性。整体goal保持active。

## 风场三相短路首项对拍

　　风场原生参考与EnvPool探针已接入共同电气EventSpec清单，记录fault_active和三相actual_open，比较器核验事件身份、触点状态/时间及远离切换边界的故障状态错位。母线3三相接地在0.05秒投入、0.10秒申请清除，Rf=.001Ω、Rg=.01Ω，保留原线路，观察至0.20秒。

　　默认原生容差1e-9/maxStep100μs下，EnvPool0.25μs与0.0625μs均未通过严格功率/电压门槛，失败轨迹保留。原生参考改为容差1e-11/maxStep1μs后，Network.mo逐字保持相同；与既有0.0625μs候选对拍全部通过：频差6.307e-8Hz、相角差6.452e-9rad、电网功率差2207.559W、电压差0.10157V、风场有功差1538.193W、无功差1605.095var。三相开断时间差4.201e-12秒，fault_active无远边界错位，快照重放一致。原生精度差单独记录于native_precision_comparison.json，不将旧参考误差归因于RL方法。

　　通过产物`wind39_envpool_fault3_50ms_200ms_0p0625us_v1/refined_reference_comparison.json`只覆盖该短时固定动作故障，未发布长时、其他故障位置或学习策略资格。风场事件/比较器相关8项回归及5项协议测试通过。

　　当前新源码33-TIE与原39导入资格均已25/25完成，train/validation/test为8/5/12，三个套件均由当前load_qualified_suites消费通过。参考逐字核验、重新采样评分与新EnvPool精度验证已执行，未沿用旧快速后端标签。其他冻结训练与旧118资格任务继续运行，整体goal保持active。

## 风场与同母线储能的设备身份

　　EventSpec新增wind_trip，target为一基风场编号1至8，unit固定wind_index，退出永久生效，重连拒绝。该事件只允许GRID39-Y8；source_trip继续表示指定母线的SG/VSG源触点。wind_probe_events.split_events将GFL退出单独形成Norton端口在线时刻，其他电气事件交由混合网求解器，避免风场与同母线VSG互换身份。

　　原生参考与EnvPool探针都支持显式wind_trip清单。真实`wind39_explicit_w2_exit30ms_v2`在0.02秒退出W2、观察到0.03秒，风场P/Q为零，同母线31的储能VSG保持operating=true且功率非零，快照重放一致，证据device_identity.json已保留。设备索引、重复退出和其他地图拒绝等专项共9项通过，用时0.62秒。

　　`catalog_wind39_y8_preparation_v3`新登记8/5/12清单，旧清单保持历史版本；wind_exit现在使用W2编号2，未以母线source_trip冒替。新清单仍为registered_preparation_not_executable，统一EnvPool benchmark adapter、完整RL观测和长时数值资格尚待完成。由于新增事件schema源码，刚完成的33/原39 v3资格属于变更前冻结版本，当前严格消费需在schema稳定后重新验证，不以旧摘要标记当前工作区合格。整体goal保持active。

## 风场统一EnvPool评价与训练接口

　　EnvPoolWind39Backend已接入native_backend和NativeGridBatch。地图保留39母线、2台同步机、8台储能VSG和8台GFL风机；控制动作只有8组M/D，同步机参数固定，GFL诊断独立于10个构网频率源。wind_trip使用风机编号；同母线储能VSG的运行掩码不受该事件影响。统一评价保存7维风机状态、P/Q、PLL频率、RMS/峰值电流和在线状态。风场模型数组由envpool_models_wind39共同生成，探针与benchmark采用同一导出合同。

　　wind39_unified_exit30ms_v1在0.02秒退出W2，观察到0.03秒，步长0.25μs、决策间隔1ms。该统一评价与旧wind39_explicit_w2_exit30ms_v2的模型SHA256相同；时间、频率、相角、功率、电压和全部风机诊断数组逐值相同，结果保存在prototype_contract_comparison.json。此比较验证适配器保持既有探针行为，独立物理精度仍由此前OpenModelica对照限定。

　　wind39_unified_adapter_checks_v1共10项通过，用时86.49秒，进程退出码0。验证包含单环境恢复、双模型EnvPool并行恢复及局部重置、风机退出与同母线VSG身份，以及Kang PPO、Yang SAC和MAPPO-STAB三种学习器跨退出事件的完整续训一致性。每个学习器使用44联合步连续执行，并与38+6联合步分段执行比较runner、learner、policy与optimizer。该预算用于合同检查，不报告学习收益。

　　catalog_wind39_y8_preparation_v4登记8/5/12场景，状态为executable_unqualified，旧目录保留。统一执行入口已开放，45秒全部场景数值资格仍待完成。登记100μs步长没有覆盖此前退出/故障需要的精细步长，后续须逐工况选择并验证步长，再进入正式冻结比较。风场退出后重连、风功率变化和其他混合地图仍属于待实施范围；完整goal保持active。

## 风场45秒固定控制验证已启动

　　新增tools/frozen_wind_validation.py，将独立OpenModelica参考、EnvPool候选和严格轨迹比较组织为顺序工作流。工作流冻结源码、数据、组件、二进制及事件JSON，逐阶段校验冻结文件；worker_status.json记录实际子进程PID、阶段退出码和最终比较摘要。单项失败保留对应产物并结束该工作流，不自动重启或覆盖先前结果。只读EnvPool实验目录采用解析后的绝对路径。

　　wind39_steady45s_frozen_validation_v1执行无扰动；wind39_load30_20MW_45s_frozen_validation_v1执行母线30在10秒增加20MW恒阻抗名义负荷、15秒撤回。两项固定原参数任务均观察45秒，候选步长10μs、记录间隔1ms；原生参考容差1e-9、最大步长100μs。已经启动真实原生进程，尚未产生最终对拍结论。该批次首先检查长时初态和普通负荷事件，不能赋予风机退出、三相故障或任意学习动作数值资格。

　　本轮再次核实33联络线正式方法比较、原39执行检查和118完整资格进程均在运行。118完成46/54且全部通过，33联络线Kang PPO第五种子已有16384步检查点，原39Yang SAC已有8步执行检查点。后两者分别属于正式预算比较和执行预检，预算口径保持原登记值。

## 风功率命令事件与长时增载准备修复

　　EventSpec新增wind_power，target为风机编号1至8，amplitude为相对初始有功给定的MW变化，ramp_s为上升/下降命令斜坡时长，off_s撤回时采用阶跃恢复。永久变化和脉冲分别支持。命令通过既有100ms功率滤波和2ms电流动态执行，保持风机在线；重叠命令、负有功和超过已声明可用功率的命令拒绝。当前地图可用功率等于初始出力，因此向上余量仍待显式声明；本次未声称+10%增功率场景已经实现。

　　C++求解器按时刻重建风功率命令，并使积分子步对齐命令开始、斜坡结束和撤回边界。OpenModelica采用独立分段表达式。W2在0.02秒降低10MW、0.01秒完成斜坡、0.07秒撤回、观察0.1秒，10μs EnvPool与容差1e-11/maxStep10μs原生参考全部门槛通过。有功差3.1076W、最大频差1.8132e-9Hz、功率滤波状态差0.3781W；快照重放一致。产物wind39_envpool_w2_ramp_pulse100ms_10us_v1/comparison.json只覆盖该短时固定动作。

　　wind_power_extension_regression_v1冻结版本完整300项通过，用时351.11秒、退出码0。该冻结包含风功率原生执行、物理动态滞后及设备在线身份测试；冻结后新增的物理负荷校验和参考复用检查另行验证。二进制d387e430974cc5f0bb97ca3f89ef9f9384258927634791778926f50a0d9ef4ff已核对源码哈希，并用原子替换提升为默认扩展，既有进程加载的二进制inode保留。

　　45秒母线30增载首版的独立原生参考成功，但EnvPool模型导出失败。原因是Grid33Plant公共事件路径用扣除风电后的潮流净需求检查负荷，误判风场负净需求。现在改用c.physical_bus中的实际负荷表；增加20MW接受，原负荷为零时减少1MW仍拒绝。原失败证据不覆盖。frozen_wind_validation新增原生参考复用，核验事件默认字段规范化、容差/步长、完整采样时域、成功日志和Network.mo逐字身份；六个原始文件复制并记录SHA256，未声称重新执行原生仿真。改变物理模型的复用拒绝测试通过。

　　wind39_load30_20MW_45s_frozen_validation_v2已启动，复用首版相同Modelica参考、冻结当前修复源码与新二进制，仅重新执行EnvPool及对拍。无扰动45秒首版原生频差3.2625e-8Hz且稳态门槛通过，其EnvPool工作进程仍在运行，尚无完整比较结论。整体goal保持active。

　　提升默认扩展后，当前工作区风功率事件、物理负荷校验、参考复用拒绝和严格比较器9项检查全部通过，用时3.56秒。冻结完整回归与其后专项检查分别保存口径，不将300项旧冻结记录改称当前源码完整测试。

　　随后无扰动45秒首版进入比较阶段并被时钟门槛拒绝，原生与EnvPool均正常结束，失败来自采样时钟差，尚未执行其他数值门槛判定。差值与末端时刻保存在clock_gate_diagnostic.json，候选完整轨迹仍保留。后续修复积分决策时钟累计漂移，不放宽1ns时钟门槛。上述“仍在运行”仅表示此前检查时刻。

## 精简交付的当前版本验证与使用入口

　　按最新精简要求，不再实施可选地图、模型和事件。SparsePlant的33/34类决策循环不再舍弃每步末端小于1e-10秒的积分余量，将浮点尾量并入最后一个物理子步，事件边界仍可进一步截断。原39/118的其他积分路径保持原算法。release_clock_checks_v1冻结当前源码与私有扩展，52项通过，用时120.43秒、进程退出0；包含45秒/45000次决策时钟、快照重放、原39、118、33及混合网随机动作/事件对照。45秒时钟误差小于2e-11秒，未放宽原1ns对拍门槛。

　　二进制33d4a7782a621999c8e7a251f38c2b95e3aaffc9a428e745e8b243b51ec004c3经源码/文件哈希核验后原子提升为默认EnvPool扩展。QUICKSTART.md提供实际执行过的固定评价、Kang PPO/Yang SAC/MAPPO-STAB各64联合步训练、三种检查点冻结评价及四候选固定调优/载入命令。五项评价均完成1秒、监测54源，并记录投入/撤回两个事件；训练均有实际参数更新和检查点。9组产物通过核验，记录于quickstart_verified_v1/report.json。这些预算只验证执行链路，不报告学习收益或方法排名。

　　README已精简，RESULTS_INDEX保留冻结资格、当前检查与失败范围的可点击索引；旧专题资料继续保留。精简范围第1和第3项收尾完成。原39执行检查与118完整资格尚待进程结束后归档，整体goal保持active。

## IEEE118完整资格最终归档

　　118_complete_envpool_numerical_qualification_v2的主进程已结束，qualification_report.complete=true，54/54工况全部通过；训练21、验证12、测试21。使用该任务冻结runtime执行load_qualified_suites，严格核验源码、ledger、逐case门槛和发布套件后，三个套件均消费通过。最终归档位于ieee118_final_archive_v1/report.json，记录摘要哈希和选定积分步长统计。

　　该资格属于冻结源码及固定登记控制器，当前工作区后续schema、组件和时钟变更仍按严格合同区分，不修改旧manifest使其冒充当前资格。学习策略与未观测EMT峰值不在此资格范围。精简交付第2项中的118归档完成，原39MAPPO测试继续运行。

## 原39三种学习基线测试完成

　　原39Kang PPO、Yang SAC和MAPPO-STAB各自12个测试工况均完成、invalid_count=0；验证选择和检查点SHA256已逐一核验，保存original39_methods_archive_v1/report.json。预算仅4/8联合步、一种子，SAC选中检查点没有梯度更新，因此不报告学习效果或排名。

　　实验主进程随后执行原计划中的fixed_default_test。三种学习基线完成不代表整个experiment_report已生成；此前“汇总处理中”遗漏了该固定参照执行阶段。固定参照与最终实验报告仍待归档，不追加新预算或重启。

## 精简版本交付收尾完成

　　原39完整执行预检进程退出码0，experiment_report.all_requested_seed_runs_scored=true。Kang PPO、Yang SAC、MAPPO-STAB及固定原参数参照各完成12个测试工况；使用冻结runtime的read_run重新从48条signals轨迹评分，并与最终报告的恢复率、存活率、异常时间和频率ISE核对一致。选模仅使用validation，测试未参与选择。归档original39_final_archive_v1/report.json记录最终报告、ledger、退出状态及选定检查点哈希；4/8步、一种子的执行预检不支持学习效果结论。

　　当前源码source_hashes与release_clock_checks_v1冻结源码逐文件相同，默认扩展与检查胶囊二进制哈希相同。补充规格、指标和套件16项通过，用时0.50秒。52项物理/时钟检查、9组推荐命令产物、118冻结54项资格和原39执行报告构成当前精简范围证据。三项必要收尾均完成，当前范围不再要求可选地图、复杂器件或正式五种子排名。

　　已有33联络线正式五种子实验继续按原计划运行，属于独立研究实验，未追加预算，也不作为软件交付门槛。风场此前长时失败、旧源码资格与当前源码差异均保留；风场完整资格尚未发布，不能扩大当前数值结论。
