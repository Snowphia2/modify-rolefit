# 多VSG电网Benchmark完整版文档

　　本文档是`vsg_bench`的完整版单文件汇总，合并原始建设规格、当前交付范围、实现状态、方法说明、地图定义、使用入口、训练记录、验证证据、正式实验报告和文献依据。代码集中在`vsg_bench/`目录，独立OpenModelica参考位于`openmodelica_vsg/`，历史迁移性能记录位于`envpool_openmodelica_lab/`。阅读当前能力以本文档及`README.md`、`RELEASE_SCOPE.md`、`RESULTS_INDEX.md`为准；原始规格中仍保留部分后续设计，当前完成条件以精简交付范围为准。

　　文档结构：第1至3章为系统目标、交付范围和场景身份；第4至6章为地图、事件和指标；第7至8章为基线、训练协议和EnvPool运行后端；第9至11章为历史实现、训练记录与迁移性能；第12至13章为正式实验报告和证据索引；第14章为目录导航、文献依据与边界声明；第15至20章为系统模块、配置产物、数值验收、实施阶段、代码资产和维护说明。读者可按用途跳转，不要求顺序通读。

## 1. 系统目标与实验边界

　　本系统建立统一地图、电气事件、任务指标、EnvPool并行运行、多智能体训练和冻结评价的多VSG电网控制Benchmark。核心地图为原39节点与IEEE118；固定原参数、验证集调优固定参数、自定义自适应反馈、Kang式PPO、Yang式SAC、MAPPO-STAB及观测/奖励消融配置均已接入。目标不含充电站和通信故障；Kundur16、恒PQ/ZIP负荷、更多单相/两相故障、详细励磁/PSS、储能能量与硬限流等扩展未纳入最终交付。

　　系统需要回答的问题包括：多VSG控制方案在相同电气场景下的效果；RL的观测和奖励建模如何影响安全恢复；方法能否从轻扰动扩展到较大电网、未训练扰动位置及故障时长。Benchmark保留论文原指标，同时增加异常时间、持续回稳、相角失步和故障通过边界，避免只凭训练回报判断控制效果。

| 内容 | 本版范围 |
|---|---|
| 对象 | 电网内多台VSG；允许SG、风场与VSG混合存在，每台可控VSG一名agent |
| 电气任务 | 负荷变化、发电出力变化、设备退出、短路、线路投切、孤岛 |
| 控制方法 | 固定参数、传统自适应控制、Kang式PPO、Yang式SAC、MAPPO及STAB建模；图MAREDQ作为后续扩展 |
| 仿真 | OpenModelica参考实现与经逐场景验证的快速后端 |
| 评价 | 响应幅值、同步、持续恢复、物理约束、故障时长边界和计算成本 |
| 当前限制 | 理想源模型的结果只支持调节与同步结论；工程短路耐受需限流、能量和保护模型 |

　　论文实验精确复现、统一环境重实现和方法适配分别记录。原模型文件、设备参数及初始状态缺失时，使用公开基准电网加明确动态假设形成适配map，不宣称复现论文原曲线。电气场景独立于reward和算法配置，同一scenario可以用于多种方法。

## 2. 交付范围与实现状态

### 2.1 保留的交付内容

　　39与118地图、电气短路和恒阻抗负荷事件、统一指标、EnvPool运行入口、固定与调优固定控制、Kang式PPO、Yang式SAC、MAPPO-STAB、训练检查点及冻结评价、场景与源码哈希、原始轨迹均已保留。已实现的33、IEEE9、简化混合39、弱网和风场保留，各自标明数值验证范围。

| 部分 | 已实现内容 |
|---|---|
| 电网地图 | 原39、IEEE118、33径向及联络线、IEEE9、简化SG/VSG混合39、2/4/8台VSG弱网、风场混合39 |
| 电气事件 | 三相接地短路及清除、恒阻抗增载/减载与脉冲、源功率变化、线路开断/恢复、源退出与孤岛、风机退出及风功率阶跃/斜坡；支持范围按地图校验 |
| 控制接口 | 每台可控VSG一名agent，调节M/D；区分可控VSG、固定SG、外部电源和GFL风机 |
| 任务与指标 | 同步恢复、额定频率恢复、存活；恢复率、失步、恢复时间、异常时间、频率误差积分、RoCoF及电压/电流诊断 |
| 基线 | 固定原参数、验证集调优固定参数、自定义自适应反馈、Kang式PPO、Yang式SAC、MAPPO-STAB及观测/奖励消融配置 |
| 运行后端 | 真实C++ EnvPool并行电网；独立OpenModelica参考用于数值核验 |
| 实验流程 | 场景划分、课程采样、训练检查点、快照与续训、验证选模、冻结测试、多种子统计、故障清除时长扫描 |
| 可复查产物 | 原始轨迹、事件实际时间、指标、检查点、源码快照、场景和二进制哈希，失败记录保留 |

　　实现和验证范围分别记录。原39冻结版本25个固定控制工况、IEEE118冻结版本54个工况通过数值核验；风场已接入运行与训练接口，并完成短时对拍，完整长时资格尚未发布。固定控制通过也不能自动证明任意学习策略的数值精度。

### 2.2 当前状态汇总

| 范围 | 当前状态 |
|---|---|
| 33径向与联络线地图 | 各25个45秒固定控制工况完成独立原生资格及EnvPool迁移核验 |
| 混合39节点与IEEE9 | 当前版本各25个固定控制工况通过；IEEE9三方法五种子任务已启动，混合39三方法五种子任务已启动 |
| 参数化弱网 | 2/4/8台VSG的登记套件已完成固定控制资格；当前4台版本重新核验通过 |
| 方法比较 | 33、9、混合39采用独立PPO、独立SAC、MAPPO-STAB；33联络线五种子METHOD比较完成，正式多方法其他地图最终统计未全部完成 |
| RL设计比较 | 33网四种MAPPO profile采用共同信息及容量合同，正式五种子任务运行中 |
| 学习策略原生反馈 | IEEE9一条45秒增载通过；50ms短路采用原生接点时钟分段和12.5μs EnvPool后通过，原100μs学习评价仍超频差门槛 |
| 测试 | 风场扩展冻结版本完整300项通过，进程正常退出；新增统一风场适配器专项检查另行记录 |
| 风场GRID39-Y8 | 2SG、8储能VSG、8GFL风机已接入统一EnvPool单环境/并行接口与轨迹评价；45秒套件尚未取得数值资格 |
| 后续范围 | 118完整套件、风场长时资格、Kundur、其他负荷模型、正式CCT与方法比较继续实施 |

### 2.3 模块状态

| 模块 | 状态 |
|---|---|
| Scenario与Task/Event schema | 已实现基础校验与哈希 |
| 频率/同步/恢复/失步指标 | 已实现；新增首次进入、再次离域、功率变化与研究安全指标 |
| 39/118短路adapter | 已实现，支持零或单点现有阻抗短路 |
| 固定参数与倍率动作 | 已实现 |
| ADAPTIVE_BENCH_SIGN_ROCOF | 自定义反馈律、物理时间滤波、统一范围与退出掩码；33/118执行及validation选择/冻结载入预检完成 |
| JSON评估CLI与原始轨迹 | 固定与冻结学习策略均已实际运行；新增源码快照与哈希 |
| 118多节点负荷/源给定 | 已实现；1秒负荷脉冲原生IDA对照通过，其他场景需逐项验证 |
| 39多节点负荷/线路事件 | 已实现；源功率与负荷事件通过部分原生核验，线路/源退出继续核验 |
| Kang PPO / Yang SAC | 独立actor基线适配已实现；真实118各32联合步训练及冻结评估完成 |
| MAPPO-STAB | 四种观测/reward消融已接入训练与冻结策略；真实118完成112步单场景及448步多场景预检 |
| Suite与固定参数调优 | 分割/去重/多场景采样已实现；实际完成4组固定参数验证选择预检及118完整48项选择 |
| 故障时长网格 | 冻结控制扫描及连续边界/非单调通过点分开记录；33网倍率1/4实际多时长扫描完成 |
| 118线路开断/恢复 | 有限串联电阻接点、保持电气状态；1秒快速后端与原生IDA比较通过 |
| 118源退出 | 永久有限电阻开断、有效机组指标/在线窗口、独立PPO/SAC及共享MAPPO训练掩码已接入；100μs快速积分通过1秒IDA对照 |
| Native118 | 独立Modelica源码与IDA参考执行；负荷/短路/线路预检通过数值比较 |
| Native FMI闭环 | 固定参数与冻结MAPPO-STAB均完成1秒仿真并通过对照；CVODE密集求解较慢，长时段/短路学习闭环按场景核验 |
| GRID33-K2 / TIE | 两名agent/三个监测源、315/318电气坐标、潮流初态及原生IDA；负荷脉冲/孤岛/三相短路及静态联络线1秒gate通过 |
| 其他新地图、混合网、图方法 | 后续阶段 |
| 正式多seed效果比较 | 33联络线五种子METHOD完成；原39/118/其他地图正式比较未完成 |

### 2.4 必要收尾与后续范围

　　以下三项已按精简交付要求完成：

1. 当前源码与默认EnvPool二进制一致，决策时钟修复及52项针对性回归通过。已知失败有记录，未验证的地图和事件不纳入默认合格清单。
2. IEEE118冻结版本54/54数值资格通过并严格消费核验；原39三种学习基线及固定参照各12个测试工况完成，原始轨迹复算通过，进程正常退出并归档。风场长时资格不阻塞核心39/118交付。
3. QUICKSTART.md、README.md和RESULTS_INDEX.md已精简，推荐命令实际运行通过，产物哈希保存；执行验证、数值资格和正式效果比较分别记录。

　　可选后续包括：Kundur16、恒PQ/ZIP、更多单相或两相故障、风场重连与向上出力余量、详细励磁/PSS、储能能量与电流限制、额外图方法、跨平台打包及性能扫描，均不再新增实施。大规模五种子排名、穷举地图/事件组合与完整学习策略原生反馈作为研究实验，不作为精简版软件交付门槛。已经启动的正式实验保留原登记和产物，不扩大预算、不增设新批次。

## 3. 数据模型与场景身份

　　Scenario由map、operating point、event序列、控制权限和评价协议组成。策略、reward及训练课程不属于电气scenario身份。所有内容经展开配置后计算哈希，测试清单发布后保持冻结。

| 配置对象 | 主要字段 |
|---|---|
| MapSpec | bus/branch/device、三相/序参数、动态模型、功率电压基准、初态来源、源码哈希、agent位置 |
| OperatingPointSpec | P/Q/V/角度、源实际出力、备用、负荷Z/PQ/ZIP类型、稳态残差、可行性状态 |
| EventSpec | event_id、类型、目标、t_on/t_off、MW/Mvar/pu/Ω、函数形状、清除方式、事件后拓扑 |
| TaskSpec | 正常域、目标频率、允许故障期安全条件、持续确认窗口、期限、物理失败与截断定义 |
| MethodSpec | 算法、actor/critic输入、参数共享、动作映射、reward、决策周期、训练参数及论文差异 |
| SuiteSpec | 训练/验证/测试清单、随机采样规则、seed、预算、后端精度及指标版本 |

　　运行期所有agent同时选取动作，再推进一个共同物理系统。功率正负采用显式角色：`load_consumption_mw`正值表示消耗，`generator_injection_mw`正值表示注入。退出设备保留固定agent槽位，通过active mask剔除动作和loss；不允许机组退出后用相同编号指代另一设备。

## 4. 地图定义

### 4.1 总表

| map_id | 设备配置及agent数 | 主要任务 | 建设状态与边界 |
|---|---|---|---|
| GRID39-A10 | 源39母线，10VSG、10agent；34线路、13变压器、19负荷 | 短路、负荷阶跃、规模基线 | 周期初态；25工况冻结资格通过 |
| GRID118-A54 | 118母线、186支路、54VSG、54agent | 大规模短路、负荷与N−1扩展 | 54/54固定控制资格通过；Z0=Z1假设 |
| GRID33-K2 | 修改IEEE33，18/33母线各10MVA储能VSG，2agent；外部电源 | 5MW增载、孤岛、三相故障 | 25工况资格通过；单相故障未接入 |
| GRID33-K2-TIE | 上述33网增加12–31联络线 | 静态拓扑泛化、孤岛 | 25工况资格通过；联络线R/X为补充假设 |
| GRID39-K5 | MATPOWER39底图，10SG、5台30MVA VSG，5agent | 300MW增载、SG/VSG混合恢复 | 25工况资格通过；SG物理容量未核验 |
| GRID39-Y8 | 2SG、8储能VSG、8GFL，8agent | 风场退出、三相短路 | 接口与短时对拍通过；45秒资格未发布 |
| GRID9-G4 | 改进IEEE9，4ES-VSG、4agent | 小图学习、负荷扰动 | 25工况资格通过；储能位置为补充假设 |
| WEAKGRID-Y2/Y4/Y8 | 弱网2/4/8台储能 | 规模与弱网灵敏度 | 各25工况资格通过；SCR为声明定义 |

### 4.2 GRID33-K2与联络线

　　以固定版本MATPOWER case33bw为拓扑和初始需求数据，在18/33母线分别增加10MVA理想电压源VSG。两台VSG初始有功各1MW、PV电压设定1pu；1母线为固定60Hz的Thevenin外源。潮流求解后固定各源内部电势幅值，需求转为匹配初态的恒阻抗。本地图为论文任务适配模型，缺失的论文源参数采用公开登记的补充设定。

| 数量 | 数值 |
|---|---:|
| 母线 | 33 |
| 原始支路 | 37 |
| 初始闭合支路 | 32 |
| 源监测槽位 | 3 |
| 可控agent | 2 |
| 电气坐标 | 315 |

　　5条原始开路联络支路使用1MΩ串联电阻，保留电感状态。源串联R为0.01Ω、L为1mH，电压基准12.66kV、网络功率基准10MVA，控制方程功率基准1GW。三相接地采用独立相扩展并声明Z0=Z1假设，未提供真实零序线路数据。VSG没有SOC、能量约束、热模型或电流限幅。控制方程为：

$$
M\dot{\Delta\omega}=\frac{P_{\mathrm{set}}-P_e}{P_b}-D\Delta\omega,\qquad M=\frac{2HS_n}{\omega_0P_b},\qquad D=\frac{S_n}{r\omega_0P_b}.
$$

　　GRID33-K2-TIE增加初始闭合的12–31联络支路，R/X分别采用2Ω，L为2/ω0 H，未加入并联电容。此阻抗为原论文缺项的明确补充设定，不宣称为原论文参数。原始37条支路保持原数据，新增支路编号38。该版本重新求解潮流与源内部电势，电气坐标增至318。

　　catalog33_sync_v1、catalog33_rated_v1和catalog33_tie_sync_v1各含8训练、5验证、12测试case。同步和额定协议保持相同电气场景，分别采用对应TaskSpec；额定清单保留默认0.05Hz阈值。负荷step/pulse、三相故障、外源退出和VSG有功给定变化按节点/幅度/时长区分电气split。孤岛case在5秒加入不同名义负荷，再于10秒退出外源，避免以相同工况更名构成训练测试泄漏。全部45秒，100μs积分，末次命令后至少30秒观察。

### 4.3 GRID39-K5简化混合网

　　该地图使用固定版本MATPOWER39电气数据，原10个源在30–39母线采用经典SG及一阶机械调速器，新增5个理想VSG在4/12/18/21/26母线。39母线、46支路、15源监测槽、5个RL动作槽，共357个三相电气坐标。原SLX追踪的GRID39-A10保持独立。本地图属于论文任务适配，不宣称复现缺失的论文SG参数。

　　SG固定内部EMF，H4秒、5%调速下垂、0.4秒调速时间常数、1pu转子速度阻尼。1000MVA为控制器基准，机械功率范围0–1500MW。没有励磁、PSS、磁链衰减或完整能力曲线。新增VSG各30MVA、初始15MW，H2秒、5%下垂等效反馈；没有电流限幅及储能状态。

　　可执行ScenarioSpec采用`map_id=GRID39-K5`、`initialization=declared_limits_prepared`，电气积分不超过100μs。该初态把36母线电压设点由1.0636pu调整至1.06pu，把37母线SG无功限制至0Mvar并由PV转为PQ求潮流。全部原声明P/Q、电压及支路rateA初态检查通过，5台VSG初始视在功率均低于30MVA。

　　`catalog_mixed39_v1`登记8训练、5验证及12测试工况，均45秒，末次事件命令后至少37秒观察。清单完成电气身份的跨split排重，原生数值资格已25/25通过；正常域采用2秒确认窗，退出源通过运行mask剔除同步判定，VSG退出也剔除策略动作与更新。具体幅度、位置与时刻见地图文档`maps/GRID39-K5.md`。

### 4.4 GRID9-G4

　　GRID9-G4采用固定版本MATPOWER case9：9母线、9支路，原3台SG在1/2/3母线，新增4台VSG在4/5/7/9母线。共有7个源监测槽、4个RL动作槽、84个三相电气坐标。论文没有充分报告储能位置和容量，该设备安排属于公开补充假设，不能用本地图曲线声称原论文数值复现。

　　新增VSG各50MVA、初始10MW，H2秒、5%下垂等效反馈，电压设点保持原未添加VSG时的潮流电压。原SG采用固定内部EMF的经典转子与一阶调速器，控制器基准500MVA、H4秒、下垂5%、调速时间常数0.4秒、速度阻尼1pu、机械功率范围0–500MW。SG物理视在容量、励磁、PSS和能力曲线未提供。初始化显式使用declared_limits_prepared，完整电气稳态残差约9.41e-12pu。

　　EnvPool采用真实kind34，SG机械状态及代数投影与39混合网共享实现，源数量及角色由地图数据决定。只控制4台VSG，全部7源参与频率、相角及功率监测；退出源保留物理槽位，通过运行mask剔除其动作和同步指标。独立多电网、局部重置和机械状态恢复已逐项核验。

　　`configs/catalog9_v1`登记8训练/5验证/12测试工况，均45秒。2秒施加事件，最后命令在7秒，随后至少38秒观察。清单完成跨split电气身份排重；正式资格和正式实验详见`maps/GRID9-G4.md`。

### 4.5 WEAKGRID-Y2/Y4/Y8

　　WEAKGRID-Y2/Y4/Y8分别具有2/4/8台VSG。论文未充分报告弱网母线与完整电气参数，本实现采用明确声明的星形网络：1母线为固定频率Thevenin外源，其余每个母线连接1台VSG及10MW、5Mvar需求。网络分别为3/5/9母线、2/4/8支路，监测3/5/9源，RL动作槽为2/4/8，电气坐标30/54/102。该模型属于弱网任务适配，设备位置和电气拓扑均作为benchmark假设公开。

　　VSG各50MVA、初始10MW，H2秒、5%下垂等效反馈；源串联电阻0.01Ω、电感1mH。外源内部电压由潮流初始化求得，角频率保持60Hz，其M/D槽不接受RL动作。该源没有机械功率调速状态，也不能改变有功机械给定。外源可以通过有限电阻接点退出，岛内VSG继续各自动态。

　　初始化字符串`scr2_xr10`表示名义SCR2、X/R10。SCR采用每台50MVA容量基准，在该VSG并网母线处计算外网Thevenin阻抗，包含该径向线路及外源串联阻抗；其他VSG不计入名义SCR，其实际电气耦合和故障贡献仍保留。按22kV折算，目标阻抗幅值为电压平方除以容量及SCR，再按X/R分解。SC值、X/R、源阻抗与完整生成表进入地图声明及哈希。

| map | 母线 | 支路 | 源监测槽 | 动作槽 | 电气坐标 |
|---|---:|---:|---:|---:|---:|
| WEAKGRID-Y2 | 3 | 2 | 3 | 2 | 30 |
| WEAKGRID-Y4 | 5 | 4 | 5 | 4 | 54 |
| WEAKGRID-Y8 | 9 | 8 | 9 | 8 | 102 |

　　每个规模在configs/catalog_weak2_v1、catalog_weak4_v1、catalog_weak8_v1各登记8训练/5验证/12测试工况。均45秒、2秒施加事件、最后命令7秒，随后至少38秒观察。训练SCR2和5，验证SCR3，测试SCR1.5和10，X/R均10；跨split电气身份排重通过。固定控制资格各25/25通过，任意学习动作、完整电气量及方法效果仍未由固定控制资格覆盖。

### 4.6 GRID39-Y8风场混合地图

　　wind39.py建立MATPOWER39派生的混合网准备模型，保留39母线和46条原支路，保留原正负物理负荷，源角色为38/39母线两台SG、30/31/32/34/33/35/36/37母线八个储能VSG与八个风场GFL端口。RL agent只对应八台储能VSG，GFL注入不成为额外动作槽。电气坐标为342维，二相及三相故障均仍受零序数据缺失边界约束。

| 角色 | 数量 | 位置 | 当前职责 |
|---|---|---|---|
| SG | 2 | 38、39 | 经典固定EMF、H=4 s、5%下垂、0.4 s调速器，后续需励磁/PSS升级 |
| 储能VSG | 8 | 30、31、32、34、33、35、36、37 | RL动作为M/D，30 MVA、15 MW、H=2 s、5%下垂 |
| 风场GFL | 8 | 与储能同母线 | 100 MVA基准GFL；当前由独立PLL、电流限幅和P/Q动态注入 |

　　原始case39运行点有31母线出力超过声明上限。准备步骤将31母线保留为PV、39母线设为平衡源，并把原声明有功裁到机组范围；电压设定点先裁到母线范围，再执行PV转PQ的无功限制准备。该处理是公开的运行点假设，不能称为原始标准IEEE39动态运行点。

　　native_wind39.py将GFL模型从理想瞬时电压坐标升级为显式同步参考框架：10 Hz PLL、0.707阻尼、5 ms电压滤波、2 ms电流状态、0.1 s有功滤波，仍保留0.1 pu低压正则化、1.2 pu电流上限和额定视在功率径向限制。风场退出语义为停止Norton电流注入并保留端口滤波电容；退出不会自动重接，也不将通信故障引入系统。

　　catalog_wind39_y8_preparation_v4登记8/5/12场景，状态为executable_unqualified，旧目录保留。统一执行入口已开放，45秒全部场景数值资格仍待完成。登记100μs步长没有覆盖此前退出/故障需要的精细步长，后续须逐工况选择并验证步长，再进入正式冻结比较。风场退出后重连、风功率变化和其他混合地图仍属于待实施范围。

### 4.7 原39与IEEE118

　　GRID39-A10来自原始SLX与MATPOWER39的独立适配路径。operating39.py在原Modelica导出的282维电气状态上求周期运行点，使用同一34线路、13变压器、19负荷和10台VSG网络，核验原Modelica源码、mask0矩阵及导出manifest摘要。求解变量包括9个独立源相角和一个共同角频率偏移，逐机满足原控制器的功率与阻尼平衡。实际运行点为60.09805735768444Hz，最大控制功率平衡残差0.0001734W，电气方程相对残差1.91e-13。该初态未满足既有60Hz±0.05Hz额定频率域，能够用于同步任务的候选初态。

　　IEEE118模型采用118母线、186支路、54VSG、54agent，1350个复数表示电气坐标，潮流初始化，Z0=Z1假设。118为全VSG动态假设，同步调相机母线也纳入VSG模型；设备额定信息不足时电压/电流只作为研究诊断，不赋予工程安全含义。118-v3目录为正式train/validation/test清单，分别为21/12/21，统一45秒，10秒投入，脉冲15秒撤回，末次解除后至少30秒观察。

## 5. 电气事件目录

### 5.1 原文参考case

| event_id | map与目标 | 幅度/类型 | 投入时间 | 持续/清除 | 缺项 |
|---|---|---|---|---|---|
| K33_LOAD11 | GRID33-K2 bus11 | +5MW负荷 | 原文9s | step，撤回未报 | Q、动态负荷模型 |
| K33_LOAD28 | GRID33-K2 bus28 | +5MW负荷 | 原文9s | 同上 | 与LOAD11独立，不能同时+10MW |
| K39_LOAD2 | GRID39-K5 bus2 | +300MW负荷 | 原文2s | step，撤回未报 | Q、动态负荷模型 |
| Y16_SHED14 | KUNDUR16-Y4 bus14 | −248MW负荷 | 正文未报，图约0.2s | 撤回未报 | 图6s结束不等于事件结束 |
| Y16_LOAD15 | KUNDUR16-Y4 bus15 | +188MW负荷 | 同上 | 撤回未报 | 与减载case独立 |
| K33_SLG11 | GRID33-K2 bus11 | 单相接地 | 正文未报，图约9s | 0.1s | 相别、Rf/Rg、是否切线 |
| K33_ISLAND | GRID33-K2外源连接 | 外源断开 | 原文9s | 未报告重连 | 断前MW/Q、源模型；无AGC |
| Y39_W2TRIP | GRID39-Y8 W2 bus31 | 风场退出 | 正文未报，图约0.2s | 未报告恢复 | 初始出力、故障类型和阻抗 |
| Y39_3PH3 | GRID39-Y8 bus3 | 三相短路 | 原文0.2s | 100ms后跳开3–4线路 | 接地与否、Rf及故障支路撤销语义 |
| G9_LOAD | GRID9-G4 | 增载 | 原文9s | 未报告撤回 | 位置及MW未报 |
| LOCAL39_LOAD8 | GRID39-A10 bus8 | 522MW的5/10/20%：26.1/52.2/104.4MW | 仓库1s | 电阻支路持续投入 | 名义功率随V²变化；历史参数结果不可沿用 |
| LOCAL39_FAULT31 | GRID39-A10 bus31 | 三相接地 | 10s | 持续时间可配置；逐相过零开断 | Rf=.001Ω，Rg=.01Ω，100μs开断检测 |
| LOCAL118_FAULT69 | GRID118-A54 bus69 | 三相接地 | 10s | 同类时长扫描 | Z0=Z1假设；出力约514MW的源母线 |

　　“原文step、撤回未报”的参考实现建议保持至评估结束，并标记为补充假设。图读数与正文数值分别保存。无法给定负荷位置/幅度、故障清除语义的case不进入精确复现榜单；其适配版本可以进入统一bench。

### 5.2 统一扩展case

　　统一协议建议从已验证稳态运行点启动，10s投入事件。永久事件运行到40s；有限事件在最后一次实际解除后再运行30s。该设置为bench设计，不是论文原设置。当前各catalog已按45秒、2秒或10秒投入、末次解除后30秒以上观察落地。

| family | 幅度与位置建议 | 时间安排 | 实现与适用条件 |
|---|---|---|---|
| LOAD_STEP_LOCAL | 有负荷节点P0的−20/−10/−5/+5/+10/+20% | 10s投入、保持到40s | 减载P≥0；P0=0不采用本地比例 |
| LOAD_STEP_PAPER | 33网11/28各+5MW；39网2+300MW；16网14−248/15+188MW | 原文时间case与统一10s case独立 | 原文幅度不保证补充模型可行，先校验潮流与备用 |
| LOAD_STEP_SCALE | 33网+2.5/5/7.5MW；混合39网+150/300/450MW | 10s持续 | 每个map单独筛查，记录扰动/总负荷/可控容量比例 |
| LOAD_PULSE | 采用有效阶跃幅度 | 10s投入，11/15/20s撤回：1/5/10s脉冲 | 撤回为第二次瞬态；增载与减载分别建case |
| LOAD_RAMP | 采用有效ΔP，保持终值 | 10s开始，1/5/10s达到终值 | 记录MW/s；另测5s恢复斜坡 |
| LOAD_REPEAT | 首次+10%本地P0，第二次再+10%或撤回首次 | 10/20s分别发生 | 两事件类型分开；从末事件后再观察30s |
| LOAD_MULTI | 两节点各+5%本地负荷，或一增一减 | 同时10s或相隔5s | 功率转移case按绝对MW相消，不能用不同节点同百分比假定净零 |
| Q_STEP | ΔQ为节点明确额定MVA的±5/10/20%，P不变 | 10s持续或5s脉冲 | 电压/Q控制能力明确后发布；纯有功VSG列为限制测试 |
| WIND_STEP | 实际初始出力减少10/25/50%，另测+10% | 10s持续或5s脉冲 | 注入命令变更，不开断设备；增加不超可用风功率 |
| WIND_RAMP | 初始出力降低25% | 10s开始，1/5/10s完成 | 注入斜坡与物理机组退出分开 |
| UNIT_TRIP | 风场/SG/VSG各退出一台，损失其实际运行MW | 10s断开、保持 | 备用可行性、剩余GFM、active mask |
| UNIT_RECONNECT | 已退出源重新接入 | 独立case20s申请恢复 | 需同步检定及有功爬坡，未验收前不进入首版 |
| LINE_TRIP | 39网3–4线路或筛选的非桥接N−1线路 | 10s断开、保持 | 连通性、保护和故障后潮流检查 |
| LINE_RESTORE | 上述线路退出后恢复 | 10s断开15s恢复 | 两次瞬态与同步条件明确 |
| TIE_VARIANT | 33网12–31联络线预先闭合 | 回合开始前求新初态 | 原文拓扑泛化；阻抗缺项需补充 |
| TIE_CLOSE | 33网12–31运行中合闸 | 建议10s | bench扩展；使用真实R/L/C，不能零阻抗短接 |
| ISLAND | 外源断开；断前输入为岛内负荷0/5/10/20% | 10s断开、保持 | 0为计划岛化，其他为非计划；备用不足单列 |

　　随机运行点按每节点负荷0.9–1.1倍进行Kang式训练时，重新解潮流及动态初态，不能只改负荷而保留错误相角。第一批固定运行点先通过验证，再扩展随机初态。不可行点进入invalid清单，不作为策略失败。

### 5.3 短路事件与边界扫描

| 字段 | 首版与扩展取值 |
|---|---|
| fault_type | 首版三相接地；扩展单相A/B/C接地、AB/BC/CA短接；接地故障需零序数据或显式假设 |
| location | 39源31、118源69；论文参考33网11与39网3；扩展发电/负荷/联络节点 |
| resistance | 首版沿用Rf=.001Ω、Rg=.01Ω；扩展以本电压侧Zbase归一化，不跨map复用Ω判定同强度 |
| duration | 50/100/150/200ms固定场景；0–2s按50ms粗扫，全通过可扩到3s；边界10ms、再1ms精扫 |
| clear_keep | 撤销短路支路，保留原线路 |
| clear_line_trip | 撤销短路并永久切线；Yang参考3–4；与clear_keep分开 |
| clear_unit_trip | 撤销短路并切出故障源，另记录损失MW |
| breaker_semantics | 命令时刻与各相实际开断分开；当前各相过零、100μs检测 |
| phase_at_on | 首版固定；扩展0/90/180/270°投入相位，检查最坏值 |
| reclose | 解除1/5s后线路重合闸，后续独立扩展；保护和同步条件明确 |

　　故障清除时间取所有相关触点实际完成开断的时刻。短路100ms后线路跳闸不自动说明短路支路已移除，event程序应明确二者。记录命令故障时长和实际时长；未来切除时刻及剩余故障时长不进入actor观测。

　　同一冻结策略逐点扫描，不允许每个时长挑选不同checkpoint拼接边界。控制通过情况可能非单调，因此保存完整pass/fail向量，从零起连续通过的最后一点、最大孤立通过点和相邻失败区间分别报告。若扫描上限通过，仅给稳定时长下界，不能把它命名为精确CCT。

## 6. 指标规范

### 6.1 测量和窗口

　　SignalSchema包括源内部频率、母线频率估计、未折返相角、P/Q、RMS电压、瞬时与RMS电流、实际控制参数和设备状态。源内部频率与PLL母线频率分别标注；低压时频率估计器有效性也保存。全机与仅agent指标分别发布，混合网不能只观察VSG而忽略SG失稳。

　　事件前2s为基线窗。阶跃/永久拓扑变化以投入为评价起点；短路恢复从实际清除开始计时，并另报投入到结束的全事件指标。多事件逐事件记录，并报告整回合累计。跨方法使用同一窗口、采样及导数滤波。主要指标同时保存总量和按设备数归一化量。

### 6.2 频率与同步

| 指标 | 定义和单位 |
|---|---|
| nadir/zenith | 每机与全机最坏频率谷值/峰值，Hz；系统平均曲线另给 |
| max_frequency_error | 全窗口最大单机额定偏差，Hz |
| max_rocof | 固定20ms/100ms差分窗分别计算最坏频率变化率，Hz/s；原始导数仅附加 |
| frequency_IAE/ISE | 额定偏差绝对/平方时间积分，Hz·s及Hz²·s；报告每机均值 |
| max_frequency_spread | 每时刻最大频率减最小频率的全窗最大值，Hz |
| synchronization_ISE | 相对算术平均频率的平方积分；总量与每机均值 |
| pairwise_ISE | 全部双向机对频差平方积分；总量与每机对均值 |
| steady_offset | 最后2s频率均值相对目标；每机和系统平均分别保存 |

$$
E_{\mathrm{sync}}=\int_{t_a}^{t_b}\sum_i(f_i(t)-\bar f(t))^2dt,\qquad \bar f(t)=\frac1N\sum_i f_i(t).
$$

$$
R_{\mathrm{pair}}=\int_{t_a}^{t_b}\sum_i\sum_j(f_i(t)-f_j(t))^2dt=2N E_{\mathrm{sync}}.
$$

　　Yang的原测试累计没有乘0.2s，按原式另存paper_score，不能与时间积分混用。机间同步指标不惩罚共同频偏，额定误差与同步指标同时报告。系统容量加权频率使用固定容量权重；不使用由RL调整的惯量动态权重作为唯一评价指标。

### 6.3 功率、动作与物理约束

| 指标 | 定义和限制 |
|---|---|
| power_oscillation | 固定窗口内P峰峰值与相对明确稳态基线的RMS，MW；阶跃本身不算全部振荡 |
| power_total_variation | 固定采样间隔下P变化绝对值累计，MW；采样配置冻结 |
| response_energy | 响应功率绝对积分，MWh；不解释为电池寿命 |
| action_variation | 参数相对基线归一化变化总量、爬坡、饱和时间；H/J/M不能未经转换比数值 |
| voltage | 各节点RMS最低/最高pu、越限时间；不对称场景另存负序/不平衡度 |
| current | 源/支路峰值与RMS、额定倍数、越限时长 |
| capability | 功率备用与上下限越界；能量/SOC只在有状态模型的map报告 |
| compute | 物理仿真秒/墙钟秒、推理延迟、训练GPU/CPU时长与峰值内存 |

　　安全阈值来自设备额定或明确研究任务配置，测试前冻结。Kang reward的频差分段不是安全标准。缺少额定/保护信息的理想源map只报告电流数值和研究阈值，不声称工程安全认证。故障期间允许的低压区间和故障后恢复阈值按任务分别配置，不能让全部短路case因电压瞬降立即终止。

### 6.4 正常域、恢复与失败

　　Task有三种：额定频率恢复、一次调频下同步平衡、故障后同步存活/恢复。孤岛无AGC时使用同一模型预先求得的下垂平衡频率，或仅要求同步与振荡衰减并独立评价额定偏差；不能从每条方法轨迹拟合自身目标频率。

　　严格同步恢复候选阈值沿用仓库：2s窗最大机间频差<0.01Hz，各机频率峰峰值<0.01Hz，机对相角变化<0.5°。额定恢复另评估0.01/0.05/0.1Hz容差敏感性。这些是研究判据，第一版验收后冻结，不代表电网行业标准。

$$
T_{\mathrm{abnormal}}=\int_{t_a}^{t_b}\mathbf1\{x(t)\notin\mathcal N\}dt.
$$

| 指标/标签 | 判定 |
|---|---|
| first_entry | 首次进入正常域的时间；不替代持续恢复 |
| settled_time | 最后进入正常域并保持到结束；至少具备2s确认窗 |
| abnormal_time | 正常域之外累计时长，另给频率/同步/振荡分量 |
| relapse | 满足确认窗后再次退出正常域，固定滞回和最短持续规则 |
| survived | 有限期限内无规定失步；可以同时recovered=false |
| recovered | 事件已解除或永久事件可行平衡已达到，末段持续正常且满足已配置安全条件 |
| pole_slip | 未折返机对相角相对固定初始参考累积达到一整周；记录首次时刻 |
| safety_failure | 规定设备越界及保护触发，保存具体原因 |
| timeout_unsettled | 有限任务到期未持续回稳；不能算成功 |
| invalid | 求解/初始化失败、非有限状态、事件程序错误；独立排查与报告 |

　　失败case不能删除后只平均成功恢复时间。报告成功率、成功条件下的时间分布，以及失败按期限截尾的受限平均时间并注明统计口径。电气孤岛出现后按预期分岛同步还是全网同步，由TaskSpec明确；预期分岛成功不使用跨岛相角滑移作为失败。

## 7. Baseline与训练协议

### 7.1 非学习控制

| baseline_id | 定义 | 验收条件 |
|---|---|---|
| FIXED_ORIGINAL | 每张map原始有效逐机参数 | 零动作复现基础物理轨迹，保留逐机差异 |
| FIXED_TUNED | 训练/验证集上搜索固定参数；测试冻结 | 搜索预算/范围公开，不按测试时长挑选参数 |
| ADAPTIVE_PUBLISHED | Yang引用的传统自适应律等有出处控制公式 | 取得明确方程和权重后实现；缺公式时不以“传统自适应”含混命名 |
| ADAPTIVE_BENCH | 自行定义的惯量/阻尼或下垂反馈律 | 独立命名，声明方程、滤波、限幅和调参范围 |

　　固定高阻尼已有测试可以作为候选，但不能只选择较弱原始参数作为唯一非学习对照。传统律未取得完整原文时属于后续工作，不能借名称替代公式。

### 7.2 Kang式PPO

　　每VSG观测为本机f、RoCoF和时间，输出绝对H/D，原文范围H=[0.2,10]、D=[1,150]，0.1s决策；actor结构3-256-256-256-2，学习率3e−4，PPO clip=0.2。频差权重在0.1/0.2/0.3Hz处分段100/1000/1500/2000，RoCoF权重5，各机成本求和广播。

$$
r_t=-\sum_i\left[\alpha_i(f_i-f_{\mathrm{ref}})^2+5\,\dot f_i^2\right].
$$

　　原文未充分明确actor参数共享、critic输入及PPO训练细节。首版采用每机独立actor、局部value网络、共享team reward，命名KANG_PPO_REIMPL；共享actor作为单独消融，critic架构补充是假设。在统一仓库动作范围上运行时命名KANG_PPO_ADAPTED；保留论文动作范围的版本只能在完成方程单位转换且范围有效的map上运行。输出绝对参数与当前指数倍率动作分开实现。原文4s训练与0.9–1.1倍初始负荷可以设为reference profile；统一40s任务另建bench profile。

### 7.3 Yang式独立SAC

　　每机独立actor、critic和经验池；输入本机支持功率、频差、RoCoF和邻机频差/RoCoF；H/下垂D为基线偏移。四储能例ΔH=[−100,300]、ΔD=[−200,600]，reward权重100/1/1，0.2s决策、10s回合；actor/critic四层、每层128单元。

　　频率reward使用本站和可见邻站的局部平均。参数cost使用平均参数调整平方，不能换为本机平方而仍称原reward。当前固定邻机拓扑并取理想新鲜信息；平均参数由训练环境提供，原文允许运营方提供此量，因此首版不依赖通信估计器。mean parameter只用于reward的情形不得未经声明新增actor全局信息。

　　Yang公开偏移边界需要转换并结合各机基线保证物理有效性。原始接口命名YANG_SAC_REIMPL，统一动作接口命名YANG_SAC_ADAPTED。独立SAC的local reward张量与MAPPO单个team reward分开，统一runner不能把全部agent reward自动求和。参考测试累计与局部训练reward也分别实现。

### 7.4 MAPPO与STAB

　　保留当前共享actor、集中critic作为算法实现，观测和reward改为插件。当前历史纯生存reward不能自动命名为STAB。正式STAB配置需要包含动作前已知扰动上下文、窗口偏差与变化，以及异常时间基础cost和potential差。

$$
r_t^{\mathrm{STAB}}=-\mathbf1\{x_t\notin\mathcal N\}\,\Delta t+\gamma\Phi(z_{t+1})-\Phi(z_t).
$$

　　使用有界potential；z包括实现所需任务历史，terminal potential、时间截断bootstrap与gamma定义一致。该式为以秒计的bench写法；与论文逐步cost的尺度差异记录。gamma<1优化折扣异常时间，不宣称精确最小化未折扣时间。正常域、偏差归一化、窗口长度及尺度需与STAB论文逐项对照后冻结。

　　观测只提供决策前因果可得上下文，例如故障已发生/实际状态、已测负荷/发电变化。未来清除时刻、预定下一扰动、测试scenario答案禁止进入actor。特权真实事件上下文与可测估计上下文分开命名；若其他方法没有该信息，完整方法比较说明信息差异，观测消融用相同可用信息集合。

### 7.5 图GATv2-MAREDQ

　　只在主要baseline稳定后建设。保留物理图、局部/邻机特征和多critic；原文500回合、50步、batch256、学习率3e−4。图层/头、集成M、更新比、抽样数量、动作范围、reward权重、决策周期等缺项全部独立列出，命名GRAPH_MAREDQ_ADAPTED。当前固定可见图信息，不评价通信鲁棒性。必要对照是相同信息条件下MLP-MAREDQ、GATv2单critic及GATv2-MAREDQ。物理拓扑变化可以作为电气scenario；图输入何时更新与哪些状态可用由ObservationSpec定义。

### 7.6 两条比较轨道

| 轨道 | 保持一致 | 可以保留的方法差异 | 结论范围 |
|---|---|---|---|
| METHOD | map、event、测试列表、物理约束、总调参资源与评价 | 原观测、reward、算法；动作/周期差异明确报告 | 完整方法在共同任务上的性能 |
| MODELING | 算法、信息可用集合、动作/周期、网络容量、训练集与预算 | 观测组织、reward、任务历史表达 | 建模组件的效果 |

　　MODELING首版采用MAPPO四组：原观测+tracking reward、STAB观测+tracking reward、原观测+STAB reward、STAB观测+STAB reward。tracking采用明确登记的Kang或Yang目标，二者分开命名；只给tracking加potential的对照可附加，用于区分基础目标与辅助shaping。所有方法共用安全条件和评价正常域。

　　原始方法控制周期0.1/0.2s、当前0.01s差异需要两套报告：原生周期METHOD，以及统一周期MODELING。预算同时记录联合物理步、agent transition、模拟秒、梯度更新数和墙钟资源。不能把相同episode数或10ms与200ms下相同step数视为相同交互量。

　　训练、验证、测试按scenario清单划分，未训练位置、幅度、拓扑和故障时长设为独立泛化组，不重复使用同一随机样本。随机seed本身不保证工况独立，按运行点与事件参数去重。验证选checkpoint，测试不选模型；测试性能下降不触发针对测试点续训。课程是训练配置，各方法使用共同课程，另设无课程消融。

### 7.7 自定义自适应反馈基线

　　ADAPTIVE_BENCH_SIGN_ROCOF是自行定义的benchmark反馈律。它补充固定参数与学习方法的比较，尚未宣称复现Yang引用的传统控制方法。每个agent只使用本机当前频率、上一决策时刻频率、当前有效设备状态；外源监测槽位不作为可控agent，未来扰动时间不进入反馈。定义本机频差和后向差分RoCoF：

$$
e_{i,k}=f_{i,k}-60,\qquad v_{i,k}=\frac{f_{i,k}-f_{i,k-1}}{t_k-t_{k-1}}.
$$

　　在频差超过0.005Hz且RoCoF超过0.01Hz/s时，目标惯量倍率根据频差与导数乘积选择。离开额定频率时增大惯量，向额定频率运动时降低惯量；死区内恢复基础倍率：

$$
a^M_{i,k}=\begin{cases}4,& |e_{i,k}|>0.005,\ |v_{i,k}|>0.01,\ e_{i,k}v_{i,k}>0,\\0.25,& |e_{i,k}|>0.005,\ |v_{i,k}|>0.01,\ e_{i,k}v_{i,k}<0,\\1,&\text{其他}.\end{cases}
$$

　　目标阻尼倍率随频差绝对值增大，默认尺度0.1Hz：

$$
a^D_{i,k}=1+3\min\left(\frac{|e_{i,k}|}{0.1},1\right).
$$

　　倍率使用物理时间的一阶滤波，默认时间常数0.05秒，初始倍率为1。该滤波作用于目标倍率，与学习方法的指数动作滤波有区别，实验记录说明这项差异：

$$
b^{M,D}_{i,k}=b^{M,D}_{i,k-1}+\left(1-e^{-\Delta t_k/\tau}\right)\left(a^{M,D}_{i,k}-b^{M,D}_{i,k-1}\right).
$$

$$
M_{i,k}=M_{i,0}b^M_{i,k},\qquad D_{i,k}=D_{i,0}b^D_{i,k}.
$$

　　惯量与阻尼倍率保持在统一0.25–4动作区间内，默认阻尼目标区间为1–4。退出agent参数回到baseline，不继续通过失活测量更新。第一个决策时刻没有前一测量，采用baseline；每个新回合重新创建反馈状态。原始轨迹保存实际M/D参数，method_manifest保存方程版本、阈值、范围和信息来源。tune_adaptive只接受validation suite，候选配置和所有验证结果保留。有无效场景的候选退出选择，候选按回稳率、存活率、异常时间及频率ISE排序；测试清单不参与调参。

### 7.8 训练课程

　　课程是训练场景采样配置，独立于算法、观测和奖励。TrainingCurriculum只接受train suite，每阶段列出累计联合步数门槛和可选scenario_ids。阶段由0步开始，门槛严格递增，末阶段覆盖完整训练清单。外部身份、验证/测试清单及不完整末阶段会被拒绝。

```json
{
  "suite_id": "example_training",
  "split": "train",
  "scenarios": [],
  "curriculum": [
    {"start_joint_step": 0, "scenario_ids": ["easy"]},
    {"start_joint_step": 50000, "scenario_ids": ["easy", "hard"]}
  ]
}
```

　　上述格式只说明字段，空scenarios不可执行。实际配置见`configs/118_curriculum_v1.json`，包含21个训练场景，阶段集合数为4/12/21，门槛0/50000/150000联合步。首阶段为名义不超过10MW的单节点负荷case，中间阶段增加给定变化、多节点负荷及50ms故障，末阶段加入线路/源退出和更多故障时长。难度顺序由事件类型和幅度启发式指定，尚未验证性能收益。

　　阶段切换发生在下次回合重置时，正在运行的电气事件不被修改。每个回合在该阶段集合内均匀采样。report保存实际采样scenario、累计联合步和阶段索引。阶段门槛达成时若回合尚未结束，当前回合继续执行。actor观测不加入未来事件安排或剩余课程时长。Kang PPO、Yang SAC及MAPPO四profile共用ScenarioSampler接口，可接受同一课程文件。无课程对照使用同一train清单、不含curriculum字段，按整个集合均匀采样。不同方法的回合数可能因失败终止不同而不同，应同时报告联合步预算、agent步数、实际回合及采样历史。SAC检查点保存采样器随机状态、当前阶段进度与完整采样历史，课程进入训练源哈希。

### 7.9 多seed训练与冻结测试

　　experiment入口将共同训练源、验证清单、测试清单、训练seed、候选累计联合步数和各算法配置写入experiment.json。训练源可以是普通train suite或共同课程。按电气身份检查三个split互斥，限定同地图、任务和决策周期。正式计划要求至少5个不同训练seed，所有场景在末次事件命令后至少保留30秒观察；实际触点清除后的观察时长仍需独立核查。

　　每个方法和seed采用累计训练。后续候选从上一检查点完整续训，中间段保留未满rollout，最终段更新剩余数据。SAC保存经验池及各优化器，按每机经验池容量决定更新；随机动作阶段为最初batch个联合步，首次可能更新发生在第batch步。PPO/SAC/MAPPO的算法默认值在执行前展开登记，实际训练报告及检查点保存最终配置。预算同时记录累计联合步、模拟秒、有效agent步、名义agent槽、累计训练墙钟和更新报告条目数；更新报告条目数不能当作优化器梯度步数。峰值内存尚未测量。

　　各候选只在validation清单运行。排序依次使用恢复率、存活率、异常时间和频率ISE，完全同分时选择较早检查点。存在invalid或缺失场景的候选不参与选择；真实物理失败保留为有效失败。所有候选都无效时，selection.json保存空选择及候选诊断，该seed不执行学习策略测试。测试成绩不会改变已选检查点或触发续训。

　　选定检查点的SHA写入selection.json，并在测试前核对。所有测试case使用同一份冻结检查点。统计汇总重新读取原始轨迹，核查共同任务、动态实现及检查点身份，再计算每个seed在固定测试清单上的指标。主表包含每方法的seed均值、样本标准差和seed bootstrap区间；方法差值按共同seed配对，固定控制参考保持确定性。固定测试清单内的场景变化不计入训练seed重复数。

　　存在无效或未执行seed时，汇总展示请求seed、完整seed、诊断和有效部分描述统计，primary_inference_eligible为false。正式比较的描述统计也只适用于登记的快速后端，numerical_qualification_complete保持false；原生精度gate另行验收。执行预检不形成正式效果结论。

　　流程使用排他文件锁，防止同一实验目录同时执行。ledger.json记录每个已完成阶段的全部文件哈希。恢复运行核对计划、实现和产物，复用已完成阶段；改动或缺失文件会被拒绝。取得排他锁后，未入ledger的中断阶段归档至interrupted目录，再按登记配置重试，原始诊断不被覆盖。

| 计划 | 轨道 | 方法 | seed数 | 累计候选步数 | 执行状态 |
|---|---|---|---|---|---|
| 33_multiseed_execution_v1 | METHOD | Kang PPO、Yang SAC、MAPPO-STAB | 2 | 4、8 | 执行预检完成 |
| 33_sync_method_registered_v1 | METHOD | Kang PPO、Yang SAC、MAPPO-STAB及固定控制 | 5 | 4096、16384、65536 | 已展开，未训练 |
| 33_sync_modeling_common_registered_v2 | MODELING | MAPPO四种观测/reward配置及固定控制 | 5 | 4096、16384、65536 | 已展开，未训练 |

　　正式计划的最后预算为每方法每seed65536联合步，即655.36秒模拟交互。正式训练之前还需完成全场景数值资格；已有正式33联络线实验完成了五种子METHOD统计。

### 7.10 MODELING容量与信息合同

　　METHOD轨道保留各方法的观测、奖励和算法差异。MODELING轨道使用common_causal模式，四个MAPPO profile保持同一actor/critic尺寸、隐藏层、参数数量、算法配置、训练场景和预算。同一seed的初始参数也一致。区别限定为奖励以及最后两个摘要槽位：STAB观测填入d与delta_d，基础观测填入零。

　　共同输入包含每个监测源的频率、相对相角和当时的运行掩码，以及当前运行掩码和设备/命令上下文。历史采样仅取已经发生的决策时刻，并提供有效样本标记和相对时间。初期不足窗口的部分左侧补零，通过有效标记区分真实稳态样本与填充样本。当前工况上下文对四组相同，不包含未来事件时间、故障清除计划或测试清单信息。

　　正常域的确认窗长度记为T_c，偏差RMS窗长度记为T_d，决策间隔记为Δt。计算当前d需要确认窗和偏差窗的历史，delta_d还需要前一个决策时刻的d。共同历史覆盖：

$$
H = T_c + T_d + \Delta t.
$$

　　每个历史时刻保留当时的运行掩码。已退出机组此前造成的偏差可以仍位于RMS窗内；仅提供当前掩码无法重建该值。测试覆盖机组退出及窗口淘汰，并从共同历史重建d和delta_d，与在线监控结果逐项一致。源的相角减去同一参考源相角，保留未取模的相对角度，不丢失相角变化信息。

　　actor与critic都获得相同的共同历史补充字段，actor仍保留本机物理特征和身份字段，critic保留全源当前物理特征。共同信息模式给予actor理想可见的全源历史，因此其结论范围为该共同信息合同下的建模比较。它不对应论文原来的局部或邻机可见条件；该类方法比较继续使用METHOD及legacy模式。

　　实验结束后的modeling_audit读取真实checkpoint tensor，核对实际参数形状/数量、登记容量、初始参数哈希、actor/critic输入维度、共同信息配置、算法配置、训练源和seed。四组不一致时拒绝汇总为合格的MODELING实验。计划解析阶段也拒绝legacy信息模式。

| 配置 | actor维度 | critic维度 | 隐藏宽度 | 参数数量 | 验证范围 |
|---|---|---|---|---|---|
| 33共同历史执行预检 | 89 | 107 | 8 | 1757 | 四profile各2seed、4/8步候选及冻结测试 |
| 33同步正式登记 | 2476 | 2494 | 128 | 669829 | 配置构造通过，正式训练未执行 |

　　正式配置的223个历史槽覆盖2秒确认窗、0.2秒偏差窗及0.01秒决策间隔，并包含容量余量。共同历史使网络容量大于legacy配置；两个轨道的成绩不能合并为同一种信息条件下的比较。真实预检产物为outputs/vsg_bench/33_modeling_common_execution_v2，四组初始参数哈希一致，检查点容量与实际tensor一致，冻结测试和阶段恢复均完成。

### 7.11 配对评估

　　compare_runs读取各方法的run_suite目录，按电气scenario身份配对，再从原始轨迹使用当前metrics重新评分。各方法要求相同split、事件、TaskSpec阈值、期限和决策周期；积分精度可以不同，但完整记录。更换场景标签不影响配对。每个方法在所有case保持相同controller、checkpoint和backend身份。

```bash
.venv-marl/bin/python -m vsg_bench.compare_runs --run fixed=outputs/vsg_bench/fixed_test --run learned=outputs/vsg_bench/learned_test --reference fixed --output outputs/vsg_bench/paired_test_report
```

　　report.json包含逐case原始产物路径、轨迹/结果/provenance哈希、重新评分指标、方法汇总及配对差值；cases.csv和cases.json包含成功、失步、超时、安全失败和无效行。comparison_qualified只表示配对完整且这些契约匹配，未代替原生数值gate、可用信息与训练预算审计。受限恢复时间对成功case采用持续回稳时间，对未回稳case采用请求期限减指标开始时刻；失步导致轨迹提前结束时，采用完整请求期限，不用较短仿真长度使失败方法获得优势。异常时间和频率ISE保留实际观测区间，单独标明停止时刻。无效仿真不归为正常物理失步。当前工具为每方法一份冻结运行目录；置信区间采用scenario重采样，表示当前固定清单中场景差异，未表示训练seed不确定性。正式多seed训练比较仍需要seed层聚合。

### 7.12 故障时长网格

　　当前扫描默认EnvPool，electrical-backend与envpool-threads可显式配置。各时长保存独立轨迹、触点及后端信息，numerical_qualification_complete默认为false。compare_frontiers比较同一模板、同一冻结控制器和同一网格的粗细步长扫描。fine步长要求更小；检查点摘要和控制配置不同在输出前拒绝。通过标签改变时记录precision_sensitive，粗细边界同时保留。比较失败或时间覆盖不足保留原因。粗细一致不构成独立原生资格，exact_CCT_claim保持false。

```bash
.venv-marl/bin/python -m vsg_bench.compare_frontiers EXISTING_COARSE_SCAN EXISTING_FINE_SCAN --output NEW_COMPARISON_DIRECTORY
.venv-marl/bin/python -m vsg_bench.frontier vsg_bench/configs/probes/33_survival_frontier35s_v1.json --durations 0 .025 .05 .075 .1 --output outputs/vsg_bench/frontier_fixed_example
.venv-marl/bin/python -m vsg_bench.frontier vsg_bench/configs/probes/33_survival_frontier35s_v1.json --durations 0 .025 .05 .075 .1 --m-factor 4 --d-factor 4 --output outputs/vsg_bench/frontier_high_example
```

　　控制器可由固定倍率、--adaptive-bench、--selected-control或--checkpoint指定，互斥条件明确。每个故障时长保存原始轨迹、参数、源码快照、事件日志和指标，扫描不进行学习或针对该时长调参。存活任务的通过条件包括无失步、运行到请求期限、安全条件通过以及实际故障触点已全部开断；恢复任务采用正常域持续回稳条件。故障时长网格包括零时长，递增且唯一。连续通过边界表示从零case开始直到首个失败前的最后通过网格点；最大已测试通过时长允许包含后续孤立通过点。网格不能证明精确CCT。最后网格点通过时只报告测试范围内下界。非单调通过结果完整保留。无效仿真不作为物理失败；遇到invalid仍继续其他时长，整组boundary_kind标为unqualified_invalid_cases。

　　0.2秒IEEE9真实预检使用验证选定Kang65536检查点，0/20/40ms分别以100μs与12.5μs重新闭环，三项精度gate通过。grid9_fault7_survival_frontier45_v1登记2秒投入故障，扫描0/50/100/200/400/800/1200ms，统一45秒、12.5μs积分，固定原参数与验证选定Kang65536各自冻结运行，7个网格点全部存活通过，到1.2秒未找到失败点。当前只报告测试范围内下界，未给出有限精确CCT。33网倍率1扫描0/25/50ms存活、75/100ms失步，边界区间50–75ms；倍率4的0/25/50/75/100ms全部存活，当前下界100ms。两组无invalid，保留共同电气模板、35秒期限及25μs积分；未设置额外安全包络，不给精确CCT或验证调优控制器声明。

## 8. EnvPool 实现与运行后端

### 8.1 构建与评价入口

　　vsg_bench/envpool_native保存独立扩展源码。CMake使用原实验室vendor依赖作为只读输入；扩展及构建日志存放outputs/vsg_bench/envpool_build。EnvPoolElectricalBackend每个槽位拥有完整电网。118节点模型含54个VSG、1350个复数表示电气坐标；33/33-TIE模型含2个受控VSG及1个固定频率外部电网、315/318个电气坐标。EnvPool工作线程承担控制器、电气SDIRK子步、SuperLU求解、故障接点和失步监控。联合动作是每台VSG的物理M/D参数。奖励、历史观测、算法和任务评分由现有benchmark模块计算。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.envpool_build
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.evaluate PATH_TO_SCENARIO.json \
  --electrical-backend envpool --envpool-threads 2 --output NEW_OUTPUT_DIR
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-marl/bin/python -m pytest vsg_bench/tests/test_envpool_backend.py -q
```

　　build_manifest.json记录扩展SHA-256与独立原生源码摘要。加载时核对当前源码、扩展文件名和二进制摘要；源码或二进制改变时需要重新构建。模型数组从当前Circuit离线导出，以内容SHA-256命名。运行期不调用Python电气子步。runtime_manifest.json记录模型、扩展和原生源码摘要，以及线程数和支持范围。不支持的地图、事件和阻抗在准备阶段抛出UnsupportedScenario，没有隐式Python仿真回退。

| 维度 | 当前支持 | 后续工作 |
|---|---|---|
| 地图 | GRID118-A54、GRID33-K2、GRID33-K2-TIE、GRID39-K5、GRID9-G4、弱网、风场 | 全部地图完整事件 |
| 事件 | 无故障或一处三相接地故障，可组合增载、功率指令、线路退出及电源退出 | 两处独立故障及其他事件模板 |
| 故障参数 | 相电阻0.001Ω、接地电阻0.01Ω、清除故障保留线路 | 可配置阻抗及其他故障模板 |
| 数值周期 | 显式integration_s与decision_s，测试100/25/12.5μs积分、10ms决策 | 更长轨迹及全部登记场景核验 |
| 动作 | 每网54×2物理M/D，实例间独立 | 批量训练调度及局部重置 |
| 结束语义 | 原生仅返回物理状态，benchmark判定任务结束 | 原生历史与奖励优化后继续逐项对拍 |
| 实例生命周期 | 全部实例重置、显式关闭；无隐式自动重置 | 局部重置、不同事件参数、续训快照 |

### 8.2 已验证证据

　　118测试包含两个线程、两个独立电网槽位、100μs和25μs积分。故障在20ms发生，35.7ms发出清除命令，9个决策步采用独立随机M/D。频率误差阈值1e−8Hz、相角2e−7rad、功率0.5W、电压0.002V、电流诊断0.002A、电气坐标2e−7、触点时刻1e−10秒。阈值在执行前固定。

　　118-v3 validation的12个45秒场景已完成，使用validation冻结固定倍率1/1，invalid为0。全套与原Python参照对拍12/12通过，实际频率最大差3.21e−11Hz、相对相角6.04e−9deg、功率0.09952W，触点时刻一致。33完整5场景资格validation在原门槛下全部通过，频率最大差2.77e−12Hz、相对相角1.56e−10deg、功率4.21e−5W。构建归档目录envpool_build/artifacts按扩展SHA保存二进制、源码快照和manifest；运行边界测试禁止Python积分器、求解器及电气事件调用。

### 8.3 多电网并行采样与批量训练

　　NativeGridBatch在真实AsyncEnvPool中维护多份完整电网。每个槽位选择登记场景，各场景可以有不同电气事件、故障位置和积分步长，但同一池保持相同地图、电气坐标形状、任务和决策周期。输入是各槽位全部VSG的物理M/D，电气子步和事件由原生工作线程执行。原生model_files配置登记各场景数组；不同场景的事件记录长度可不同，原生接口按池最大长度填充，槽位视图只读取其登记事件长度。

　　局部reset只作用于指定槽位，未重置实例的储能坐标、相角、接点和事件进度保持原值。切换场景时原生先准备所有新模型，再替换选中实例。恢复批量快照也先完成全部模型与物理状态校验、因子重建及有限观测检查，再提交状态。NativeSlotView提供单实例的因果设备上下文、物理量及控制映射；视图没有独立电气步进、重置或快照接口。

　　NativeMAPPOBatch每个槽位各自维护动作滤波、确认窗、异常变量与势函数、共同因果历史，以及完整当前回合的指标轨迹。一步批量交互返回终止前的next observation和next state。训练先保存该转移和价值估计，再局部重置完成回合的槽位，避免把新回合初态作为旧回合终态。未重置终止槽位时，后续step被拒绝。ScenarioSampler.choose提供原有均匀采样及课程阶段选择，选择过程与原生后端实例创建分离。

| 量 | 定义 | 四电网示例 |
|---|---|---|
| vector step | 一次批量动作提交 | 32次 |
| joint-grid transition | 一份电网推进一次决策间隔 | 128步 |
| agent step | 一台当时可运行VSG的一步 | 按运行掩码累计 |
| nominal agent slot | 电网步数乘控制槽位数 | 两台VSG时为256 |
| rollout step | 一个批量时间位置 | 四个位置、每位置四份电网，产生16份team转移 |

　　train_mappo_batch使用原有MAPPO及活动机组掩码更新，在[时间、电网、机组]排列上计算GAE与PPO。预算--steps按joint-grid transitions计数，并要求能被num_envs整除。中间候选段保留pending rollout，完整状态同时保存原生池、任务历史、动作滤波、场景采样器、随机数、优化器和训练缓冲。

```bash
.venv-marl/bin/python -m vsg_bench.train_mappo_batch TRAIN_SUITE.json \
  --method mappo_stab --steps 4096 --num-envs 8 --num-threads 2 \
  --rollout-steps 128 --batch 128 --information-mode common_causal \
  --output NEW_OUTPUT_DIR
```

　　NativeIndependentBatch提供各电网独立的Kang局部观测及Yang理想邻居观测、动作滤波、回合历史和退出机组掩码。该入口没有引入STAB确认窗或潜在状态特征。Kang保留共享团队tracking reward及物理失败惩罚，Yang按角频率约定计算邻居离散与平均参数偏移成本。train_independent_batch支持两个基线的真实并行原生采样。PPO以[时间、电网、机组]排列计算各局部value的GAE，退出机组在退出转移上terminal，后续actor/value样本排除。SAC先使用当前actor收集整批动作，再按slot-major、agent-major顺序插入各自经验池；本地经验数达到batch后，每条有效机组转移更新一次。退出转移保留，退出后不再新增该机组样本。

```bash
.venv-marl/bin/python -m vsg_bench.train_independent_batch TRAIN_SUITE.json \
  --method kang_ppo_adapted --steps 4096 --num-envs 8 --num-threads 2 \
  --rollout-steps 128 --batch 128 --output NEW_OUTPUT_DIR
.venv-marl/bin/python -m vsg_bench.train_independent_batch TRAIN_SUITE.json \
  --method yang_sac_adapted --steps 4096 --num-envs 8 --num-threads 2 \
  --batch 128 --replay-capacity 65536 --output NEW_OUTPUT_DIR
```

　　ExperimentPlan新增num_envs登记。各方法使用相同电气后端、线程数和并行电网数，候选联合步数要求整除num_envs。num_envs大于1时分别调度MAPPO或独立基线的批量入口，验证选模和冻结测试继续使用登记原生后端。持久化产物envpool_batched_mappo_execution_v1采用4电网、2线程、128个joint-grid transitions，连续训练与52+76步分段完全相等。envpool_parallel_independent_continuation_v1比较96步与39+57步，learner/runner逐项相等。

### 8.4 物理快照与续训

　　SparsePlant快照保存完整电气坐标、相角/转速/初始参考、逐相接点和电流符号、事件时段及实际时刻、最大/首次失步、故障施加标记，以及求解器缓存键和首次分解实际步长。恢复重建矩阵/功率/运行源及因子，不执行积分或电压重投影。格式、物理计数、接点和事件信息在赋值前校验；快照操作要求同步池已接收全部结果。EnvPoolElectricalBackend与checkpoint_state统一入口已连接，Gym内部elapsed_step和队列没有序列化；完整benchmark runner保存其独立计数、随机数、观测历史、动作滤波和训练状态。

　　Kang PPO、Yang SAC及MAPPO训练函数新增--electrical-backend envpool和--envpool-threads；续接继承并校验登记运行配置。ScenarioSampler缓存原生后端，训练离开时关闭全部池。16步对6+10步、持久化32步对13+19步的三种方法均实现模型/优化器/经验池/观测历史/原生物理/采样器/随机数/pending rollout逐项相等。持久化产物envpool_native_training_continuation_v1。ExperimentPlan登记统一电气后端与线程数，训练、validation选模、冻结test和固定控制均使用登记后端；不同运行配置不能混入同一比较。

### 8.5 Kang式PPO续训

　　train入口的kang_ppo_adapted支持版本2完整runner检查点续训，覆盖已资格验证的118/33/TIE快速电气快照。保存内容包含每机actor/value、优化器、CPU随机状态、电气/事件状态、课程采样器、动作滤波、回合历史和未更新的on-policy rollout。计划分段运行时，中间段使用--preserve-rollout。该参数只抑制本段末尾的未满rollout更新，正常到达rollout长度时仍更新。最终段默认更新剩余rollout。

```bash
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method kang_ppo_adapted --steps 3 --seed 11 --batch 2 --rollout 4 --hidden 8 --preserve-rollout --output outputs/vsg_bench/ppo_first_example
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method kang_ppo_adapted --steps 6 --resume outputs/vsg_bench/ppo_first_example/checkpoint.pt --output outputs/vsg_bench/ppo_continued_example
```

　　真实33网第2/4/5步保存，继续到9步，与连续训练的全部学习器/runner字段、更新loss及回合结果逐项一致；更新时刻均为4/8/9步。独立CLI进程的9步连续运行与保留3条rollout后的3+6步运行比较98个tensor一致。小执行资格结果不代表正式训练性能。

### 8.6 SAC精确续训

　　train入口的--resume当前支持yang_sac_adapted，覆盖GRID118-A54、GRID33-K2及GRID33-K2-TIE快速后端。--steps在新训练中表示本次总步数，在续训中表示新增联合步数。输出目录保持独立，原检查点不覆盖。seed、batch、hidden和replay容量默认从检查点继承；显式修改已保存配置会被拒绝。

```bash
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method yang_sac_adapted --steps 3 --seed 17 --batch 2 --hidden 8 8 --replay-capacity 16 --output outputs/vsg_bench/sac_first_example
.venv-marl/bin/python -m vsg_bench.train vsg_bench/configs/probes/33_resume_qualification_v1.json --method yang_sac_adapted --steps 5 --resume outputs/vsg_bench/sac_first_example/checkpoint.pt --output outputs/vsg_bench/sac_continued_example
```

　　新runner快照版本为2。旧检查点缺少经验池、电气状态或源码校验信息时，完整续训入口拒绝载入；冻结评估仍可使用原权重。保存内容包括每名agent的actor/twin critic/target、温度与三优化器、replay数组和环形指针、经验池采样器、CPU随机状态、电气坐标、未展开相角、逐相触点与电流符号、滑移记录、当前scenario、场景采样器、动作滤波状态、当前观测和回合历史。真实33网测试覆盖第1、3、4步保存，独立CLI进程的8步连续运行与3+5步分段运行比较了212个tensor字段，逐项一致。

### 8.7 MAPPO与STAB续训

　　train_mappo入口支持版本1完整runner检查点。快照覆盖118、33和33联络线快速后端的电气状态、事件触点、采样器、动作滤波、共享actor、集中team critic、Adam及CPU随机状态。STAB的状态包含频率、相角和频差因果窗口，以及超出正常域的偏差窗口。快照保存有效叶节点、时间队列和环形计数，恢复相同的滑动极值树；当前d、delta_d、正常域判断、各归一化分量和最后观测时刻一并保存。

```bash
.venv-marl/bin/python -m vsg_bench.train_mappo vsg_bench/configs/probes/33_resume_qualification_v1.json --method mappo_stab --steps 3 --seed 11 --batch 2 --rollout 4 --hidden-dim 8 --deviation-window .02 --preserve-rollout --output outputs/vsg_bench/mappo_first_example
.venv-marl/bin/python -m vsg_bench.train_mappo vsg_bench/configs/probes/33_resume_qualification_v1.json --method mappo_stab --steps 6 --resume outputs/vsg_bench/mappo_first_example/checkpoint.pt --output outputs/vsg_bench/mappo_continued_example
```

　　四个建模profile的真实33网测试覆盖连续9步与3＋6步续训，更新时刻均为4/8/9，全部policy、optimizer、runner字段及回合记录相等。独立CLI进程的STAB对照比较78个tensor一致。39源启动后端仍保存学习器，未提供完整电气续训；原生FMI快照也尚未接入。

### 8.8 冻结观测与终止评价合同

　　评价任务决定恢复标签、安全包络和停止条件。冻结策略的观测定义来自训练检查点，包含训练正常域、确认窗、偏差窗、时间尺度和信息模式。改变评价判据不会重新定义控制器的输入。MAPPO使用检查点的monitor_task；旧检查点没有该字段时，使用其训练scenario中的task。Kang和Yang原有时间/邻机归一化继续保持训练定义。冻结入口拒绝不同决策周期，避免无登记的动作频率与滤波改变。result.json保存frozen_observation_contract。

　　快速后端在首次失步或安全失败后的当前决策采样点终止。原生独立参考可以继续仿真到原定期限供诊断，但主要评价轨迹使用同一终止规则：从子步失步时刻取之后第一个决策点，或从决策采样上的首个安全失败点取终点。若安全失败早于后续失步，后续失步不会加入当前终止结果。初态违反安全包络的场景归为invalid。

　　原生入口保存两份轨迹。signals.npz是用于评分和数值gate的终止前轨迹；full_horizon_signals.npz和native.csv保留原生完整演化。termination_report说明记录期限、评价终点、首次失败、检测精度与剔除样本数。开断时刻超过评价终点的触点被记为尚未开断，防止借用失败之后才解除的故障。失败结果的requested_end_s和censoring_horizon_s仍使用请求任务期限，避免通过提前终止降低失败惩罚时间。频率积分、功率变化、峰值和正常域占用只计算实际终止前记录。33与118原生模型均提供子步sticky firstSlip，退出源排除在运行相角范围之外。

| 75ms故障指标 | 原生旧完整轨迹 | 原生终止轨迹 | 快速终止轨迹 |
|---|---|---|---|
| 评价终点 | 35s | 2.45s | 约2.45s |
| 首次失步 | 2.44427549s | 2.44427549s | 2.44427500s |
| 频率ISE | 约727.30Hz²s | 2.99030934Hz²s | 2.99041602Hz²s |
| 请求期限 | 35s | 35s | 35s |

　　当前原生终止产物为native33_fault28_75ms_survival35s_fixed1_v2，gate为33_fault28_75ms_survival35s_fixed1_gate_v2.json，频率误差0.00013341Hz、相角误差0.00781479°，逐相触点误差约2.69e−10s。无失败的118负荷脉冲入口重跑保持完整1秒，剔除样本数为零。118长故障预检在2.4677316秒捕获失步，快速后端为2.4678000秒，差约68.4μs；双方在2.47秒评价结束。

### 8.9 学习动作的独立原生重放

　　固定M/D通过原生资格，不能证明学习策略连续改变参数后的数值精度。native_action_replay.py读取冻结评价的signals.npz中applied_parameters、parameter_time、控制源索引和原始轨迹。独立Modelica只消费实际已执行M/D，不加载策略权重，也不使用原生观测重新计算动作。原生模型使用完整RLC、SG机械调速及外源角色方程。动作通过Modelica标准CombiTimeTable按ConstantSegments保持，仅声明的VSG转子方程改为查表，SG和固定外源不接受该参数；退出后的VSG恢复baseline。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.native_action_replay \
  EXISTING_FROZEN_POLICY_EVALUATION --output NEW_NATIVE_REPLAY_OUTPUT
```

　　首个实际产物grid9_kang4096_load5_native_action_replay_v1使用正式IEEE9 METHOD的Kang PPO seed1、4096步候选、5母线负荷验证工况，重放完整45秒。最大频差6.984e-6Hz、相角1.464e-6度，恢复标签一致，gate通过；功率、电压、电流和机械功率差单列。同候选7母线50ms短路轨迹在登记100μs EnvPool步长下，独立原生重放最大频差0.001290344Hz，超门槛，明确保留failed。tools.replay_fast_actions保持原记录的实际参数及决策时间，只细化EnvPool电气积分，不给策略新观测或重新选取动作。12.5μs产物grid9_kang4096_fault7_envpool12p5us_replay_v1最大频差0.000086514Hz、相角0.000605436度、触点差2.27e-11秒，gate通过。

### 8.10 冻结策略的独立原生反馈

　　fmu_mixed.py为IEEE9、混合39及参数化弱网生成独立OpenModelica FMI2模型。VSG的M/D变为当前控制输入，转子加速度显式除以M，使动态输入不进入描述系统导数矩阵。SG继续自身机械调速，固定外源保持独立60Hz时钟，退出VSG由原生方程恢复baseline。FMUMixedBackend每个决策时刻读取原生频率、相角、功率、电压、源电流、机械功率、运行源与触点状态，向同一冻结策略提供因果观测。策略重新产生本次M/D，FMU在下一间隔内独立推进。通信步长是数值协同接口，未模拟电网通信故障；默认不超过100μs，并在电气命令边界分段。主训练后端仍为EnvPool。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.fmu_mixed \
  REGISTERED_SCENARIO.json --output NEW_FMU_DIRECTORY
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.evaluate \
  REGISTERED_SCENARIO.json --native-fmu NEW_FMU_DIRECTORY \
  --checkpoint EXISTING_CHECKPOINT.pt --native-communication .0001 --output NEW_FEEDBACK_EVALUATION
```

　　IEEE9的0.4秒接口预检采用5母线20MW、0.05–0.2秒恒Z负荷脉冲。固定控制原生反馈与EnvPool最大频差9.266e-6Hz、相角0.000105385度；Kang PPO4096候选最大频差1.042e-5Hz、相角0.000087160度，两个gate通过。45秒正式validation负荷工况grid9_kang4096_load5_fmu_closed_loop45_v1已完成，原生独立存活且恢复，最大频差1.073e-5Hz、相角2.292e-5度，原生执行墙钟33.715秒。

　　7母线50ms短路的45秒反馈评价grid9_kang4096_fault7_fmu_closed_loop45_v1，100μs协同步长下最大频差0.004940762Hz，超过0.001Hz门槛，失败gate保留。25μs全时段协同与12.5μs EnvPool闭环对照仍未通过，最大频差0.001838861Hz。FMUMixedBackend现读取原生fault.nextCheckTime，并在待检测时钟处分段通信，加1ns浮点越界余量；该处理访问原生事件时钟，不修改接点零交越方程、100μs检测周期或故障命令。grid9_kang4096_fault7_fmu_nativeclock_closed_loop45_v1真实执行45秒，墙钟40.226秒；与独立重新决策的12.5μs EnvPool相比，频差0.000122832Hz、相角0.000602630度、逐相开断时间差5.900e-8秒，登记门槛通过。同一原生结果与原正式100μs validation相比仍有0.001329133Hz频差，未通过门槛；固定控制资格未推广为学习策略资格。

### 8.11 整套场景数值资格

　　当前整套精度阶梯的快速候选统一使用EnvPool，包括33、118、原39、混合39、IEEE9与参数化弱网。case_manifest记录fast_electrical_backend，冻结副本保留私有扩展与源码摘要。qualify.py为登记Suite的每个场景生成固定控制器原生参考，然后按100μs、25μs精度阶梯核验快速后端。频率、相对相角、实际触点时刻和物理结果使用已有validate.compare阈值。失败尝试保留，只有全部场景通过的Suite才生成qualified_suite.json。资格任务在输出目录冻结完整运行代码，子进程从该快照执行。load_qualified_suites核验源码快照、物理及评分代码、场景身份、控制器、数值阈值、台账和发布场景。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.qualify \
  vsg_bench/configs/catalog33_sync_v1/validation.json \
  --workers 2 --ladder .0001 .000025 --output NEW_OUTPUT_DIR
```

　　ExperimentPlan的numerical_qualifications为资格产物目录列表。登记时核验每个目录的实际证据，并要求三种split、完整场景身份和积分精度精确覆盖实验清单。实验报告fixed_controller_numerical_evidence保存证据范围与摘要。该字段只证明登记固定控制器；学习策略动作轨迹仍需独立验证。新增EnvPool后端使用align_qualified_envpool消费通过资格的场景，建立已通过参照的只读链接，运行完整EnvPool轨迹，然后检查频率、相角、电压、电流、功率、实际开断时刻和机组掩码。

```bash
OPENBLAS_NUM_THREADS=1 .venv-marl/bin/python -m vsg_bench.tools.align_qualified_envpool \
  outputs/vsg_bench/33_sync_validation_numerical_qualification_v1 \
  --threads 2 --output NEW_ALIGNMENT_DIR
```

　　tools.import_native_reference可将已有独立Modelica CSV按当前右极限采样和评分规则导入新目录。该入口核对完整场景、固定控制器、当前生成方程文本与原模型逐字相同、成功完成日志及完整期限。导入产物明确未重新执行Modelica，也不因此获得快速后端资格。跨地图支持33、原39与118，复用前逐字核对当前生成Network.mo，并检查118的Components.mo、原39的Components.mo/Controls.mo。

### 8.12 已发布数值资格

| 套件 | 规模 | 状态 | 证据边界 |
|---|---|---|---|
| 原39固定控制资格 | 25工况，8/5/12 | 通过 | 冻结版本；当前严格消费需匹配合同 |
| 33联络线固定控制资格 | 25工况，8/5/12 | 通过 | 冻结版本 |
| IEEE118完整固定控制资格 | 54工况，21/12/21 | 通过 | 冻结runtime严格消费通过，限定固定控制器 |
| 33径向固定控制资格 | 25工况，8/5/12 | 通过 | 当前版本及EnvPool对拍通过 |
| 混合39固定控制资格 | 25工况，8/5/12 | 通过 | 当前版本重新验证完成 |
| IEEE9固定控制资格 | 25工况，8/5/12 | 通过 | 冻结版本完成，正式实验使用副本 |
| 弱网4固定控制资格 | 25工况，8/5/12 | 通过 | 当前版本重新验证完成 |
| 弱网2/8固定控制资格 | 各25工况 | 通过 | 各自冻结版本完成 |
| 风场GRID39-Y8 | 8/5/12 | 未发布 | 接口与短时对拍通过，45秒资格待完成 |

## 9. 历史实施过程与阶段证据

　　本节按时间顺序记录从原39 Modelica迁移到当前精简交付的主要实施步骤。每项记录都区分接口验证、数值资格和正式效果结论，旧源码版本的资格不自动适用于当前工作区；历史失败产物保留，不删除或改写。

### 9.1 原39与IEEE118模型迁移

　　仓库以`IEEEcase39_全VSG/NE39bus.slx`和`NE39bus_data.m`为十台VSG迁移源。`openmodelica_vsg/scripts/extract_topology.py`、`extract_components.py`和`extract_controls.py`从SLX提取拓扑、元件和控制参数，`generate_network.py`写出`modelica/VSG39/Network.mo`，`run_case.py`通过`omc`编译与仿真。三个提取文件保存源文件哈希、实例参数和连接关系，生成器核对三个来源的SLX哈希，并要求120个逐相网络、34条线路、13台变压器、19个负荷、10台VSG和1个三相故障。

　　控制器按每台机器的Mask作用域解析有效参数。修正后的有效值为VSG1和VSG3的M=0.2、D=0.2，VSG2的M=0.02、D=0.02，VSG4至VSG10的M=0.02、D=0.2。功率给定逐机保存。控制方程使用10^9 W公共归一化基准；参数名M、D不代表未经换算的机械惯量与SI阻尼。修正后的10.7秒切除故障运行导致VSG2持续失步，末五秒频率为1.019225至1.036740 pu，与用户提供的MATLAB Scope1截图主要形态接近；尚无MATLAB原始轨迹的逐点误差验收。

　　IEEE118模型采用118母线、186支路、54VSG、54agent，1350个复数表示电气坐标，潮流初始化，Z0=Z1假设。原数据中19条记录具有正有功出力，35条出力为零，包含同步调相机；本次全部54个位置各配置一台VSG和一个Agent属于动态模型选择。118为全VSG动态假设，设备额定信息不足时电压/电流只作为研究诊断。

### 9.2 33母线实现与三方法接入

　　`grid33.py`实现独立相RLC descriptor及旋转坐标SDIRK，`native33.py`生成同电气参数的独立Modelica/IDA模型。地图细节见`maps/GRID33-K2.md`。新增control_indices将两名agent与三个源监测槽位分开；actor动作两槽、critic及正常域保留所有仍连接源。H/M及下垂/D转换经过单机阶跃测试。

　　三种方法已在33网完成小执行预检：Kang PPO/Yang SAC各8联合步和冻结评估，MAPPO-STAB 6联合步及冻结评估；不是正式训练结果。5MW负荷脉冲1ms旧积分误差0.001026Hz未通过，100μs积分误差1.37e−5Hz通过。孤岛和三相短路1秒gate通过。静态12–31联络线版本已实现并重新求解初态，R/X各2Ω为补充假设，原始37条支路数据不变，新增支路编号38。

### 9.3 训练课程、精确续训与多seed组织

　　TrainingCurriculum限定train suite，阶段0开始且递增，成员身份不超训练清单，末阶段覆盖全部训练case。ScenarioSampler在下次回合重置按累计联合步数选阶段，再均匀选择场景；不修改正在执行的电气事件。PPO/SAC/MAPPO共用接口，report和checkpoint保存实际阶段/步数/scenario历史。

　　Kang PPO、Yang SAC和MAPPO-STAB均实现完整runner检查点续训。33网真实测试覆盖分段与连续训练逐项一致，独立CLI进程对照也逐项一致。多seed实验入口保存共同split、训练seed、算法展开默认值、候选累计步数和验证排序规则；ledger记录所有产物文件哈希，排他锁保护执行任务，完整阶段复用，未登记中断阶段保留至interrupted目录。

### 9.4 整套数值资格与严格消费

　　qualify.py为登记Suite的每个场景生成固定控制器原生参考，然后按100μs、25μs精度阶梯核验快速后端。频率、相对相角、实际触点时刻和物理结果使用已有validate.compare阈值。失败尝试保留，只有全部场景通过的Suite才生成qualified_suite.json。资格任务在输出目录冻结完整运行代码，子进程从该快照执行。load_qualified_suites核验源码快照、物理及评分代码、场景身份、控制器、数值阈值、台账和发布场景。

　　当前源码下的33-TIE资格、原39导入资格和IEEE118最终资格均完成并通过严格消费。原39冻结版本25个固定控制工况、IEEE118冻结版本54个工况通过数值核验；风场已接入运行与训练接口，并完成短时对拍，完整长时资格尚未发布。固定控制通过不能自动证明任意学习策略的数值精度。

### 9.5 学习动作的原生重放与反馈

　　native_action_replay.py读取冻结评价的signals.npz中applied_parameters、parameter_time、控制源索引和原始轨迹，独立Modelica只消费实际已执行M/D，不加载策略权重，也不使用原生观测重新计算动作。首个实际产物grid9_kang4096_load5_native_action_replay_v1使用正式IEEE9 METHOD的Kang PPO seed1、4096步候选，完整重放45秒，gate通过。同候选7母线50ms短路轨迹在登记100μs EnvPool步长下超门槛，明确保留failed；细化到12.5μs后gate通过。

　　fmu_mixed.py为IEEE9、混合39及参数化弱网生成独立OpenModelica FMI2模型。FMUMixedBackend每个决策时刻读取原生频率、相角、功率、电压、源电流、机械功率、运行源与触点状态，向同一冻结策略提供因果观测，策略重新产生本次M/D，FMU在下一间隔内独立推进。IEEE9的45秒负荷工况原生反馈通过，50ms短路采用原生接点时钟分段和12.5μs EnvPool后通过，原100μs学习评价仍超频差门槛。

### 9.6 风场混合39与组件准备

　　wind39.py建立MATPOWER39派生的混合网准备模型，保留39母线和46条原支路，源角色为38/39母线两台SG、30/31/32/34/33/35/36/37母线八个储能VSG与八个风场GFL端口。RL agent只对应八台储能VSG。native_wind39.py将GFL模型从理想瞬时电压坐标升级为显式同步参考框架：10Hz PLL、0.707阻尼、5ms电压滤波、2ms电流状态、0.1s有功滤波，仍保留0.1pu低压正则化、1.2pu电流上限和额定视在功率径向限制。

　　风场退出语义为停止Norton电流注入并保留端口滤波电容；退出不会自动重接，也不将通信故障引入系统。`catalog_wind39_y8_preparation_v4`登记8/5/12场景，状态为executable_unqualified。登记100μs步长没有覆盖此前退出/故障需要的精细步长，后续须逐工况选择并验证步长，再进入正式冻结比较。风功率命令事件支持阶跃和斜坡，当前可用功率等于初始出力，向上余量仍待显式声明。

### 9.7 决策时钟修复与精简收尾

　　按最新精简要求，SparsePlant的33/34类决策循环不再舍弃每步末端小于1e−10秒的积分余量，将浮点尾量并入最后一个物理子步，事件边界仍可进一步截断。release_clock_checks_v1冻结当前源码与私有扩展，52项通过，包含45秒/45000次决策时钟、快照重放、原39、118、33及混合网随机动作/事件对照；45秒时钟误差小于2e−11秒。

　　QUICKSTART.md提供实际执行过的固定评价、Kang PPO/Yang SAC/MAPPO-STAB各64联合步训练、三种检查点冻结评价及四候选固定调优/载入命令。五项评价均完成1秒、监测54源，并记录投入/撤回两个事件；训练均有实际参数更新和检查点。9组产物通过核验。IEEE118完整资格54/54通过并严格消费核验，原39三种学习基线及固定参照各12个测试工况完成，原始轨迹复算通过，进程正常退出并归档。

## 10. 历史训练记录

### 10.1 IEEE118 MAPPO窄窗口课程

　　IEEE118模型使用54个Agent，分别控制本机M、D；默认参数各机M=0.02、D=0.2。控制器功率基准1GW，网络功率基准100MVA，源支路22kV折算侧R=0.01Ω、L=0.001H。短路位于69号母线，初始出力约513.86MW，10秒投入，三相接地Rf=0.001Ω、Rg=0.01Ω。电气状态1350个RLC动态状态，控制周期10ms。

　　每个回合运行至30秒。全过程以回合起始相角为固定参考，任意机对相对位移达到一整周时判为失步。末两秒回稳要求机间最大频差小于0.01Hz、单机频率峰峰值小于0.01Hz、机对相角变化小于0.5°，并在故障全部实际开断后保留完整两秒窗口。未失败步骤获得生存奖励，失步或期限内未回稳时扣除一次1分惩罚。

　　actor输出经tanh约束后按0.2系数平滑为命令，M/D围绕逐机基线变化，范围为基线的0.25至4倍。54个Agent共享actor，critic读取集中物理状态。每机观测65维，critic输入594维。未来切除命令时刻不进入actor观测。PPO采用24环境、rollout长度512帧、完整rollout 12288个联合转移、每epoch一个完整minibatch、4个epoch、Adam学习率0.0003、gamma/GAE lambda 0.9995/0.995、clip 0.2、entropy 0.001、target KL 0.03。

　　课程使用窄窗口续训。目标为t时，训练区间为[t−0.01,t+0.01]，目标每次增加0.01秒。每阶段预算依次为60万、120万、240万联合步，同一目标三轮均未通过则结束。每轮继承上一轮policy和Adam状态，重新初始化环境、回合与随机数生成器。截至记录时点，课程已精细通过18个中心阶段，最近通过中心1.19秒的1.18–1.20秒窗口，累计4,616,064个联合步；该数值是记录时点快照，后续进度以frontier.json和精细报告为准。

### 10.2 IEEE118 EnvPool端到端与课程对照

　　EnvPool课程对照使用64环境、每进程24个工作线程、rollout长度192帧，完整rollout保持12288条联合转移。两条实验：端到端reset时长0–1.5秒均匀采样、完整500万联合步；课程首阶段0–0.8秒、每轮100万联合步，后续每0.1秒推进。采样按100μs命令时钟均匀取值，包含区间端点。每阶段结束后用同一最终冻结checkpoint执行全过程100μs网格复测，晋级要求当前和所有历史点全部通过。

　　该对照与旧Python训练相比，环境数量、单环境rollout长度和并行线程均改变，结果不属于单一后端变量的消融。启动时没有5M端到端完成结果，也没有新EnvPool课程边界结论；两种方案均为单种子、固定初态和固定故障位置比较。

### 10.3 39节点十机VSG MAPPO纯生存课程

　　39节点十机VSG从完整零状态启动，三相接地故障在物理时间10秒投入，采样故障持续时间决定切除命令时刻。快速后端保留282个电气状态和八种故障触点组合。原始逐机M/D作为动作基线，共同控制器功率基准1GW、频率基准60Hz。回合期限30秒，RL决策间隔10ms，训练积分常规1ms、故障切换附近100μs，精细评估积分全过程100μs。

　　失步条件为任意机对相角相对回合起点的位移差达到2π。生存奖励每步Δt/30，失步扣除1并结束回合，到期成功不附加回稳门槛。共享actor为每台VSG输出两维动作，参数执行范围0.25至4倍。每机actor观测21维，critic输入110维，actor与critic各采用两层128单元tanh网络。PPO参数与118主线一致，完整batch 12288条联合转移，agent样本量每batch为122880条。

　　滑动课程从0.80秒权重开始，已完成的滑动课程新增1440万联合步，最佳晋级阶段通过0.60–0.96秒全网格。目标0.97秒三轮未通过，后续出现已学能力退化，最后一轮仅通过至0.81秒。报告统一选用目标0.96秒阶段checkpoint，独立复测0.60–0.98秒；0.97、0.98秒失步。最佳权重按最高已通过晋级目标选择，所有曲线使用同一权重。

　　EnvPool两组实验为宽区间0–1.2秒500万步和区间课程首阶段0–0.6秒每阶段100万步，使用64环境、192步rollout、16个工作线程。课程后续每个0.1秒区间执行100万步，同一区间连续三轮未通过则结束。两组长期结果未得出，目录中的experiment.json保存状态。

### 10.4 历史训练证据边界

　　早期118训练采用中心前后各0.01秒滑动窗口；39节点主线采用完整零状态启动与纯生存目标，118采用完整潮流初态与回稳目标，两者时长边界不能混用。训练策略的结果来自固定初态、固定故障位置和单训练种子的精细快速后端。单minibatch与窄窗口切换是顺序续训，没有相同起点的独立消融，不能把全部收益归因于某一个配置。旧负荷扫描、故障扫描和MARL结果使用错误的统一M/D基线，只能作为历史记录。

## 11. 迁移性能与运行后端对比

　　OpenModelica后端迁移EnvPool的吞吐测试记录截至2026-10-10。原Python吞吐为112至1297步/秒；EnvPool在扫描中达到4649至14150步/秒。提升倍数使用未四舍五入的原始吞吐计算，Python初始基准为8个环境、数值库单线程，EnvPool峰值使用更多环境及工作线程，因此不能认定为同等资源下的纯C++加速倍数。

| 后端 | 阶段 | 原Python | EnvPool峰值 | 提升倍数 | 峰值配置 |
| --- | --- | ---: | ---: | ---: | --- |
| 39节点故障 | 稳定 | 1297 | 14040 | 10.8 | 128环境，1进程×16线程 |
| 39节点故障 | 故障 | 636 | 7649 | 12.0 | 64环境，2进程×8线程 |
| 118节点单故障 | 稳定 | 402 | 14021 | 34.9 | 2048环境，1进程×96线程 |
| 118节点单故障 | 故障 | 112 | 4662 | 41.8 | 2048环境，1进程×96线程 |
| 118节点双故障 | 稳定 | 388 | 14150 | 36.5 | 2048环境，1进程×96线程 |
| 118节点双故障 | 故障 | 112 | 4649 | 41.6 | 2048环境，1进程×96线程 |

　　积分步长1ms、决策间隔10ms。扫描每次推进24个同步批次，常规配置重复三次并取中位数，固定资源复测重复九次。计时包含环境推进、观测、critic、奖励、电气诊断状态与完整结果回传；初始化、预热、重置和策略网络推理未计入，本报告未测完整训练吞吐。固定16个线程时，118节点从512增至2048个环境的吞吐变化有限，增加工作线程后获得更高吞吐，80至96线程额外收益约为0至3%。本机为两颗Xeon Platinum 8280，共56个物理核心、112个逻辑CPU，cgroup配额相当于100个逻辑CPU。

　　EnvPool实现与行为一致性覆盖五个入口：`VSG39Load-v0`、`VSG39Fault-v0`、`VSG118Fault-v0`、`VSG118TwoFault-v0`和`VSG39FMU-v0`。验证包含32项测试、六组长轨迹共54000个联合决策步，以及独立虚拟环境中的wheel安装与五入口运行。长轨迹逐步核对物理状态、控制量、观测、奖励、事件和结束标记；连续数值使用预设误差阈值，离散标记比较一致性。完整训练、跨平台CI、manylinux合规与上游Bazel集成尚未验收。

## 12. 正式实验报告

### 12.1 33联络线五种子方法比较

　　[多VSG控制方法性能比较报告](/root/autodl-tmp/proj_elc/261008-100-vsg/reports/experiments/2026-10-12_vsg_method_comparison/多VSG控制方法性能比较报告.md)比较MAPPO-STAB、Kang式独立PPO、Yang式独立SAC及固定原参数控制。当前三种学习方法均已完成5个训练种子的验证选择与冻结测试。MAPPO-STAB的平均恢复率为78.33%，高于PPO的71.67%、SAC的65.00%和固定原参数的66.67%；限制平均恢复时间也较短。异常累计时间没有同步改善，因此结果支持部分任务指标改善，尚不支持所有指标领先。

　　实验使用33母线联络线地图、2台可控VSG和1个外部频率源。训练、验证、测试分别为8、5、12个场景，按电气事件身份检查互斥。每方法每种子预算65,536联合决策步，8个独立EnvPool电网、4个工作线程，候选检查点为4,096、16,384、65,536累计联合步。选择规则依次比较验证恢复率、存活率、异常时间和频率ISE，同分选更早检查点。测试成绩不参与选择检查点。三学习方法180条轨迹加固定控制12条，共192条，全部与原聚合文件一致，无invalid工况。

| 方法 | 恢复率 | 存活率 | 限制平均恢复时间 s | 异常累计时间 s | 频率ISE Hz²s |
|---|---:|---:|---:|---:|---:|
| Kang式PPO | 71.67% ± 11.18 | 71.67% ± 11.18 | 14.04 ± 3.76 | 3.95 ± 1.04 | 1.609 ± 0.886 |
| Yang式SAC | 65.00% ± 3.73 | 66.67% ± 0.00 | 16.01 ± 1.39 | 4.08 ± 1.49 | 1.651 ± 0.506 |
| MAPPO-STAB | 78.33% ± 12.64 | 78.33% ± 12.64 | 12.05 ± 3.87 | 4.36 ± 1.01 | 0.977 ± 0.799 |
| 固定原参数 | 66.67% | 66.67% | 15.39 | 3.41 | 1.915 |

　　学习方法为五种子均值±种子间样本标准差，固定控制只有一组确定性结果。MAPPO的相对优势应与其额外观测、集中critic和不同奖励一起解释。五种子标准差显示PPO与MAPPO均存在种子敏感性，当前不作统计显著性声明。恢复率差异主要来自三相故障和部分增载：MAPPO在10次短路评价中恢复4次，PPO恢复2次，SAC没有恢复，固定控制的两个故障均未恢复。孤岛与源功率变化对大部分方法已较容易，区分度较低。

　　以下结论尚未建立：在原39或118地图上的正式性能优势；临界故障清除时间的增幅；所有种子与事件的学习策略原生精度资格；收益单独来自potential或STAB观测；相对于完整论文原模型的复现优势；相对于验证调优固定参数的最终优势。调优固定参照尚未完成，未删除或填补为估计值。

### 12.2 故障清除时长基线扫描

　　[最大允许故障清除时间基线扫描](/root/autodl-tmp/proj_elc/261008-100-vsg/reports/experiments/2026-10-12_fault_clearance_baselines/扫描说明.md)对冻结控制器执行粗网格扫描，判断各基线的短路存活边界。判据为未失步、执行至45秒、逐相故障触点已全部清除；未配置器件电流/电压安全阈值，因此结果为同步稳定边界，不等同于器件保护允许时间。

　　原39在母线31、IEEE118在母线69、33联络线在母线15设置三相接地，故障相电阻0.001Ω、接地电阻0.01Ω。原39/118控制器为原参数、M/D各4倍、自定义RoCoF自适应反馈；33地图使用既有五种子正式训练的验证选定检查点。粗扫描命令持续时间为0/25/50/75/100/125/150/200/300/400/600/800/1200ms。零时长移除故障，其他初态与任务合同保持一致。实际清除时刻按逐相接点记录。

　　每条扫描的策略在所有时长上保持固定，不按测试时长挑选不同checkpoint。粗网格完成后检查是否出现失败：若全部通过，结果为扫描范围内下界，需扩展上限；若存在通过—失败区间，再加密相邻网格。非单调结果保留全部标签。边界附近还需粗细积分及独立原生参考核验，首批快速后端结果不称精确CCT。运行目录为`outputs/vsg_bench/clearance_baseline_campaign_v1/registration.json`。

## 13. 可复查结果索引

　　[结果索引](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RESULTS_INDEX.md)提供已有产物与适用范围。执行预检证明软件链路，数值资格证明登记控制器与采样轨迹，正式效果比较需要共同测试场景和训练种子。三种证据分别记录，以下为主要项目：

| 项目 | 产物 | 当前结论 |
|---|---|---|
| 原39固定控制资格 | [原39冻结资格](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/original39_imported_numerical_qualification_v3/progress.json) | 25/25通过；限定冻结源码 |
| 33联络线固定控制资格 | [33联络线冻结资格](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/33_tie_sync_imported_numerical_qualification_v3/progress.json) | 25/25通过；限定冻结源码 |
| IEEE118完整固定控制资格 | [最终归档](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/ieee118_final_archive_v1/report.json) | 54/54通过，train/validation/test为21/12/21；限定固定控制器 |
| 原39三种基线执行检查 | [最终归档](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/original39_final_archive_v1/report.json) | 48条原始轨迹复算通过、正常退出；4/8步执行预检 |
| 风场扩展完整回归 | [冻结回归日志](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/wind_power_extension_regression_v1/pytest.log) | 300项通过、正常退出 |
| 当前决策时钟与核心回归 | [本次检查](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/release_clock_checks_v1/worker_status.json) | 52项通过、正常退出 |
| 推荐命令实际验证 | [入口验证摘要](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/quickstart_verified_v1/report.json) | 9组产物通过 |
| 风功率斜坡独立对拍 | [斜坡比较](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/wind39_envpool_w2_ramp_pulse100ms_10us_v1/comparison.json) | 0.1秒固定动作通过 |
| 风场设备退出 | [设备身份](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/wind39_explicit_w2_exit30ms_v2/device_identity.json) | W2退出后同母线储能VSG保持在线 |

　　历史五种子实验保留在outputs/vsg_bench中的各冻结实验目录。当前源代码改动后，旧资格摘要被严格拒绝属于预期行为。复用原生参考需要生成的Modelica模型逐字一致，再执行当前EnvPool对拍；不能通过修改旧摘要哈希获得资格。实际状态与历次检查见[实施状态](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/IMPLEMENTATION_STATUS.md)。

## 14. 目录导航、文献依据与边界声明

### 14.1 入口文档

| 文档 | 内容 |
|---|---|
| [README](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/README.md) | 系统总览和文档导航 |
| [QUICKSTART](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/QUICKSTART.md) | 已实际运行的训练、调优和冻结评价命令 |
| [最终交付范围](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RELEASE_SCOPE.md) | 精简后保留了什么、哪些扩展未实施 |
| [结果索引](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RESULTS_INDEX.md) | 验证结果及原始证据入口 |
| [实施记录](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/IMPLEMENTATION_STATUS.md) | 历次实现、修复、测试和限制 |
| [原始系统规格](/root/autodl-tmp/proj_elc/261008-100-vsg/docs/vsg_grid_benchmark_spec.md) | 地图、事件、指标和基线的设计依据 |
| [架构与使用](/root/autodl-tmp/proj_elc/261008-100-vsg/docs/architecture.md) | 原模型到Modelica的数据链与模块职责 |
| [环境运行说明](/root/autodl-tmp/proj_elc/261008-100-vsg/docs/usage.md) | 安装、提取、生成、原生仿真与MATLAB参考协议 |

### 14.2 专题与方法文档

　　`vsg_bench/methods/`包含动作单位、指标、精确续训、数值资格、原生反馈、固定调优、故障时长扫描及五种子实验等专题；`vsg_bench/maps/`保存GRID33-K2、GRID39-K5、GRID9-G4和参数化弱网的地图参数与场景清单。`docs/`保留IEEE118训练、39节点MAPPO训练和EnvPool迁移性能的历史记录。这些文件比单文件文档更细，单文件文档保留结论和关键数据，专题细节以原文件为准。

### 14.3 文献依据

　　Kang论文为《Enhancing frequency stability with decentralized adaptive control using multi-agent deep reinforcement learning of multi-VSGs》，DOI为10.1016/j.ijepes.2025.111374。Yang论文为《A Distributed Dynamic Inertia-Droop Control Strategy Based on Multi-Agent Deep Reinforcement Learning for Multiple Paralleled VSGs》，DOI为10.1109/TPWRS.2022.3221439。图方法为《Multi-Agent Graph Reinforcement Learning for Autonomous Cooperative Control Under Communication Failures》，DOI为10.1109/ICESEP70386.2026.11607972。细节证据见`reports/literature/2026-10-10_vsg_marl/`下的环境工况、地图事件指标和算法复现可行性评估。STAB公式与观测以提供的Steady论文为理论依据，正式实现需按原文状态历史、上下文和potential定义完成对应验证。

　　Kang和Yang名称保留adapted，表示采用明确补充假设的论文方法适配，不宣称精确复现论文原曲线。原模型文件、设备参数及初始状态缺失时，使用公开基准电网加明确动态假设形成适配map。论文对critic输入、参数共享、邻机拓扑、储能位置和完整电气参数存在缺项，这些缺项全部记录在对应方法或地图文档中。

### 14.4 当前能力与边界

　　当前能力以`README.md`、`RELEASE_SCOPE.md`和`RESULTS_INDEX.md`为准。核心交付覆盖原39与IEEE118地图、电气短路和恒阻抗负荷事件、统一指标、EnvPool运行入口、固定与调优固定控制、Kang式PPO、Yang式SAC、MAPPO-STAB、训练检查点及冻结评价、场景与源码哈希、原始轨迹。已实现的33、IEEE9、简化混合39、弱网和风场保留，各自标明数值验证范围。

　　以下扩展未纳入最终交付：Kundur16、恒PQ/ZIP负荷、更多单相/两相故障、详细励磁/PSS、储能能量与硬限流。充电站和通信故障已排除。大规模五种子排名、穷举地图/事件组合与完整学习策略原生反馈作为研究实验，不作为精简版软件交付门槛。固定控制通过不能自动证明任意学习策略的数值精度；风场45秒完整资格尚未发布。理想源模型的结果只支持调节与同步结论，工程短路耐受需限流、能量和保护模型。

## 15. 附录：系统模块与执行语义

　　本节来自原始建设规格的设计约定。当前实现按模块拆分，完整状态以对应源码和验证产物为准；未完成内容不因列在此处而视为已验收。

```text
Map/OperatingPoint/Event/Task 配置
              │
      ScenarioCompiler与校验器
              │
      PlantBackend（native / fast）
              │
  EventScheduler → Transition与原始Signal
              │
      Observation / Action / Reward 插件
              │
       Trainer / Policy / FixedController
              │
      FrozenEvaluator → MetricReducer → Report
```

| 模块 | 职责与接口 |
|---|---|
| MapRegistry | 载入map manifest，编译缓存按源码/元件/初态/求解器哈希索引 |
| ScenarioCompiler | 检查单位、目标、P/Q、t_on/off、终态网络、可行运行点；展开不可变测试列表 |
| EventScheduler | 以绝对物理时间执行事件，处理同刻顺序；记录计划/实际时刻及状态变更 |
| PlantBackend | reset、advance、snapshot、signals、capabilities；独立于reward和算法 |
| ActionAdapter | 归一化到物理参数，单位转换、边界/速率、active mask；返回requested/applied两份动作 |
| ObservationBuilder | 局部/邻机/global critic观测、历史、归一化及因果上下文；归一化只在训练集拟合 |
| RewardBuilder | team/local reward、各分量、potential；不替代MetricReducer |
| TaskMonitor | 失步、安全失败、正常域与期限；terminated/truncated和invalid分开 |
| Trainer | on-policy/off-policy独立采样存储；处理episode边界、mask、checkpoint与seed |
| Evaluator | 冻结策略、原始精度与高精度闭环、边界扫描和测试列表 |
| MetricReducer | 相同离线公式重算原始轨迹，产生单位明确的case和suite结果 |

　　一个决策步内若发生事件，后端在事件时刻切分积分，不能等到下一RL步才施加。同刻清除故障和切线使用联合拓扑转换或明确定义的顺序，原生与快速实现一致。参数动作保持/滤波与物理步长独立；决策周期变化不隐式改变事件时间或滤波时间常数。真正物理失败及有限任务期限为terminated，采样rollout边界和外部运行中断为truncated，bootstrap使用真实后继而非reset观测。invalid保存诊断，不作为正常RL失败样本继续训练。

　　快速后端对每个事件声明能力，不支持的case明确拒绝或使用native，不静默简化。恒Z变更、线路开断需要相应矩阵/拓扑缓存；恒PQ、SG或风场非线性动态需要新积分路径。缓存建立数值状态映射，不能在切换拓扑时重置电气储能状态。原生开环动作回放与真正原生闭环评估分别标记。

## 16. 附录：配置与产物示例

　　以下schema示例来自原始建设规格，属于设计约定，不是当前可执行命令。示例case采用已知39网31母线故障与0.1秒命令持续，解除后观察30秒；当前原39已实现周期初态与对应场景，具体可执行配置以`configs/`为准。

```yaml
schema_version: 1
scenario_id: grid39_a10_fault31_100ms_keep_v1
map_id: GRID39-A10
operating_point_id: source_steady_verified_v1
events:
  - id: fault31
    type: three_phase_ground_fault
    target_bus: 31
    on_s: 10.0
    clear_command_s: 10.1
    resistance_phase_ohm: 0.001
    resistance_ground_ohm: 0.01
    clear_mode: remove_fault_keep_lines
    open_mode: current_zero
    detection_period_s: 0.0001
task:
  mode: synchronize_and_recover
  post_actual_clear_horizon_s: 30.0
  confirmation_window_s: 2.0
  frequency_spread_hz: 0.01
  frequency_peak_to_peak_hz: 0.01
  pair_angle_change_deg: 0.5
  safety_profile: research_ideal_source_v1
evaluation:
  high_precision_step_s: 0.0001
  measurement_profile: source_frequency_v1
  metrics_version: v1
provenance:
  level: bench_extension
  assumptions: [steady_initialization_requires_validation]
```

　　建议目录结构保持`vsg_bench/specs`、`maps`、`events`、`backends`、`observations`、`actions`、`rewards`、`tasks`、`algorithms`、`evaluation`、`configs`和`tests`分组。输出目录保存resolved_config、provenance、source_snapshot、checkpoints、scenario_results、event_log、signals、invalid_cases、aggregate和report。provenance保存Git版本及dirty diff、模型/参数/输入哈希、软件版本、CPU/GPU、seed、精度、预算和原文补充假设。曲线保存实际f/θ/P/Q/V/I及applied参数，足以离线复算主要指标。

## 17. 附录：数值验证与实现验收

| 验收层 | 检查内容 | 通过证据 |
|---|---|---|
| 元件 | 参数单位、变压器相移、故障电流、负荷Z/PQ语义 | 独立元件原生结果与解析/明确参考 |
| 初态 | 潮流、电气及控制残差、无扰动漂移 | 各map稳态报告，容差与基准公开 |
| 事件 | 幅度/时间/撤回/切线、组合顺序、实际触点 | 脉冲有两次事件，阶跃不误撤回；原生/fast日志一致 |
| 后端 | 开环和冻结策略闭环，步长1000/500/100μs等分级 | f/θ/P/V误差及pass/fail一致性；边界区强制高精度 |
| 动作 | 零动作保留逐机基线、单位转换、物理正值、退出mask | 单机及多机控制响应对照 |
| 指标 | 共同频偏、共同振荡、一次超调、再次离域、相角滑移 | 人工构造轨迹精确验证；共同频偏同步误差零但额定误差非零 |
| RL | team/local奖励、SAC replay、PPO logprob、terminal potential、reset/bootstrapping | 非物理的构造transition测试与小环境预检 |
| 统计 | 固定测试清单、重复seed、失效及失败归类 | 逐case结果可重算聚合，失败未被静默删除 |

　　误差容差按信号与任务阈值设定，第一批验证后冻结。边界附近若粗细步长改变成功标签，则标precision_sensitive并使用原生/高精度结果作最终判定。原生与fast使用不同物理假设时分别发布map或backend版本，不能借高吞吐掩盖模型变化。当前实际执行的精度阶梯为100μs、25μs和12.5μs，触点检测时钟按登记场景保持。

## 18. 附录：实施阶段与完成条件

| 阶段 | 实施内容 | 当前状态 |
|---|---|---|
| P0 规格冻结 | schema、任务正常域、事件时间、单位及baseline差异；论文缺项清单 | 已落地到specs、catalog和maps；缺项按map声明 |
| P1 物理与指标 | 接入39/118；统一信号、短路、多节点恒Z阶跃与脉冲 | 已实现并完成核心数值资格；线路/源退出部分按地图覆盖 |
| P2 首批方法 | 原参数、调优固定、Kang式PPO、Yang式SAC、MAPPO建模插件 | 已实现；小预算预检完成，33联络线五种子正式比较完成 |
| P3 正式比较 | 共同scenario、5seed、验证选模、固定预算、故障网格 | 33联络线完成；原39/118/其他地图正式五种子按研究实验处理 |
| P4 小混合网 | 33-K2、16-Y4，负荷/孤岛/固定100ms故障 | 33-K2及联络线完成；Kundur16未纳入交付 |
| P5 39混合扩展 | 39-K5/Y8、SG/风场退出、短路后切线 | 39-K5完成资格；风场接口与短时对拍通过，45秒资格未发布 |
| P6 图与复杂事件 | 9-G4、弱网2/4/8、图消融、斜坡/重复/重接 | 9-G4和弱网完成资格；图消融与复杂事件未纳入交付 |

　　精简交付停止扩展地图和器件模型，Kundur、恒PQ/ZIP、更多单相/两相故障、详细励磁/PSS、储能能量与硬限流、额外图方法及跨平台打包不再新增实施。已经启动的正式实验保留原登记和产物，不扩大预算、不增设新批次。

## 19. 附录：现有代码资产与迁移边界

| 资产 | 可复用内容 | 建设前需要处理 |
|---|---|---|
| VSG39 Modelica | 三相线路、变压器、RLC负荷、逐机控制、31母线短路 | 周期初态、多位置事件和可切换线路已补齐；MATLAB逐点对照仍缺 |
| VSG39快速后端 | 全电气状态、逐相故障开断、多环境采样 | 已接入原39周期初态、负荷/源功率事件和EnvPool |
| VSG118 Modelica/快速后端 | 118母线、186支路、54VSG、潮流初始化、1350电气状态 | 已接入负荷、线路、源退出、短路及完整54工况资格 |
| MAPPO实现 | 共享actor、集中team critic、GAE、rollout及检查点 | 已解耦观测/动作/奖励，MAPPO-STAB及四profile接入 |
| 现有短路任务 | 存活、窗口同步、相角滑移、实际开断记录 | 已与持续回稳分开，正式bench冻结统一时间与阈值 |

　　当前控制器使用功率归一化与角速度，其M/D不是未换算的机械惯量和SI阻尼。每个map manifest保存映射公式、单位、基准和有效边界。历史统一M/D基线的负荷扫描、故障扫描和MARL结果只作为历史记录，不用于当前控制收益结论。

## 20. 附：单文件文档版本与维护说明

　　本文件由现有README、QUICKSTART、RELEASE_SCOPE、RESULTS_INDEX、IMPLEMENTATION_STATUS、系统规格、专题方法和正式实验报告合并而成。当上述源文件更新时，本文件应同步修订；阅读当前完成条件仍以`RELEASE_SCOPE.md`和`RESULTS_INDEX.md`为准。本文件不是自动生成的镜像，保留关键结论与数值，完整日志和逐case原始产物以`outputs/vsg_bench`为准。
