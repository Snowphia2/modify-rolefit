# 多VSG电网控制Benchmark系统建设规格

　　本规格用于下一阶段实施，目标是建立一套具有多种电气场景、统一评价指标和可复查基线的多VSG控制系统。文档中的新模块、配置和命令均为建设设计，尚未实现。现有模型状态以对应源码和验证产物为准。文献依据为Kang多VSG PPO、Yang分布式SAC、GATv2-MAREDQ；充电站及其能力聚合模型退出本版范围。通信故障、延迟和丢包退出本版测试范围，邻机信息采用固定、理想可用条件。

## 1. 建设目标与实验边界

　　系统需要回答三个问题：多VSG控制方案在相同电气场景下的效果如何；RL的观测和奖励建模如何影响安全恢复；方法能否从小规模或轻扰动扩展到较大电网、未训练扰动位置及故障时长。Benchmark保留论文原指标，同时增加异常时间、持续回稳、相角失步和故障通过边界，避免只凭训练回报判断控制效果。

| 内容 | 本版范围 |
|---|---|
| 对象 | 电网内多台VSG；允许SG、风场与VSG混合存在，每台可控VSG一名agent |
| 电气任务 | 负荷变化、发电出力变化、设备退出、短路、线路投切、孤岛 |
| 控制方法 | 固定参数、传统自适应控制、Kang式PPO、Yang式SAC、MAPPO及STAB建模；图MAREDQ作为后续扩展 |
| 仿真 | OpenModelica参考实现与经逐场景验证的快速后端 |
| 评价 | 响应幅值、同步、持续恢复、物理约束、故障时长边界和计算成本 |
| 当前限制 | 理想源模型的结果只支持调节与同步结论；工程短路耐受需限流、能量和保护模型 |

　　论文实验精确复现、统一环境重实现和方法适配分别记录。原模型文件、设备参数及初始状态缺失时，使用公开基准电网加明确动态假设形成适配map，不宣称复现论文原曲线。电气场景独立于reward和算法配置，同一scenario可以用于多种方法。

## 2. 现有代码资产与迁移边界

| 资产 | 可复用内容 | 建设前需要处理 |
|---|---|---|
| VSG39 Modelica | 三相线路、变压器、RLC负荷、逐机控制、31母线短路 | 当前源启动候选及跨工具一致性限制；新增稳态初始化、多位置事件和可切换线路 |
| VSG39快速后端 | 全电气状态、逐相故障开断、多环境采样 | 现有事件/节点硬编码；负荷和切线需新增矩阵或求解路径验证 |
| VSG118 Modelica/快速后端 | 118母线、186支路、54VSG、潮流初始化、1350电气状态 | 当前全VSG动态假设及Z0=Z1；扩大事件类型和位置 |
| MAPPO实现 | 共享actor、集中team critic、GAE、rollout及检查点 | 原始观测/动作/奖励硬编码需与物理环境解耦；不能冒用为Kang独立策略实现 |
| 现有短路任务 | 存活、窗口同步、相角滑移、实际开断记录 | 纯存活与持续回稳分开；正式bench冻结统一时间与阈值 |

　　不覆盖现有训练目录、检查点和历史结果。新系统使用独立包与输出目录；已有39/118模型通过adapter接入。旧负荷环境含修正前统一M/D参数的历史结果，不能用于当前有效参数模型的baseline成绩。

　　当前控制器使用功率归一化与角速度，其M/D不是未换算的机械惯量和SI阻尼。需要按各论文运动方程、功率基准、额定角速度及频率单位推导H/J/M映射，并用单机响应验证；Damping和Droop分别建模，只有方程等价时才共用参数接口。每个map manifest保存映射公式、单位、基准和有效边界。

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

　　运行期所有agent同时选取动作，再推进一个共同物理系统。功率正负采用显式角色：load_consumption_mw正值表示消耗，generator_injection_mw正值表示注入。退出设备保留固定agent槽位，通过active mask剔除动作和loss；不允许机组退出后用相同编号指代另一设备。

## 4. Map目录与OpenModelica建模要求

| map_id | 设备配置及agent数 | 主要任务 | 建设状态与边界 |
|---|---|---|---|
| GRID39-A10 | 源39母线，10VSG、10agent；34线路、13变压器、19负荷 | 短路、负荷阶跃、规模基线 | 已有模型；31母线故障。母线编号与标准IEEE39等价性需按源拓扑核对 |
| GRID118-A54 | 118母线、186支路、54VSG、54agent | 大规模短路、负荷与N−1扩展 | 已有潮流网络全VSG扩展；包括原同步调相机母线；Z0=Z1假设 |
| GRID33-K2 | 修改IEEE33，18/33母线各10MVA储能VSG，2agent；外部电源 | 5MW增载、孤岛、单相故障 | 需新建；Kang外源类型、完整电气参数缺项 |
| GRID33-K2-TIE | 上述33网增加12–31联络线 | 静态拓扑泛化、后续在线合闸 | 联络线阻抗与运行点需要补齐；原文没有在线合闸时刻 |
| KUNDUR16-Y4 | 图示16母线：3SG、2风场、4ES-VSG；ES在12/13/14/15，4agent | ±负荷扰动、区域振荡 | SG在1/2/3；W1在4替换G4，W2额定100MW、端点16经变压器接8 |
| GRID39-K5 | 图示保留10原机组，另加5台30MVA VSG在4/12/18/21/26，5agent | 300MW增载、SG/VSG混合恢复 | 需新建，不由全VSG39冒替；SG/励磁/调速/PSS参数需登记 |
| GRID39-Y8 | 2SG、8风场、8储能VSG，8agent | 风场退出、三相短路后切线 | W/ES1–8在30/31/32/34/33/35/36/37；SG在38/39；出力和风场动态缺项 |
| GRID9-G4 | 改进IEEE9，4ES-VSG、4agent | 小图学习、负荷扰动 | 图论文设备位置和容量不足；补充后标适配map |
| WEAKGRID-Y2/Y4/Y8 | 弱网2/4/8台储能；原文母线数未充分报告 | 规模与弱网灵敏度 | 参数化SCR及X/R；不伪称标准IEEE9或Kundur |

　　每张map应保存线路R/L/C、变压器接线/变比/接地、设备容量、负荷与发电计划。负荷至少分恒阻抗和恒PQ；恒PQ/ZIP扩展采用低压正则化和限流方案，不能用额外电阻支路实现后仍称固定MW消耗。单相/两相接地需要明确零序和接地网络，不能由118正序数据推得真实零序参数。

　　SG与风场模型保真层级独立发布。SG记录阶次、励磁/调速/PSS；风场记录GFL/GFM、可用功率、内环/限流。第一阶段可采用明确的简化模型完成统一比较，后续换成更完整动态模型时升级map版本并重新评估。VSG理想电压源层级与带电流限幅/能量状态层级分别发布。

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

### 5.2 统一扩展case的时间和幅度

　　统一协议建议从已验证稳态运行点启动，10s投入事件。永久事件运行到40s；有限事件在最后一次实际解除后再运行30s。该设置为bench设计，不是论文原设置。39源模型的启动瞬态先独立保留legacy suite，正式稳态suite需要通过初始化验收后发布。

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
| UNIT_TRIP | 风场/SG/VSG各退出一台，损失其实际运行MW | 10s断开、保持 | 备用可行性、剩余GFM、active mask；原论文退出MW未给时采用本map出力 |
| UNIT_RECONNECT | 已退出源重新接入 | 独立case20s申请恢复 | 需同步检定及有功爬坡，未验收前不进入首版 |
| LINE_TRIP | 39网3–4线路或筛选的非桥接N−1线路 | 10s断开、保持 | 连通性、保护和故障后潮流检查 |
| LINE_RESTORE | 上述线路退出后恢复 | 10s断开15s恢复 | 两次瞬态与同步条件明确 |
| TIE_VARIANT | 33网12–31联络线预先闭合 | 回合开始前求新初态 | 原文拓扑泛化；阻抗缺项需补充 |
| TIE_CLOSE | 33网12–31运行中合闸 | 建议10s | bench扩展；使用真实R/L/C，不能零阻抗短接 |
| ISLAND | 外源断开；断前输入为岛内负荷0/5/10/20% | 10s断开、保持 | 0为计划岛化，其他为非计划；数值为建议，备用不足单列 |

　　随机运行点按每节点负荷0.9–1.1倍进行Kang式训练时，重新解潮流及动态初态，不能只改负荷而保留错误相角。第一批固定运行点先通过验证，再扩展随机初态。低/中/高运行点建议总负荷0.9/1.0/1.1倍，重调度规则固定并记录；不可行点进入invalid清单，不作为策略失败。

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

\[
E_{\mathrm{sync}}=\int_{t_a}^{t_b}\sum_i(f_i(t)-\bar f(t))^2dt,\qquad \bar f(t)=\frac1N\sum_i f_i(t).
\]

\[
R_{\mathrm{pair}}=\int_{t_a}^{t_b}\sum_i\sum_j(f_i(t)-f_j(t))^2dt=2N E_{\mathrm{sync}}.
\]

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

\[
T_{\mathrm{abnormal}}=\int_{t_a}^{t_b}\mathbf1\{x(t)\notin\mathcal N\}dt.
\]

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

## 7. Baseline目录与复现边界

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

\[
r_t=-\sum_i\left[\alpha_i(f_i-f_{\mathrm{ref}})^2+5\,\dot f_i^2\right].
\]

　　原文未充分明确actor参数共享、critic输入及PPO训练细节。首版采用每机独立actor、局部value网络、共享team reward，命名KANG_PPO_REIMPL；共享actor作为单独消融，critic架构补充是假设。gamma、GAE、entropy、batch、更新次数、动作分布/边界处理均写入assumptions，不伪称论文数值。不能把现有MAPPO原封复用后称Kang方法。

　　在统一仓库动作范围上运行时命名KANG_PPO_ADAPTED；保留论文动作范围的版本只能在完成方程单位转换且范围有效的map上运行。输出绝对参数与当前指数倍率动作分开实现。原文4s训练与0.9–1.1倍初始负荷可以设为reference profile；统一40s任务另建bench profile。

### 7.3 Yang式独立SAC

　　每机独立actor、critic和经验池；输入本机支持功率、频差、RoCoF和邻机频差/RoCoF；H/下垂D为基线偏移。四储能例ΔH=[−100,300]、ΔD=[−200,600]，reward权重100/1/1，0.2s决策、10s回合；actor/critic四层、每层128单元，其余超参数逐项以原表与配置核对后落地。

　　频率reward使用本站和可见邻站的局部平均。参数cost使用平均参数调整平方，不能换为本机平方而仍称原reward。当前固定邻机拓扑并取理想新鲜信息；平均参数由训练环境提供，原文允许运营方提供此量，因此首版不依赖通信估计器。mean parameter只用于reward的情形不得未经声明新增actor全局信息。

　　Yang公开偏移边界需要转换并结合各机基线保证物理有效性。原始接口命名YANG_SAC_REIMPL，统一动作接口命名YANG_SAC_ADAPTED。独立SAC的local reward张量与MAPPO单个team reward分开，统一runner不能把全部agent reward自动求和。参考测试累计与局部训练reward也分别实现。

### 7.4 MAPPO与STAB

　　保留当前共享actor、集中critic作为算法实现，观测和reward改为插件。当前历史纯生存reward不能自动命名为STAB。正式STAB配置需要包含动作前已知扰动上下文、窗口偏差与变化，以及异常时间基础cost和potential差。

\[
r_t^{\mathrm{STAB}}=-\mathbf1\{x_t\notin\mathcal N\}\,\Delta t+\gamma\Phi(z_{t+1})-\Phi(z_t).
\]

　　使用有界potential；z包括实现所需任务历史，terminal potential、时间截断bootstrap与gamma定义一致。该式为以秒计的bench写法；与论文逐步cost的尺度差异记录。gamma<1优化折扣异常时间，不宣称精确最小化未折扣时间。正常域、偏差归一化、窗口长度及尺度需与STAB论文逐项对照后冻结。

　　观测只提供决策前因果可得上下文，例如故障已发生/实际状态、已测负荷/发电变化。未来清除时刻、预定下一扰动、测试scenario答案禁止进入actor。特权真实事件上下文与可测估计上下文分开命名；若其他方法没有该信息，完整方法比较说明信息差异，观测消融用相同可用信息集合。

### 7.5 图GATv2-MAREDQ

　　只在主要baseline稳定后建设。保留物理图、局部/邻机特征和多critic；原文500回合、50步、batch256、学习率3e−4。图层/头、集成M、更新比、抽样数量、动作范围、reward权重、决策周期等缺项全部独立列出，命名GRAPH_MAREDQ_ADAPTED。当前固定可见图信息，不评价通信鲁棒性。

　　必要对照是相同信息条件下MLP-MAREDQ、GATv2单critic及GATv2-MAREDQ。物理拓扑变化可以作为电气scenario；图输入何时更新与哪些状态可用由ObservationSpec定义，不能利用不可得全图瞬态信息。

## 8. 两条比较轨道及训练协议

| 轨道 | 保持一致 | 可以保留的方法差异 | 结论范围 |
|---|---|---|---|
| METHOD | map、event、测试列表、物理约束、总调参资源与评价 | 原观测、reward、算法；动作/周期差异明确报告 | 完整方法在共同任务上的性能 |
| MODELING | 算法、信息可用集合、动作/周期、网络容量、训练集与预算 | 观测组织、reward、任务历史表达 | 建模组件的效果 |

　　MODELING首版采用MAPPO四组：原观测+tracking reward、STAB观测+tracking reward、原观测+STAB reward、STAB观测+STAB reward。tracking采用明确登记的Kang或Yang目标，二者分开命名；只给tracking加potential的对照可附加，用于区分基础目标与辅助shaping。所有方法共用安全条件和评价正常域。

　　原始方法控制周期0.1/0.2s、当前0.01s差异需要两套报告：原生周期METHOD，以及统一周期MODELING。预算同时记录联合物理步、agent transition、模拟秒、梯度更新数和墙钟资源。不能把相同episode数或10ms与200ms下相同step数视为相同交互量。

　　建议预检使用1个训练seed和少量case验证接口，正式主要比较至少5个训练seed；预检不作科学效果结论。训练预算、SAC warmup/更新比、PPO rollout、学习率调节、早停、checkpoint选择全部预先登记。固定参数搜索也使用同一训练/验证集和独立预算。

　　训练、验证、测试按scenario清单划分，未训练位置、幅度、拓扑和故障时长设为独立泛化组，不重复使用同一随机样本。随机seed本身不保证工况独立，按运行点与事件参数去重。验证选checkpoint，测试不选模型；测试性能下降不触发针对测试点续训。课程是训练配置，各方法使用共同课程，另设无课程消融，避免把课程收益全部归给reward。

## 9. 系统模块与执行语义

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

　　一个决策步内若发生事件，后端在事件时刻切分积分，不能等到下一RL步才施加。同刻清除故障和切线使用联合拓扑转换或明确定义的顺序，原生与快速实现一致。参数动作保持/滤波与物理步长独立；决策周期变化不隐式改变事件时间或滤波时间常数。

　　真正物理失败及有限任务期限为terminated；采样rollout边界和外部运行中断为truncated，bootstrap使用真实后继而非reset观测。持续任务若设置观测上限，TaskSpec明确其截断语义。invalid保存诊断，不作为正常RL失败样本继续训练。

　　快速后端对每个事件声明能力，不支持的case明确拒绝或使用native，不静默简化。恒Z变更、线路开断需要相应矩阵/拓扑缓存；恒PQ、SG或风场非线性动态需要新积分路径。缓存建立数值状态映射，不能在切换拓扑时重置电气储能状态。原生开环动作回放与真正原生闭环评估分别标记。

## 10. 配置与产物示例

　　以下是拟议schema示例，不是当前可执行命令。示例case采用已知39网31母线故障与0.1s命令持续，解除后观察30s；明确方法配置不属于scenario。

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

　　现有39稳态运行点尚未完成正式验收，因此示例operating_point_id当前不可执行。相同scenario可绑定KANG_PPO_ADAPTED、YANG_SAC_ADAPTED或MAPPO_STAB，各自MethodSpec记录不同obs/action/reward及训练配置。

　　建议新增目录如下，现有模型通过adapter接入，避免复制后参数漂移：

```text
vsg_bench/
  specs/              # typed dataclass配置、schema与版本
  maps/               # manifests、参数来源、初始化与Modelica生成
  events/             # 计划、组合、实际日志
  backends/           # native、39/118 adapter、后续混合网积分
  observations/       # paper、统一、STAB历史及上下文
  actions/            # 物理方程映射与限幅
  rewards/            # tracking、synchronization、STAB
  tasks/              # 正常域、失败、mask与终止
  algorithms/         # PPO、独立SAC、MAPPO、后续图方法
  evaluation/         # 冻结评估、精度校验、指标与边界扫描
  configs/            # maps、scenarios、methods、suites
  tests/              # 元件、事件、数值、RL语义、指标
outputs/vsg_bench/<run_id>/
  resolved_config.yaml
  provenance.json
  source_snapshot/
  checkpoints/
  scenario_results.jsonl
  event_log.jsonl
  signals/
  invalid_cases/
  aggregate.json
  report.md
```

　　provenance保存Git版本及dirty diff、模型/参数/输入哈希、软件版本、CPU/GPU、seed、精度、预算和原文补充假设。曲线保存实际f/θ/P/Q/V/I及applied参数，足以离线复算主要指标。首版不要求全部训练episode存储完整EMT轨迹，固定评估轨迹和失败诊断保留，训练存汇总与抽样。

## 11. 数值验证与实现验收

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

　　误差容差按信号与任务阈值设定，第一批验证后冻结；目前不凭空给统一百分比。边界附近若粗细步长改变成功标签，则标precision_sensitive并使用原生/高精度结果作最终判定。原生与fast使用不同物理假设时分别发布map或backend版本，不能借高吞吐掩盖模型变化。

## 12. 实施阶段与完成条件

| 阶段 | 实施内容 | 完成条件 |
|---|---|---|
| P0 规格冻结 | schema、任务正常域、事件时间、单位及baseline差异；论文缺项清单 | 第一批map/事件/指标可逐项追踪，无核心语义冲突 |
| P1 物理与指标 | 接入39/118；统一信号、短路、多节点恒Z阶跃与5s脉冲 | 无扰动与事件通过原生/fast验证，离线指标与标签一致 |
| P2 首批方法 | 原参数、调优固定、Kang式PPO、Yang式SAC、MAPPO建模插件 | 小预算预检通过；结果标为接口验证，未宣称性能排名 |
| P3 正式比较 | 共同scenario、5seed、验证选模、固定预算、故障网格 | 主要METHOD/MODELING表、失败诊断及高精度证据完整 |
| P4 小混合网 | 33-K2、16-Y4，负荷/孤岛/固定100ms故障 | 设备与初态验证、原指标与恢复指标均报告 |
| P5 39混合扩展 | 39-K5/Y8、SG/风场退出、短路后切线 | 混合动态后端验证，不以全VSG代替原设备构成 |
| P6 图与复杂事件 | 9-G4、弱网2/4/8、图消融、斜坡/重复/重接 | 缺项假设公开，事件与图可用信息一致 |

　　第一版完成范围为39-A10和118-A54，短路/负荷阶跃/有限脉冲，统一metric，固定参数、调优固定、Kang式PPO、Yang式SAC、MAPPO与STAB配置。传统自适应在取得完整方程后加入；图方法不阻塞第一版。丰富地图和混合机组列为明确后续阶段，不将整个文献目录一次性包装成已实现bench。

　　P0需解决的具体实施项包括：39稳态初始化方案、H/J/M及D/下垂转换、Kang critic/参数共享假设、Yang原表超参数及参数均值reward、各方法统一周期profile、研究安全阈值，以及事件拓扑缓存/非线性求解能力。这些属于下一步设计与验证事项，当前文档不等于已验收实现。

## 13. 论文与仓库依据

　　Kang：Enhancing frequency stability with decentralized adaptive control using multi-agent deep reinforcement learning of multi-VSGs，正文p7–11、图7–16；[DOI](https://doi.org/10.1016/j.ijepes.2025.111374)。Yang：A Distributed Dynamic Inertia-Droop Control Strategy Based on Multi-Agent Deep Reinforcement Learning for Multiple Paralleled VSGs，正文p5–13、图3/16/21；[DOI](https://doi.org/10.1109/TPWRS.2022.3221439)。图方法：Multi-Agent Graph Reinforcement Learning for Autonomous Cooperative Control Under Communication Failures，正文p4–6；[DOI](https://doi.org/10.1109/ICESEP70386.2026.11607972)。

　　细节证据：[四篇环境效果核查](/root/autodl-tmp/proj_elc/261008-100-vsg/reports/literature/2026-10-10_vsg_marl/四篇多智能体论文环境工况与效果对照.md)、[电气地图事件指标核查](/root/autodl-tmp/proj_elc/261008-100-vsg/reports/literature/2026-10-10_vsg_marl/Bench电气地图事件与指标规格.md)、[算法复现可行性](/root/autodl-tmp/proj_elc/261008-100-vsg/reports/literature/2026-10-10_vsg_marl/论文算法复现可行性评估.md)。上述旧文献记录含已排除的充电站分析，本规格为下一步实施范围的依据。

　　当前实现：[39 Modelica](/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/modelica/VSG39/Network.mo)、[39环境](/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/marl/fault_env.py)、[118说明](/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/ieee118/README.md)、[118模型清单](/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/ieee118/data/model_manifest.json)、[MAPPO](/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/marl/mappo.py)。STAB公式与观测以提供的Steady, as she goes论文为理论依据，正式实现需按原文状态历史、上下文和potential定义完成对应验证。

## 最新交付范围调整

　　后续按用户精简要求以vsg_bench/RELEASE_SCOPE.md为当前完成条件。保留核心39/118、事件、指标、基线、EnvPool及冻结评价链路；已实现的扩展地图保留并标注验证范围。Kundur、复杂负荷和故障、精细器件模型、额外图方法及大规模正式排名不再阻塞当前交付。
