from pathlib import Path
import json
import re

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE / 'outputs' / 'vsg_paper_comparison_20261010'
OUTPUT.mkdir(parents=True, exist_ok=True)

COLUMNS = [
    ('id', '编号'), ('short', '论文简称'), ('year', '发表年'), ('category', '方法分类'),
    ('algorithm', '算法'), ('network', '网络与母线节点数'), ('devices', 'VSG、机组与agent数量'),
    ('task', '扰动与执行任务'), ('goal', '任务目标与回合'), ('observation', '观测与状态表示'),
    ('action', '动作与执行接口'), ('clock', '决策时间尺度'), ('reward', '奖励设计'),
    ('time_cost', '时序代价与终止'), ('coordination', '多智能体与协作'),
    ('prior', '物理先验与结构约束'), ('curriculum', '课程学习与预训练'),
    ('distribution', '随机工况与泛化'), ('learning', '学习机制'), ('effect', '实验效果与对照'),
    ('execution', '执行平台与验证证据'), ('gaps', '定义缺项与比较边界'),
    ('title', '完整论文题名'), ('url', '原文URL'), ('local', '本地全文'), ('source', '证据页节与资料'),
]
ROWS = []


def add(id, short, category, algorithm, **fields):
    ROWS.append(dict(id=id, short=short, category=category, algorithm=algorithm, **fields))


A = 'A 单机在线参数'
B = 'B 多机学习协作'
C = 'C 结构化协调同步'
D = 'D 参数搜索部署'
E = 'E 功率与故障恢复'
F = 'F 非RL多机控制'

add('R01', '双参数 MADDPG', A, 'MADDPG',
    network='单VSG并网电路；母线总数未报告', devices='1台VSG；2名agent分别控制J、D',
    task='有功功率波动；主网0.1 Hz频率变化', goal='减小频差与功率振荡；回合终止未完整给出',
    observation='本机角频率/频率偏差及变化率；精确编码待核实',
    action='agent 1输出J∈[0.03,0.58]；agent 2输出D∈[12.16,30.4]，设置参数值',
    clock='训练描述40秒随机功率波动；物理步与RL更新周期未完整给出',
    reward='分段频差惩罚＋r_k=-5∫Δf dt；分段阈值0.005/0.02/0.05/0.08/0.1',
    time_cost='频差积分；积分发放时机、绝对值及失败done未明',
    coordination='集中训练、分散执行；联合critic协调同一台VSG的两参数',
    prior='参数范围来自动态响应分析；原有VSG控制环保留', curriculum='未报告课程学习',
    distribution='随机有功波动训练；功率变化和网侧频率变化测试',
    learning='各参数agent的actor/critic；MADDPG联合价值估计',
    effect='表4：最低频率49.909→49.938 Hz；恢复0.464→0.406秒，传统自适应为0.260秒。表5另一工况恢复0.140秒',
    execution='仿真波形与同文固定参数/自适应/DDPG对照；未确认硬件验证',
    gaps='参数agent不等于电网多节点agent；恢复时间并非所有工况最优', source='出版社§3–4、表4–5；相关工作与基线梳理.md')

add('R02', 'TD3 在线J/D', A, 'TD3',
    network='修改Banshee微网feeder 2；该控制案例母线总数未核实', devices='控制1台BESS-VSG；微网另含PV；1名agent',
    task='3秒有意孤岛；孤岛负荷变化；有功参考变化', goal='限制频差、RoCoF并缩短调节时间；保留二次控制',
    observation='s={频率F, df/dt, 时间步T}；RoCoF采用滤波导数',
    action='连续输出J、D参数值；完整数值边界需代码核查', clock='最多200回合，每回合最多100个agent步；完整物理/决策周期待核查',
    reward='-α(F-Fref)²-β(df/dt)²-ζST²；频率/RoCoF越界增大权重',
    time_cost='ST按进入稳定带并保持评价；逐步奖励发放方式未明',
    coordination='单机单agent；不存在物理多agent通信', prior='既有VSG与二次控制器；频率/RoCoF阈值',
    curriculum='未报告课程学习', distribution='功率参考、负荷、有意孤岛场景；奖励权重分别训练比较',
    learning='双critic、延迟actor更新、target平滑与经验回放',
    effect='同文比较固定/模糊/DDPG。过重ST可导致频差越界；只重频差/RoCoF可能维持高J/D、恢复慢。TD3展示折中改善',
    execution='MATLAB/Simulink＋Python；RTDS/RSCAD实时仿真验证',
    gaps='TD3和DDPG对照奖励不同，不能将全部差异归于算法；ST因果计算未齐', source='PDF§III–V；td3_2024.pdf')

add('R03', '未回稳成本 SAC', A, 'SAC',
    network='单VSG并网；母线总数未报告', devices='1台VSG；1名agent',
    task='有功参考阶跃、负荷增加、网侧频率变化', goal='减少功率/频率误差与回稳步数；成功后终止',
    observation='归一化功率误差、频率误差及两者变化率',
    action='固定基线偏移：J=J0+ΔJ，D=D0+ΔD；不累计到上一步', clock='RL/物理数值周期待核查；仿真测试为秒级扰动',
    reward='r=-c1 ep²-c2 eω²-c3+M·1[回稳]', time_cost='每个未回稳步骤固定成本-c3；回稳给M并结束；容差/保持时间缺项',
    coordination='单机单agent', prior='保留VSG环及动作幅值约束', curriculum='未报告课程学习',
    distribution='参考、负荷及网侧频率扰动；随机初态/测试划分不完整',
    learning='随机actor、双Q、熵正则、经验回放',
    effect='参考扰动：固定18.7%/0.35Hz/0.30s→SAC 0%/0.21Hz/0.12s；负荷扰动频差0.18→0.11Hz、恢复0.30→0.12s',
    execution='单机仿真；固定/自适应/模糊/DDPG/SAC同文比较',
    gaps='回稳终止不检验后续再失稳；未验证多机CCT', source='PDF§3–4、表2–3；sac2024.pdf')

add('R04', '故障分组 CG-PPO', D, 'PPO / CG-PPO',
    network='修改Kundur：10母线；NPCC：140母线', devices='Kundur 4台VSG，2个故障组agent；NPCC 48机含15台VSG，图示5组',
    task='线路三相接地故障；为固定故障条件搜索惯量组合', goal='提高完整轨迹TSI；最多10次搜索或首次负奖励结束',
    observation='故障条件c与当前参数的稳定性指标F(c)', action='每组控制相关VSG；每机选择默认或增大惯量，离散联合组合',
    clock='一个RL step=一次完整时域仿真，不是故障内控制更新',
    reward='TSI上升/不变/下降对应正/零/负；幅值随搜索步递减', time_cost='搜索步数影响奖励幅值；10步预算或首次负奖励终止',
    coordination='按故障组分配独立PPO；组内联合动作；不属每机局部actor',
    prior='故障电压跌落确定相关VSG分组、限制动作维度', curriculum='未报告逐级难度课程',
    distribution='Kundur故障时长0.05–0.2秒、负荷95%–105%；NPCC 0.03–0.13秒；1000故障评估',
    learning='PPO裁剪更新；20次训练统计训练成功判据',
    effect='1000故障平均TSI：Kundur默认/PPO/CG=23.07/32.44/37.12；NPCC=44.13/45.88/46.75。非CCT',
    execution='ANDES＋Tianshou；Kundur 1000回合平均43.3分钟；20轮训练统计',
    gaps='训练成功比例≠电网稳定率；360°TSI与案例90°失同步判据不一致', source='PDF§II–IV、pp4–7；huang2024.pdf')

add('R05', '分布式惯量下垂 SAC', B, '分布式SAC',
    network='修改Kundur（母线数待图核查）；2/4/8储能弱网；IEEE39：39母线', devices='Kundur 4台储能VSG、2风场；每参与VSG一名agent；弱网2/4/8台',
    task='负荷/风电扰动、通信中断/延迟；另展示100ms三相短路', goal='频率一致性与平均参数调整成本；10秒回合',
    observation='本机支持功率、频差/RoCoF；邻机频差/RoCoF；失联量置零',
    action='固定基线H/D偏移；四储能案例ΔH[-100,300]、ΔD[-200,600]', clock='0.2秒决策；10秒回合、50动作步；物理积分周期未报告',
    reward='频率相对局部均值平方成本＋平均ΔH/ΔD负平方；权重100/1/1',
    time_cost='逐步一致性/调整成本；未定义仓库式失步done或末段回稳',
    coordination='每VSG独立actor/critic/replay；邻机通信；平均参数需估计器或运营方广播',
    prior='预设VSG模型、邻接图、平均参数估计假设', curriculum='未报告课程学习',
    distribution='100随机扰动/断链训练、50测试；延迟未入训练；坏数据只有适用性讨论',
    learning='局部SAC随机策略和熵正则；各自经验池',
    effect='50场景频差平方离散累计：无控制-15.20、自适应-12.93、SAC-8.04；0.2s延迟降至-9.53。两储能案例集中SAC略好',
    execution='MATLAB/Simulink＋PyTorch；多规模/未训练场景数值测试；无HIL报告',
    gaps='一致性不等于额定频率恢复；离散累计未乘dt，不能当连续积分', source='PDF§III–IV、pp5–13；yang2023_attached.txt')

add('R06', '多VSG共享奖励 PPO', B, '多agent PPO',
    network='IEEE33：33母线；IEEE39：39母线', devices='33节点2台10MVA ESS-VSG；39节点5台30MVA VSG；每VSG一名agent',
    task='5MW负荷阶跃、孤岛化、0.1秒单相接地；未训练联络线；39节点300MW阶跃',
    goal='降低频差与RoCoF；4秒训练回合；不保证回到额定频率',
    observation='本机母线频率、RoCoF、当前时间', action='绝对H/D参数；H[0.2,10]、D[1,150]',
    clock='每0.1秒调参；4秒训练回合', reward='各机-αi(fi-fref)²-5·RoCoFi²；α按频差0.1/0.2/0.3Hz分段100/1000/1500/2000；全机求和广播',
    time_cost='物理奖励未含ST；训练停止用最近50回合平均回报变化<1%，不是物理done',
    coordination='每机PPO＋全局共享奖励；集中全状态critic/actor共享未确认',
    prior='动作范围、已有有功环与频差阈值', curriculum='未报告课程学习',
    distribution='初始负荷0.9–1.1pu；负荷/孤岛/故障训练；新增拓扑验证',
    learning='PPO裁剪；3–256–256–256–2网络；学习率0.0003、clip0.2',
    effect='作者结论：相对固定参数平均频率谷值改善约0.103Hz、RoCoF降低约0.78Hz/s；平均统计分母/误差区间未给',
    execution='PSCAD/EMTDC＋Python联合仿真；RTDS为未来工作',
    gaps='共享奖励不能自动等同MAPPO集中critic；未扫描CCT', source='PDF§3.3–4、pp7–11；kang2025_attached.txt')

add('R07', '实时惯量 Q-learning', A, 'Tabular Q-learning',
    network='两区四机；母线数待图核查', devices='4机中1台synchronverter、3台SG；1名agent',
    task='不同端位置的线路故障；随机三相/接地/短路/线路退出', goal='频率响应与工程方向；测试CCT和稳定比例',
    observation='频差与角加速度各5档，共25状态；正负档与绝对值文字不一致',
    action='只调J，候选[1/3,2/3,1,3/2,3]×J；乘法基准未完全明确',
    clock='每0.1秒在同一次物理轨迹中决策；5000训练回合',
    reward='-|ω-ωn|＋动作成本Pc＋工程方向成本Pe；非保持-2，违规则-10',
    time_cost='逐步频差和动作成本；机间2π描述失稳，训练done未明',
    coordination='单VSM单agent；另有一次固定参数整定对照',
    prior='加速阶段偏好较大J、减速阶段偏好较小J', curriculum='未报告课程学习',
    distribution='随机故障类型/位置；持续时间正态均值0.2秒、标准差0.1秒',
    learning='Q表学习率0.1、折扣0.8；离散状态/动作',
    effect='13→101故障CCT 0.22→0.36s；3→101为0.76→0.81s。三相稳定44.73%→49.74%（+5.01百分点）；部分固定整定更优',
    execution='两区四机数值时域仿真；故障期间线路导纳置零；未报告HIL',
    gaps='负持续时间处理/样本总数、倍率基准及done缺项；只调一台机', source='PDF§III–IV、表II–III；liu2020_attached.txt')

add('R08', 'A2C 故障前预防控制', D, 'A2C',
    network='单SG+VSG系统；4母线4机；NPCC：140母线', devices='按案例控制1/2/3台VSG；NPCC两案例各控制1台；集中参数策略',
    task='在故障前运行点选择参数，再执行短路暂态；TSI/FE训练、CCT验证',
    goal='提高故障后稳定裕量；一次完整仿真反馈', observation='故障前运行点p',
    action='集中设置VSG惯量、阻尼及P/Q给定；包含运行点/功率权限',
    clock='一次交互=完整暂态仿真；故障前部署，不是故障内10ms更新',
    reward='候选CCT、TSI或-ΣEf；Ef=|∫(Pm-Pe)dt|，绝对值在积分外',
    time_cost='轨迹级评价；最近10回合稳定率触发课程；训练最多1000回合',
    coordination='集中参数选择；不属一机一agent在线协作', prior='运行点、VSG模型与完整暂态评价',
    curriculum='自适应课程：最近10回合稳定比例>70%，提高故障持续时间',
    distribution='不同运行点/故障持续难度、不同控制VSG配置和系统规模',
    learning='A2C；TSI/FE代理奖励减少CCT重复扫描成本',
    effect='NPCC两案例CCT 0.145→0.233s、0.238→0.378s；FE/TSI优劣随场景变化；部分小系统表内达到3.00s',
    execution='ANDES＋Gym/Stable-Baselines数值仿真；未报告HIL',
    gaps='3.00s是否扫描上限未解释；结果同时涉及J/D/P/Q权限', source='PDF§II–IV、表I–III；huang2023_decoded.txt')

add('R09', 'HALSTM-SAC 功率控制', E, 'HALSTM-SAC',
    network='修改IEEE14：14母线', devices='4台SG、2台GFM/GFL VSM；集中单策略',
    task='PQ母线0.2–0.5pu负荷突增；验证含Line13退出；主要非短路任务',
    goal='转速/相角响应与恢复标称频率；20秒回合', observation='各SG/VSM转速、转角与COI相角；HALSTM时序编码',
    action='SG的AGC、VSM有功参考，极端情况下可选减载；不调J/D',
    clock='仿真步长1/30秒；2–20秒间等间隔执行20次动作',
    reward='同步转速偏差平方＋相对COI角差平方＋动作平方负成本；角差≥2π给-Mp',
    time_cost='逐步状态/动作成本；角越界是否立即done、回稳门槛未完整定义',
    coordination='集中全机信息与联合功率动作；不是局部参数actor',
    prior='COI参考、VSM/SG模型；保持既有控制器并增加功率信号', curriculum='未报告课程学习',
    distribution='200扰动场景/200回合；8个PQ母线训练、3个验证；6轮独立训练曲线',
    learning='SAC＋HALSTM时序特征；γ0.99、软更新0.005、batch16',
    effect='轻扰动droop约2s、DRL约8s恢复；较大扰动DRL约10–11s回到额定，droop残留频偏。作者承认小扰动过调',
    execution='ANDES＋PyTorch＋Gym仿真；6轮统计仅训练曲线',
    gaps='表中残留频偏“失稳”≠功角滑移；窗口/限幅/权重/减载实际启用未齐', source='PDF§III–IV、表I–II；ye2025_attached.txt')

add('E01', '分布式计算 DDPG', A, '文中DDPG（分布式梯度）',
    network='修改IEEE14：14母线', devices='1台IBDG-VSG；SG数量见图；1个物理策略、4个训练计算单元',
    task='20秒加入0.7MW负荷；参考有功0.7→0.5pu；随机负荷/参考训练',
    goal='减小频差/RoCoF及功率误差；无二次频率恢复环', observation='本机Pout、ω、dω/dt',
    action='连续惯量H̃与阻尼D̃；数值边界缺项', clock='350回合；表中𝔗=0.001，具体物理/学习时钟语义未齐',
    reward='频差绝对值分段成本、|RoCoF|、|P-Pref|；频差越界常数1000重罚；三项权重1/3',
    time_cost='响应误差的长期累计；无独立未回稳常数成本；done未齐',
    coordination='4计算单元共享replay并混合/平均actor和critic参数；非4台VSG的MARL',
    prior='VSG本机参数接口、频差0.8Hz上限', curriculum='未报告课程学习',
    distribution='负荷0.2–1.4MW、参考0.5–1.8MW随机变化；功率参考/负荷测试',
    learning='连续actor-critic；分布式随机梯度；γ0.9、软更新0.001',
    effect='0.7MW负荷测试频差峰值0.42Hz，低于0.8Hz门槛；训练31h23m，对照单计算DPG 68h17m。保留稳态频偏',
    execution='MATLAB/Simulink；改进IEEE14数值仿真',
    gaps='训练计算加速不代表物理协作；动作范围、回合/终止未完整', source='PDF§II–IV、表I；papers/76712.pdf')

add('E02', '孤岛单机 DDPG', A, 'DDPG',
    network='单机孤岛电路；母线总数未报告', devices='1台VSG；1名agent',
    task='6秒1500kW负荷变化；12000/14000/16000kW工况', goal='改善频率响应；给定仿真时长结束，物理done未报告',
    observation='P/Q/ω多下标向量；n含义未明，输入维度未完整', action='连续J/D参数值；动作数值边界未报告',
    clock='正文10秒/5ms；表格8秒/0.5ms，原文冲突；700回合',
    reward='仅给折扣回报定义，未给物理即时奖励函数', time_cost='未报告独立时间成本或回稳奖励；成功/失败条件缺项',
    coordination='单机一个DDPG；多下标不能推出多物理agent', prior='单机VSG有功环＋固定无功下垂',
    curriculum='未报告课程学习', distribution='训练称随机扰动但分布未给；多负载工况验证',
    learning='actor/critic及target软更新；网络与训练超参数缺项',
    effect='作者恢复0.448s，另两方法0.632/0.818s；DDPG频差0.035Hz；恢复容差未给',
    execution='MATLAB/Simulink单机仿真；固定/自适应/DDPG比较',
    gaps='奖励缺失、时间冲突、动作边界未齐；无CCT', source='PDF§3–4、表1；papers2/1-s2.0-S2352484722003948-main.pdf')

add('E03', '离散组合 DQN', A, 'DQN',
    network='单VSG并网电路；非明确IEEE节点系统，母线总数未报告', devices='1台100kW VSG；1名agent',
    task='1秒有功负载变化；比较功率与频率波形', goal='跟踪P/Q及额定频率；每回合5000步',
    observation='idq、vdq、Δω、ΔP；按dq展开通常6个标量，原文未列张量维度',
    action='离散J×Dp候选组合；候选/边界/数量未报告；Dp在有功环下垂/阻尼位置',
    clock='300回合×5000步；sample time 50μs，物理/学习角色未区分；测试图到1.5秒',
    reward='R=-∫(|Pref-P|+|Qref-Q|)dt-λ∫|ωref-ω|dt',
    time_cost='误差积分上下限、逐步发放及λ未给；提前终止未明',
    coordination='单机单DQN；未定义多机扩展', prior='既有电压/电流/PWM环和J/Dp候选范围',
    curriculum='未报告课程学习', distribution='训练扰动分布/幅度未给；负载阶跃验证',
    learning='evaluation/target Q网络；MATLAB RL Designer；hidden25、lr0.001、γ0.85',
    effect='图6相对固定VSG展示功率/频率超调与恢复改善；没有数值指标表',
    execution='MATLAB/Simulink；无HIL/短路CCT证据',
    gaps='离散列表、积分实现、训练/测试时域衔接缺项', source='PDF§III–IV、表I–II；papers2/Deep_Q-Network_based_Adaptive_Robustness_Parameters_for_Virtual_Synchronous_Generator.pdf')

add('E04', '变网况三参数 TD3', A, 'TD3',
    network='单VSG＋外网/PCC/本地负荷；母线总数未报告', devices='1台65kVA VSG；1名agent',
    task='IM/GCM切换；SCR3/15与X/R1/3；MATLAB 4/8秒切换、RTDS 2/12秒切换',
    goal='频差/RoCoF、调节时间和无功动态；保留预同步与IM二次电压控制',
    observation='fvsg、fref、df/dt、Qref、Qvsg；未显式列网强/模式标签',
    action='J[0.6,10]、D[40,280]、无功环K[3,10]绝对参数值', clock='2000回合×2000步；物理积分/决策周期未报告',
    reward='原式-α(f-fref)-β(df/dt)-γST-ζQdev；IM/GCM分模式权重；偏差幅值语义待核查',
    time_cost='ST成本，在线评价/发放未明；超频是否隔离并done未给',
    coordination='单VSG一个TD3；多agent列未来工作',
    prior='预同步PI、虚拟阻抗、既有APL/RPL及IM电压控制', curriculum='未报告课程学习',
    distribution='负荷/参考/网强及模式变化；训练采样分布与测试划分不完整',
    learning='双critic、延迟actor；buffer2e6、batch400、γ0.995；actor5–64–32–3',
    effect='一个RTDS弱网案例频差约0.1→0.05Hz，RoCoF1.1→0.6Hz/s；部分人工参数超调更好而TD3恢复更快',
    execution='MATLAB RL Toolbox/Simulink；RTDS导入动作/增益，实时actor推理未确认',
    gaps='三维权限含K；带符号奖励、ST、时钟、done缺项；未测CCT', source='PDF§III–IV、表I–III；papers2/A_Data-Driven_Adaptive_Control_Approach_for_Enhancing_the_Dynamic_Response_of_VSGs_in_Varying_Grid_Conditions.pdf')

add('E05', '集中 PINN-DDPG', D, 'PI-DDPG',
    network='修改IEEE39：39母线；WECC：179母线', devices='39节点3/8/5台VSG三案例（其余7/2/5SG）；集中一个actor；179节点机组配置待核查',
    task='短路暂态/功角稳定参数优化；不同VSG配置与高负荷；分钟级部署说明',
    goal='TSI、频率及有功精度；即时/终端奖励文字不一致',
    observation='所有机组Pe/δ/ω、母线V/θ/Pd/Qd、1秒内5点；PINN预测作为辅助',
    action='集中输出所有VSG的J/D参数值；完整范围及执行时钟待澄清',
    clock='部署例5–15分钟更新；与仿真RL步关系未明；15000训练计数比较',
    reward='TSI＋频率/功率绝对误差＋成功/失败常数；外层γ=-0.1与失败-c1使失败项为+20',
    time_cost='TSI轨迹级评价；§3即时奖励与§4.5仅终端状态冲突；done未齐',
    coordination='集中全状态actor统一输出多机参数，分发本地控制器',
    prior='PINN以摆动方程物理损失约束功角趋势', curriculum='未报告明确课程学习',
    distribution='故障位置、清除时间、VSG比例与高负荷；训练测试分布不完整',
    learning='DDPG＋PINN辅助/物理损失；集中actor/critic',
    effect='15000计数：Case2 PI/DDPG/SAC成功97.50/48.13/96.25%；Case1为60.41/38.71/64.22%，SAC更高；Case3 PI与SAC99.38%',
    execution='IEEE39/WECC179数值仿真；官方v4全文',
    gaps='奖励符号与发放冲突；分钟部署不能当10ms在线；成功率定义/统计缺项', source='PDF§3–4、表2；papers/electronics-14-03503-v4.pdf')

add('E06', '模糊指导 SAC', A, 'ISAC / SAC',
    network='单机并网电路；母线总数未报告', devices='1台VSG；1名agent；两/三参数对照',
    task='加/减10kW负荷；0→10kW有功参考；网侧相位下降8°',
    goal='减少频率/功率偏差，协调J/D/有功下垂，平滑动作',
    observation='归一化ep/eω及导数＋5维模糊隶属度；9维特征',
    action='J=J0+ΔJ、D=D0+ΔD、Dp=Dp0+ΔDp；基线偏移；设计范围J(0.20,0.59)、D(13,25.3)、Dp(2550,6850)',
    clock='隶属度滤波0.05s；RL采样周期/总回合数未报告，回报约100回合后稳定',
    reward='负绝对频率/功率误差＋动作与专家方向余弦一致性＋-rΔa||at-at-1||2；PDF确认',
    time_cost='动作平滑为负L2范数；成功/失败和回稳保持条件未明',
    coordination='同机三参数协同；没有物理多agent通信',
    prior='五个瞬态区、模糊隶属度＋专家方向矩阵；保留内环', curriculum='未报告课程学习；模糊瞬态区不是训练课程',
    distribution='负荷/参考/相位三类测试；重复次数及种子未给',
    learning='随机SAC、双Q；batch128、buffer1e5、lr3e-4、γ0.99、soft0.01',
    effect='负荷：SAC2P频差0.081±0.008→ISAC3P 0.058±0.003Hz，恢复0.31→0.27s；参考超调1.739→0.447kW；相位工况功率波动未改善',
    execution='MATLAB/Simulink单机仿真；表6–8均值±标准差，重复次数未给',
    gaps='三参数增权限；模糊观测与方向奖励未单独隔离；零方向归一化、权重、done缺项', source='PDF§2–4、表5–8；synthesis/rl_publisher_sources/E06.pdf')

add('E07', '异构目标 pinning', C, 'Q-learning＋pinning',
    network='三并联VSG微网；改进IEEE34：34母线；基础微网母线总数未明', devices='基础3VSG与有限容量SG外网；A1–A4映射文字有冲突；另有VSG7接入案例',
    task='负荷变化、VSG退出/新增、异构参数匹配；HIL验证', goal='减小频差与功率振荡；目标生成后匹配协调',
    observation='惯量控制：|dω/dt|；阻尼控制：|Δω|，分别离散分箱',
    action='J/D离散11项选择产生目标，按ki比例分配，再经pinning补偿累计执行；负候选到正目标转换未明',
    clock='单机预学习后多机适应；控制更新周期未报告',
    reward='rJ=-μ·||dω/dt|-J|，rD=-δ·||Δω|-D|；负系数与外层负号产生惩罚方向疑点',
    time_cost='阶段误差进入ε邻域；完成条件总有功=负荷、频率=PCC频率；数值容差缺项',
    coordination='少数pinning节点输入目标；邻接矩阵协调各机；不是每机独立深度RL策略',
    prior='Ji/Jj=Di/Dj=ki/kj；容量允许标识；Jmax=5、Dmax=15',
    curriculum='阶段难度推进：单机无限母线预训练±0.3pu；200回合后±0.6pu；再适应多机',
    distribution='随机预训练负荷；机组退出/拓扑扩展/IEEE34与HIL测试',
    learning='Q表与ε-greedy；单机预学习、多机继续更新；表状态/动作数冲突',
    effect='场景D相对DDPG最大频差减少81.8%、恢复时间减少72.8%；原文有SAC对照及HIL，不含CCT',
    execution='MATLAB/Simulink＋HIL平台；多机/拓扑变化测试',
    gaps='分箱含负值却定义绝对值；动作数/奖励符号/节点映射/时钟需澄清', source='PDF§III–V、pp5–14；papers/Reinforcement_Learning-Based_Virtual_Inertia_Pinning_Control_for_Heterogeneous_VSGs.pdf')

add('E08', '图 GATv2-MAREDQ', B, 'GATv2＋MAREDQ',
    network='改进IEEE9：9母线', devices='4台储能VSG；4名agent；其他机组数未报告',
    task='随机负荷位置/幅度＋通信中断；9秒负荷阶跃测试', goal='频率一致性与平均参数调整成本',
    observation='本机ΔP/频差/RoCoF＋邻机频差/RoCoF；失联置零；GATv2物理图特征拼接',
    action='固定基线偏移H=HB+ΔH，D=DB+ΔD；D是下垂；数值边界未给',
    clock='500回合×50步；决策与物理周期未报告',
    reward='局部频率一致性平方成本＋平均ΔH/HB、ΔD/DB负平方',
    time_cost='固定50步截断；失稳/回稳终止规则未给',
    coordination='每机actor＋M个critic；物理图GATv2多头融合；通信标识编码需核实',
    prior='物理电网拓扑；图特征用于补偿失联信息', curriculum='未报告课程学习',
    distribution='100随机扰动/中断数据训练；独立测试数量与种子未给',
    learning='REDQ集成：每步G轮critic、随机2目标取最小、actor用M均值＋熵；lr3e-4、batch256',
    effect='图形展示通信失败下频率/功率改善；没有完整数值效果表；训练回报约200回合后稳定',
    execution='改进IEEE9数值仿真；对照同时改变控制与通信条件',
    gaps='M/G/权重/动作范围/时钟缺项；图输入在断链下可达性未明；无CCT', source='PDF§II–IV、表I；papers/Multi-Agent_Graph_Reinforcement_Learning_for_Autonomous_Cooperative_Control_Under_Communication_Failures.pdf')

add('E09', '故障后 SD2-SFCL', E, 'SD2',
    network='自建多VSG系统：8个PCC、8条连接线；不等同标准IEEE8，母线总数按图核查', devices='3台VSG＋R-SFCL；集中1名agent；其余机组按原图记录',
    task='三相金属/非金属故障；故障中SFCL限流、清除后RL调参恢复', goal='保持功角同步、电流≤2pu，恢复额定功率/原惯量',
    observation='所有VSG Pe/I/ω/δ标准化历史矩阵；CNN＋注意力GRU',
    action='联合ΔPref∈[-0.5,0.5]额定比例、ΔJ∈[-1,1]基线比例；J∈[0,2Jnom]；不调D',
    clock='RL 10ms；电气积分10μs；最大6秒；3000回合',
    reward='频差/功率缺额/动作变化/累计有效调整次数负成本＋成功奖励；角差360°或电流>2pu给-1500',
    time_cost='回稳、功率=额定且ΔJ=0成功；失步/过流/超时终止；360°边界≥/>文字差异',
    coordination='集中全机历史与联合动作；不是局部MARL', prior='R-SFCL硬件＋摆动/能量分析；电流安全限制',
    curriculum='未报告课程学习', distribution='384故障中156原系统失稳，选80训练；未训练持续时间/位置/运行点各24场景测试',
    learning='softmax Bellman＋重要性采样；online/target actor/critic；γ0.93、batch64',
    effect='某未训练故障时长：对CL-DDPG功角偏差少34.9%、超频时间少11.8%、功率缺额7.4→4.1kW；硬件与功率权限共同参与',
    execution='MATLAB/Simulink＋PyTorch/Engine；5次训练曲线均值/标准差',
    gaps='历史窗口/容差/开始时刻缺项；零惯量边界；SFCL不可与无硬件J/D公平混比', source='PDF§III–IV、表I–VI；papers/Investigation_on_Transient_Stability_Enhancement_of_Multi-VSG_System_Incorporating_Resistive_SFCLs_Based_on_Deep_Reinforcement_Learning.pdf')

add('E10', '充电站能力 MA-SAC', B, 'MA-SAC＋惯量律',
    network='IEEE39：39母线；31/33/36/39母线置换充电站VSG', devices='4台充电站VSG；4名agent；双向环通信',
    task='负荷扰动、EV调频能力变化、站2–3断链；节点25增载100MW示例',
    goal='减少站间频差与响应功率振荡；保留能力约束一次调频',
    observation='本站功率指令，本站/邻站发电及负载能力、频差、频率导数',
    action='每邻边kij∈[0,6e5]；经Ji=Ji0+Σkijbij(ωi-ωj)·ωdot_i生成J；无D动作',
    clock='0.2秒决策；5.4秒回合/27步；1800回合',
    reward='-qΣ邻站(Δωi-Δωj)²，q=4e7；无独立绝对频差/动作成本',
    time_cost='回合固定长度；成功/失步done未给；不显式优化CCT',
    coordination='每站一agent、CTDE表述；critic联合输入未明；邻接边权重协作',
    prior='EV可用能力聚合、分段droop与功率限额；解析惯量反馈律', curriculum='未报告课程学习',
    distribution='200场景150训练/50测试；±1MW扰动、24能力配置、2–3链路10%中断；100MW示例幅值另列',
    learning='SAC熵正则；actor/critic4/3层×256；lr1e-3、γ0.99、batch128',
    effect='完整通信对固定k物理策略：一致性积分38.316e-4→19.109e-4 Hz²·s，功率指数35.287e-1→28.068e-1 MW·s；断链亦改善',
    execution='IEEE39数值仿真；未验证电池寿命或硬件；官方表3尺度已核查',
    gaps='表头单位尺度与正文冲突；critic/限幅/done未齐；一致性不等于额定恢复', source='PDF§2–5、表1–3；synthesis/rl_publisher_sources/E10.pdf')

add('E11', '有功共享 TD3', E, '集中TD3',
    network='两逆变器孤岛并联微网；母线总数未报告', devices='2台VSG逆变器；1名集中agent；总6000kVA、等容量或4000:2000kVA',
    task='不同馈线阻抗；负荷递增；等容量与2:1异容量有功共享',
    goal='额定频率恢复＋按容量共享有功；J/D固定', observation='两机频率Fi/Fj与Pout_i/Pout_j',
    action='两维Pref_i/Pref_j进入有功环；J=3.5e-5、D=0.45固定',
    clock='各1500回合；RL/物理周期、每回合步数未报告；测试约0–5秒',
    reward='频差及积分＋共享有功误差及积分＋P1/Σ其余P的比值成本',
    time_cost='误差积分发放、阈值分支和done未明',
    coordination='一个actor接收两机信息并输出两机功率；非MARL',
    prior='VSG有功环、容量份额目标Pexp=Ppcc·Si/ΣS', curriculum='未报告课程学习',
    distribution='分别训练等容量与2:1策略；初态/随机负荷分布/测试划分未给',
    learning='TD3双critic＋target；actor lr1e-4、critic2e-4、buffer2e6',
    effect='对传统APL和PI-VSG，图示兼顾频率恢复与共享；异容量目标2:1，图中共享误差5%参考线',
    execution='MATLAB/Simulink；每组训练约3.5小时；未报告硬件验证',
    gaps='actor输出1vs动作2、critic输入2vs观测4；奖励k索引/功率比值分段冲突', source='PDF§III–IV、表I；papers2/Simultaneous_Frequency_Regulation_and_Active_Power_Sharing_in_Islanded_Microgrid_Using_Deep_Reinforcement_Learning.pdf')

add('E12', '无功共享 TD3', E, '集中TD3',
    network='两逆变器孤岛并联微网；母线总数未报告', devices='2台VSG逆变器；1名集中agent；6000kVA、等容量/2:1',
    task='馈线失配、2秒切入TD3、4秒增载/6秒减载',
    goal='端电压边界±0.15pu＋容量比例无功共享；J/D固定', observation='vd1/vd2与Qout1/Qout2',
    action='两维Qref1/Qref2进入无功环；tanh后缩放，表只给一个范围2.5e6',
    clock='agent采样10ms；各1500回合；每回合步数数值未给',
    reward='电压绝对误差＋无功共享误差及积分＋Q1/Σ其余Q比值成本；越界大权重',
    time_cost='积分上下限、逐步更新及物理done未给',
    coordination='单个集中TD3控制两机无功；未来工作才扩展多agent',
    prior='固定VSG有功环与容量分配目标；电压边界', curriculum='未报告课程学习',
    distribution='等容量/2:1各训练；馈线不同、负荷增减；随机分布未明',
    learning='TD3；actor4–128–64–2；γ0.99、batch64、buffer2e6',
    effect='对传统无功droop，所示两机共享误差<1%；展示电压、无功与环流；未测CCT',
    execution='MATLAB/Simulink；单组训练约3小时；无硬件报告',
    gaps='critic正文/表结构冲突；比值/权重符号/限幅下界/done缺项', source='PDF§III–V、表I–II；papers2/Addressing_Reactive_Power_Sharing_in_Parallel_Inverter_Islanded_Microgrid_Through_Deep_Reinforcement_Learning.pdf')

add('E13', '稳定神经动力学 DSC', C, 'DDPG＋Lyapunov投影',
    network='单构网变流器并网模型；母线总数未报告', devices='1台GFM变流器；1个策略；二维内部动力学',
    task='1pu负荷下降；主网频率下降0.1Hz；有功参考0→0.5pu',
    goal='同步与有功跟踪；稳定性限单机可行平衡点局部域',
    observation='x1=arcsin(P/a)-arcsin(P*/a)；内部积分x2；a依赖电压和线路电抗',
    action='u=f1(x)生成频率偏移ω=ω*+u；f2更新x2；训练整个向量场，非J/D调参',
    clock='1/30秒采样；100回合×300步=每回合10秒（由参数推得）',
    reward='-w1(P-P*)²-w2(ω-ω*)²', time_cost='固定K步；无独立ST、成功/安全done',
    coordination='单机一策略；不使用物理多agent通信',
    prior='Lyapunov梯度投影使Wdot≤-αW；单机功角模型与内部积分结构',
    curriculum='未报告课程学习', distribution='P*随机[-0.8,0.8]pu、负荷扰动[-1,1]pu；具体分布未给',
    learning='DDPG优化动力学；buffer128、critic lr1e-4、向量场lr1e-5；target实现未完整',
    effect='所示频差峰值0.209/0.222Hz；功率IAE droop0.190、DSC0.197，非全指标占优',
    execution='单机数值仿真；对droop/VSG/SAC/无结构DDPG',
    gaps='反正弦域、投影零分母、局部域/Euler离散；网络/权重/γ未给；bootstrap原式当前状态', source='PDFpp2–3、算法1；papers2/Deep Synchronization Control of Grid-Forming Converters_ A Reinforcement Learning Approach.pdf')

add('E14', 'PLDI及三阶段协调', F, '非RL：BMI＋阶段控制',
    network='两区四机（母线数待图核查）；三VSG微网（母线数未明）', devices='四机案例bus2/4两SG置换VSG；微网3VSG；无RL agent',
    task='2%机械转矩阶跃；三VSG负荷8→18kW再恢复',
    goal='离线模态阻尼改善；在线规划最短振荡/恢复过程',
    observation='离线全网线性化/不确定顶点；在线功率、电压、频率及全网潮流/PMU',
    action='离线联合固定J/D；在线三阶段J/D，阶段1/3 D=0、阶段3负J，最终恢复额定',
    clock='离线BMI path-following；功率触发后三阶段切换；完整周期/估计延迟未给',
    reward='不适用：非RL；模型优化目标及稳定矩阵约束',
    time_cost='规划Tosc、阶段T1/T2；无RL episode',
    coordination='系统级模型整定＋全网下一稳态预测；本机执行阶段律',
    prior='PLDI、D-stability阻尼扇区、BMI；Newton-Raphson/PQ稳态估计',
    curriculum='不适用：非RL', distribution='不确定运行点顶点、小转矩/负荷阶跃；无RL随机训练',
    learning='不适用：BMI求解与解析律；无网络、replay或训练回合',
    effect='原区域模态阻尼比0.0341→设计目标>0.05；三机作者报告调节<0.01s、总瞬态<0.05s；含负惯量权限',
    execution='数值模态分析；RSCAD/RTDS＋FPGA/DSP验证',
    gaps='负J/D=0超出常见正参数权限；求解规格/估计延迟/阶段符号时段冲突；无CCT', source='PDF§2–4、pp2–15；synthesis/non_rl_sources/E14.pdf')

add('E15', '邻机频率惯量反馈', F, '非RL：邻接反馈律',
    network='自建五VSG孤岛并联系统；母线总数未明确，不以5台机当5母线', devices='5台VSG；5个本地控制器；无RL agent',
    task='负荷接入/切除；0/25/50ms通信延迟',
    goal='减少功率/频率振荡；D与有功下垂固定，不恢复额定50Hz',
    observation='本机ω和RoCoF符号＋邻机频率算术平均',
    action='Jeff=J+Jx(ω-邻机均频)sign(ωdot)；只调J；D=10固定、增益150预设',
    clock='代数反馈；物理积分/控制更新周期未给；25/50ms是通信延迟',
    reward='不适用：非RL；无学习奖励', time_cost='振荡持续时间作为指标，无RL回合或done',
    coordination='每机邻接通信，本地执行；无需中央节点',
    prior='解析惯量方向反馈＋Lyapunov/小信号模型；本机/邻机一致性',
    curriculum='不适用：非RL', distribution='多次负荷变化/延迟测试；无训练集',
    learning='不适用：固定反馈增益，没有训练优化器',
    effect='功率超调3.6%→2%、振荡1.07→0.67s；频率振荡0.8→0.39s、稳态49.801Hz；50ms延迟恶化',
    execution='MATLAB/Simulink R2022a五机数值仿真',
    gaps='惯量下限、滤波/符号切换、失联处理/时钟缺项；表4百分比算术差异；无CCT', source='PDF§3–5、表3–4；synthesis/non_rl_sources/E15.pdf')

report = (BASE / 'VSG强化学习控制领域报告.md').read_text()
refs = {}
for line in report.splitlines():
    match = re.match(r'^\| ((?:R|E)\d\d) \| \[(.*?)\]\((.*?)\)，(\d{4}).*? \| \[(.*?)\]\(<?(.*?)>?\) \|$', line)
    if match:
        id, title, url, year, _, local = match.groups()
        refs[id] = dict(title=title, url=url, year=int(year), local=str((BASE / local.rstrip('>')).resolve()))
assert len(refs) == 24, len(refs)
for row in ROWS:
    row.update(refs[row['id']])
    row['local'] = str(Path(row['local']))
    assert Path(row['local']).exists(), row['local']
    assert set(row) == {key for key, _ in COLUMNS}, (row['id'], set(row))
assert len(ROWS) == len({row['id'] for row in ROWS}) == 24


def integrate_network_checks():
    for name in ['network_counts_R.json', 'network_counts_extra.json']:
        path = BASE / 'synthesis' / name
        if not path.exists():
            continue
        by_id = {row['id']: row for row in ROWS}
        for check in json.loads(path.read_text()):
            if check['id'] in by_id:
                row = by_id[check['id']]
                row['network'] = check['systems']
                row['devices'] = check['devices'] + '；' + check['agents']
                if check.get('uncertainty'):
                    row['gaps'] += '；节点核查：' + check['uncertainty']
                row['source'] += '；网络核查：' + check['source']


integrate_network_checks()
(OUTPUT / 'paper_comparison_data.json').write_text(json.dumps({'columns': COLUMNS, 'rows': ROWS}, ensure_ascii=False, indent=2))
print(f'已整理 {len(ROWS)} 篇论文、{len(COLUMNS)} 个字段：{OUTPUT}')


def create_workbook():
    # 用户已明确授权 openpyxl 备用生成方式。
    from openpyxl import Workbook, load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.table import Table, TableStyleInfo
    from openpyxl.chart import BarChart, Reference
    from openpyxl.chart.data_source import NumData, NumVal
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.workbook.properties import CalcProperties
    from openpyxl.utils import get_column_letter
    from collections import Counter
    import math
    import zipfile
    import xml.etree.ElementTree as ET
    from PIL import Image, ImageDraw, ImageFont

    book = Workbook()
    main = book.active
    main.title = '论文设计总表'
    definitions = book.create_sheet('字段说明')
    overview = book.create_sheet('分类概览')
    navy, blue, teal, amber = '17365D', '244D76', '126B78', '9C6B14'
    pale, ink = 'F0F5FA', '243746'
    for sheet in book:
        sheet.sheet_view.showGridLines = False
        sheet.sheet_properties.pageSetUpPr.fitToPage = True

    main.merge_cells('A1:M1')
    main['A1'] = 'VSG论文 · RL建模与执行设计对照'
    main.merge_cells('N1:Z1')
    main['N1'] = '24篇领域论文｜26列设计与证据｜资料日期 2026-10-10'
    main.merge_cells('A2:M2')
    main['A2'] = '一篇论文一行；网络母线数、VSG数和agent数分别记录；多系统案例分别注明。'
    main.merge_cells('N2:Z2')
    main['N2'] = '“未报告/待核查”保留证据缺项；“不适用”用于非RL；效果仅作同文对照。'
    groups = [('A3:E3', '文献信息', navy), ('F3:I3', '网络规模与执行任务', teal),
              ('J3:L3', '观测 · 动作 · 决策时钟', blue), ('M3:N3', '奖励与回合', teal),
              ('O3:S3', '协作 · 先验 · 课程 · 学习', blue), ('T3:V3', '效果、执行证据与边界', teal),
              ('W3:Z3', '全文及来源', navy)]
    for address, label, color in groups:
        main.merge_cells(address)
        cell = main[address.split(':')[0]]
        cell.value = label
        cell.fill = PatternFill('solid', fgColor=color)
        cell.font = Font(name='Microsoft YaHei', size=10, bold=True, color='FFFFFF')
        cell.alignment = Alignment(vertical='center', horizontal='left')
    widths = [8, 24, 10, 26, 24, 44, 48, 48, 42, 44, 48, 42, 55, 44, 50, 48, 44, 48, 44, 58, 44, 58, 60, 48, 64, 62]
    for i, ((key, heading), width) in enumerate(zip(COLUMNS, widths), 1):
        main.cell(4, i, heading)
        main.column_dimensions[get_column_letter(i)].width = width
    for r, record in enumerate(ROWS, 5):
        for c, (key, _) in enumerate(COLUMNS, 1):
            main.cell(r, c, record[key])
    body = Table(displayName='VsgPaperDesigns', ref='A4:Z28')
    body.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2', showRowStripes=True)
    main.add_table(body)
    main.freeze_panes = 'F5'
    main.sheet_view.zoomScale = 80
    main.print_title_rows = '1:4'
    main.print_title_cols = 'A:E'
    main.print_area = 'A1:Z28'
    main.page_setup.orientation = 'landscape'
    main.page_setup.paperSize = main.PAPERSIZE_A3
    main.page_setup.fitToWidth = 4
    main.page_setup.fitToHeight = 0

    colors = {A: 'DCE8F5', B: 'D9EEEE', C: 'E8E1F2', D: 'E4EBF3', E: 'E0EEE6', F: 'EDE9E0'}
    for row in main.iter_rows(min_row=4, max_row=28):
        for cell in row:
            cell.font = Font(name='Microsoft YaHei', size=10, color=ink)
            cell.alignment = Alignment(wrap_text=True, vertical='top')
            if cell.row == 4:
                cell.fill = PatternFill('solid', fgColor=navy)
                cell.font = Font(name='Microsoft YaHei', size=10, color='FFFFFF', bold=True)
                cell.alignment = Alignment(wrap_text=True, vertical='center')
            elif cell.row % 2:
                cell.fill = PatternFill('solid', fgColor='F4F7FB')
    for r, record in enumerate(ROWS, 5):
        main.cell(r, 4).fill = PatternFill('solid', fgColor=colors[record['category']])
        main.cell(r, 1).font = Font(name='Microsoft YaHei', size=10, bold=True, color=navy)
        main.cell(r, 3).alignment = Alignment(horizontal='center', vertical='top')
        main.cell(r, 24).hyperlink = record['url']
        main.cell(r, 24).font = Font(name='Microsoft YaHei', size=10, color='0563C1', underline='single')
        main.cell(r, 25).hyperlink = Path(record['local']).as_uri()
        main.cell(r, 25).font = Font(name='Microsoft YaHei', size=10, color='0563C1', underline='single')
        line_counts = []
        for (_, _), width, cell in zip(COLUMNS, widths, main[r]):
            # CJK characters occupy about twice the Latin-character width.
            count = sum(2 if ord(ch) > 255 else 1 for ch in str(cell.value))
            line_counts.append(math.ceil(count / max(6, width - 2)))
        main.row_dimensions[r].height = max(90, min(300, max(line_counts) * 15 + 12))
    main.conditional_formatting.add('Q5:Q28', FormulaRule(formula=['LEFT(Q5,5)="自适应课程"'], fill=PatternFill('solid', fgColor='FFF0CE')))
    main.conditional_formatting.add('Q5:Q28', FormulaRule(formula=['LEFT(Q5,6)="阶段难度推进"'], fill=PatternFill('solid', fgColor='D9EEEE')))
    for r in [1, 2]:
        for cell in main[r]:
            cell.fill = PatternFill('solid', fgColor=navy if r == 1 else pale)
            cell.font = Font(name='Microsoft YaHei', size=16 if r == 1 else 10, bold=r == 1, color='FFFFFF' if r == 1 else ink)
            cell.alignment = Alignment(wrap_text=True, vertical='center')
    for r, h in [(1, 32), (2, 34), (3, 24), (4, 36)]:
        main.row_dimensions[r].height = h

    meaning = {
        'id': '与综合报告一致的R01–R09、E01–E15编号。',
        'short': '用于横向筛选的论文简称，完整题名在W列。',
        'year': '卷期或会议年，early access跨年情况沿用报告。',
        'category': '按主要控制接口和决策层级分类；并不表示互斥物理能力。',
        'algorithm': '论文采用的学习算法或非RL求解机制。',
        'network': '电网母线总数；多系统分列；图示计数与Kron约简后规模分开。',
        'devices': 'VSG/储能/SG等设备数量与agent数量分别列，避免把设备数当母线数。',
        'task': '负荷、功率参考、短路、孤岛、线路退出、通信等具体执行任务。',
        'goal': '优化的物理目标及一次回合的主要边界。',
        'observation': 'actor可使用的本机、邻机、全局、历史或内部控制器信息。',
        'action': '控制变量、范围与绝对值/基线偏移/离散组合/受限控制结构。',
        'clock': '物理积分、RL更新、完整仿真搜索与慢周期部署分别记录。',
        'reward': '物理误差、越界、参数成本、一致性、轨迹指标与工程方向；不自动等同势函数塑形。',
        'time_cost': '误差积分、ST、未回稳步成本及成功/失败/超时终止。',
        'coordination': '一机一agent、一参数一agent或集中联合策略；critic/共享奖励/通信信息。',
        'prior': '模糊规则、PINN、Lyapunov投影、惯量律、pinning或工程阈值。',
        'curriculum': '有明确难度推进时标记课程；预训练与迁移单列；随机训练不自动算课程。',
        'distribution': '工况采样、训练/测试划分、拓扑/通信/扰动泛化。',
        'learning': '价值估计、熵、更新机制与论文已给超参数；非RL为不适用。',
        'effect': '同文场景与对照的效果，保留Hz/秒/功率/百分比及未占优结果。',
        'execution': '仿真器、联合仿真、HIL/RTDS、重复试验的实际证据，未来计划单列。',
        'gaps': '原文未给字段、公式/时钟冲突、额外控制权限和实验比较边界。',
        'title': '完整原文题名，便于题名检索。',
        'url': 'DOI或官方出版页面，链接可点击。',
        'local': '本地全文文件路径；只在具有相应目录的环境有效。',
        'source': '对应方法/实验章节、表格、页号与本地证据记录。',
    }
    definitions.merge_cells('A1:D1')
    definitions['A1'] = '字段定义与阅读约定'
    definitions.merge_cells('A2:D2')
    definitions['A2'] = '数量单位与控制权限分开；缺项保留；所有效果来自原文，未重新运行论文控制器。'
    definitions.append(['列位置', '字段', '含义', '记录约定'])
    for i, (key, label) in enumerate(COLUMNS, 1):
        convention = '未报告：全文未给；待核查：存在含义/排版/实现歧义；不适用：非RL字段。'
        if key == 'network':
            convention = 'IEEE39=39母线；三台VSG≠三母线；八PCC不自动命名IEEE8；图计数注明出处。'
        elif key == 'curriculum':
            convention = '明确案例：R08成功率驱动加长故障；E07按回合扩大扰动并预训练迁移。'
        elif key == 'effect':
            convention = '禁止跨论文直接排名；稳定率变化区分相对百分比与百分点；保留表头尺度。'
        definitions.append([get_column_letter(i), label, meaning[key], convention])
    definitions.freeze_panes = 'C4'
    definitions.sheet_view.zoomScale = 85
    for col, width in zip('ABCD', [12, 30, 80, 88]):
        definitions.column_dimensions[col].width = width
    definitions.tables.add(Table(displayName='VsgFieldDefinitions', ref='A3:D29'))
    for row in definitions:
        for cell in row:
            cell.font = Font(name='Microsoft YaHei', size=10, color=ink)
            cell.alignment = Alignment(wrap_text=True, vertical='top')
            if cell.row in [1, 3]:
                cell.fill = PatternFill('solid', fgColor=navy)
                cell.font = Font(name='Microsoft YaHei', size=16 if cell.row == 1 else 10, bold=True, color='FFFFFF')
            elif cell.row % 2 == 0:
                cell.fill = PatternFill('solid', fgColor=pale)
        definitions.row_dimensions[row[0].row].height = 46 if row[0].row > 3 else 32
    definitions.print_title_rows = '1:3'
    definitions.print_area = 'A1:D29'
    definitions.page_setup.orientation = 'landscape'
    definitions.page_setup.paperSize = definitions.PAPERSIZE_A3
    definitions.page_setup.fitToWidth = 1
    definitions.page_setup.fitToHeight = 0

    overview.merge_cells('A1:N1')
    overview['A1'] = '方法分类与课程学习概览'
    overview.merge_cells('A2:N2')
    overview['A2'] = '汇总随主表分类更新；统计论文设计，不能解释为效果排名或复现成功数量。'
    overview['A4'] = '论文总数'
    overview['B4'] = "=COUNTA('论文设计总表'!$A$5:$A$28)"
    overview['A5'] = '非RL工作'
    overview['B5'] = '=COUNTIF(\'论文设计总表\'!$D$5:$D$28,"F*")'
    overview['A6'] = 'RL工作'
    overview['B6'] = '=B4-B5'
    overview['A8'] = '主要分类'
    overview['B8'] = '论文数'
    expected = Counter(row['category'] for row in ROWS)
    cache = {'B4': 24, 'B5': expected[F], 'B6': 24 - expected[F]}
    for r, category in enumerate([A, B, C, D, E, F], 9):
        overview.cell(r, 1, category)
        overview.cell(r, 2, f'=COUNTIF(\'论文设计总表\'!$D$5:$D$28,A{r})')
        cache[f'B{r}'] = expected[category]
    overview['A17'] = '自适应难度课程'
    overview['B17'] = '=COUNTIF(\'论文设计总表\'!$Q$5:$Q$28,"自适应课程*")'
    overview['A18'] = '阶段难度推进/预训练'
    overview['B18'] = '=COUNTIF(\'论文设计总表\'!$Q$5:$Q$28,"阶段难度推进*")'
    cache['B17'] = sum(row['curriculum'].startswith('自适应课程') for row in ROWS)
    cache['B18'] = sum(row['curriculum'].startswith('阶段难度推进') for row in ROWS)
    chart = BarChart()
    chart.type = 'bar'
    chart.style = 10
    chart.title = '主要控制路线 · 论文数'
    chart.y_axis.title = '控制路线'
    chart.x_axis.title = '篇'
    chart.legend = None
    chart.add_data(Reference(overview, min_col=2, min_row=8, max_row=14), titles_from_data=True)
    chart.set_categories(Reference(overview, min_col=1, min_row=9, max_row=14))
    chart.width = 23
    chart.height = 10
    chart.series[0].val.numRef.numCache = NumData(ptCount=6, pt=[NumVal(idx=i, v=expected[category]) for i, category in enumerate([A, B, C, D, E, F])])
    overview.add_chart(chart, 'E4')
    for r, text in enumerate([
        '任务规模：母线数、VSG数与agent数已分列；未公开母线总数的电路保留“未报告”。',
        '课程：R08按稳定比例推进故障时长；E07先单机预训练，再扩大负荷幅度并适应多机。',
        '随机化：随机负荷/故障/通信中断用于覆盖工况，不自动归类为课程学习。',
        '效果：频率一致性、额定频率恢复、TSI、CCT分别评价；同文对照保留未占优案例。',
        '来源：X列为原文URL，Y列为本地全文，Z列为章节/表格/核查依据。',
        '范围：综合领域报告的24项工作；当前工作簿记录文献，不代表实现或实验已完成。',
    ], 25):
        overview.merge_cells(start_row=r, start_column=1, end_row=r, end_column=14)
        overview.cell(r, 1, text)
    for col in range(1, 15):
        overview.column_dimensions[get_column_letter(col)].width = 12
    overview.column_dimensions['A'].width = 36
    overview.column_dimensions['B'].width = 12
    overview.column_dimensions['C'].width = 3
    overview.column_dimensions['D'].width = 3
    for row in overview:
        for cell in row:
            cell.font = Font(name='Microsoft YaHei', size=11, color=ink)
            cell.alignment = Alignment(wrap_text=True, vertical='center')
            if cell.row in [1, 8]:
                cell.fill = PatternFill('solid', fgColor=navy)
                cell.font = Font(name='Microsoft YaHei', size=17 if cell.row == 1 else 11, bold=True, color='FFFFFF')
            elif cell.row in [4, 5, 6, 17, 18] or cell.row >= 25:
                cell.fill = PatternFill('solid', fgColor=pale)
        overview.row_dimensions[row[0].row].height = 29 if row[0].row < 25 else 34
    overview.row_dimensions[1].height = 36
    overview.row_dimensions[2].height = 34
    overview.freeze_panes = 'A3'
    overview.print_area = 'A1:N30'
    overview.page_setup.orientation = 'landscape'
    overview.page_setup.paperSize = overview.PAPERSIZE_A3
    overview.page_setup.fitToWidth = 1
    overview.page_setup.fitToHeight = 1
    book.calculation = CalcProperties(calcId=191029, fullCalcOnLoad=True, forceFullCalc=True)
    book.properties.title = 'VSG论文RL建模设计对照'
    book.properties.subject = '24篇文献：建模、任务规模、执行、效果与证据'
    book.properties.creator = 'Research comparison'
    destination = OUTPUT / 'VSG论文_RL建模设计对照.xlsx'
    book.save(destination)

    # 为标准COUNTIF汇总写入经数据验证的缓存，Excel编辑后仍自动重算。
    ns = {'s': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    with zipfile.ZipFile(destination) as archive:
        members = {item.filename: (item, archive.read(item.filename)) for item in archive.infolist()}
    xml_path = 'xl/worksheets/sheet3.xml'
    tree = ET.fromstring(members[xml_path][1])
    for cell in tree.findall('.//s:c', ns):
        if cell.attrib['r'] in cache:
            value = cell.find('s:v', ns)
            if value is None:
                value = ET.SubElement(cell, '{' + ns['s'] + '}v')
            value.text = str(cache[cell.attrib['r']])
    members[xml_path] = (members[xml_path][0], ET.tostring(tree, encoding='utf-8', xml_declaration=True))
    temporary = destination.with_suffix('.tmp.xlsx')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
        for item, content in members.values():
            archive.writestr(item, content)
    temporary.replace(destination)

    checked = load_workbook(destination, data_only=False)
    values = load_workbook(destination, data_only=True)
    assert checked.sheetnames == ['论文设计总表', '字段说明', '分类概览']
    assert checked['论文设计总表'].freeze_panes == 'F5'
    assert len(checked['论文设计总表'].tables) == 1
    assert checked['论文设计总表'].tables['VsgPaperDesigns'].ref == 'A4:Z28'
    assert len(checked['分类概览']._charts) == 1
    for r, record in enumerate(ROWS, 5):
        assert [checked['论文设计总表'].cell(r, i).value for i in range(1, 27)] == [record[key] for key, _ in COLUMNS]
        assert checked['论文设计总表'].cell(r, 24).hyperlink.target == record['url']
    for address, expected_value in cache.items():
        assert values['分类概览'][address].value == expected_value
    assert sum(values['分类概览'].cell(r, 2).value for r in range(9, 15)) == 24
    bad = ['#REF!', '#DIV/0!', '#VALUE!', '#NAME?', '#N/A']
    assert not any(cell.value in bad for sheet in values for row in sheet for cell in row if isinstance(cell.value, str))

    # 按保存后的实际单元格内容和样式制作有限视口，避免超宽矩阵缩小到不可读。
    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font = ImageFont.truetype(font_path, 14)
    heading_font = ImageFont.truetype(font_path, 17)

    def wrap(draw, text, width):
        result, part = [], ''
        for char in str(text):
            if char == '\n':
                result.append(part)
                part = ''
            elif draw.textlength(part + char, font=font) > width:
                result.append(part)
                part = char
            else:
                part += char
        result.append(part)
        return result

    def preview_grid(sheet, columns, row_numbers, pixel_widths, name, title):
        total_width = sum(pixel_widths) + 40
        dummy = ImageDraw.Draw(Image.new('RGB', (1, 1)))
        wrapped = []
        for r in row_numbers:
            content = []
            for c, width in zip(columns, pixel_widths):
                value = sheet.cell(r, c).value
                content.append(wrap(dummy, '' if value is None else value, width - 16))
            wrapped.append(content)
        heights = [max(44, max(len(text) for text in row) * 21 + 18) for row in wrapped]
        image = Image.new('RGB', (total_width, sum(heights) + 86), 'white')
        draw = ImageDraw.Draw(image)
        draw.rectangle([0, 0, total_width, 58], fill='#' + navy)
        draw.text((20, 16), title, font=heading_font, fill='white')
        y = 70
        for r, content, height in zip(row_numbers, wrapped, heights):
            x = 20
            for c, texts, width in zip(columns, content, pixel_widths):
                cell = sheet.cell(r, c)
                color = '#' + cell.fill.fgColor.rgb[-6:] if cell.fill.fgColor.type == 'rgb' and cell.fill.patternType else ('#F0F5FA' if r % 2 else 'white')
                draw.rectangle((x, y, x + width, y + height), fill=color, outline='#D6E0E9')
                foreground = 'white' if cell.font.color and cell.font.color.type == 'rgb' and cell.font.color.rgb[-6:] == 'FFFFFF' else '#' + ink
                for line, text in enumerate(texts):
                    draw.text((x + 8, y + 8 + line * 21), text, font=font, fill=foreground)
                x += width
            y += height
        image.save(OUTPUT / name)

    preview_grid(values['论文设计总表'], [1, 2, 6, 7, 8], [4, 5, 9, 10, 11], [68, 170, 300, 330, 330], 'preview_main_network.png', '论文设计总表 · 网络规模与执行任务')
    preview_grid(values['论文设计总表'], [1, 10, 11, 13, 17], [4, 7, 12, 20, 21], [68, 280, 300, 340, 270], 'preview_main_design.png', '论文设计总表 · 观测、动作、奖励与课程')
    preview_grid(values['字段说明'], [1, 2, 3, 4], list(range(3, 30)), [65, 240, 560, 580], 'preview_definitions.png', '字段说明 · 单位与证据约定')
    preview_grid(values['分类概览'], [1, 2], [4, 5, 6, 8, 9, 10, 11, 12, 13, 14, 17, 18], [350, 130], 'preview_overview.png', '分类概览 · 实际单元格统计')
    print(f'Excel已保存并核查：{destination}')
    print('24篇×26列；3个工作表；筛选表、冻结窗格、24原文链接、分类图及汇总缓存通过。')


create_workbook()
