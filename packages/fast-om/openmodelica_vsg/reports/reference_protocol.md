# MATLAB 参考轨迹与跨工具比较协议

　　本协议对应 `PLAN.md` 的 P4、P5。当前仅核对了 SLX 静态内容并编写导出与比较程序；本机没有完成 MATLAB/Simulink/SPS 运行，也没有可用参考轨迹。`data/reference/` 中的轨迹须由兼容环境真实生成。`B1` 的稳态运行点获取与跨工具一致性仍待实现，因此脚本仅接受 B0、F0、L5、L10、L20。L 系列目前采用原始启动，属于探索性阶跃轨迹，不能用来代替计划中的稳态初始化验收。

## 源文件与有效信号

　　原始 `NE39bus.slx` 与 `NE39bus_data.m` 的 SHA-256 分别为 `d69a84e7d3b55cb824bf5b464734d18759f387b44cabc3fd033e91313891ce98`、`e47ab79fa8824d8bfa4c36ad05b086b6bebbcb6be6266f7c8987debab0a88ea2`。导出脚本核对哈希，在临时副本中接入 To Workspace 记录块，再运行仿真。原件不保存改动。SLX `PreLoadFcn` 执行 `NE39bus_data`，执行环境需能从源目录找到该脚本。

　　根层 39 个母线测量块的 `VoltageMeasurement=phase-to-phase`、`CurrentMeasurement=no`。因此 `busXX_vllabc_v_{a,b,c}` 表示三路线电压瞬时值，其相序顺序按 SPS 输出端口原样保留；没有将其记作相电压或母线电流。10 个 VSG 内部测量块的电压为相对地三相瞬时值，且电流测量启用。`vsgXX_vabc_v_{a,b,c}` 与 `vsgXX_iabc_a_{a,b,c}` 表示该测量点的瞬时值。内部控制子系统的两个输出依次为角频率 `rad/s` 和相角 `rad`；瞬时三相功率测量块的两个输出依次为 P，Q，单位为 W、var。导出在运行时检查端口存在及向量宽度。独立新增负荷支路设有电流测量，输出 `step_branch_iabc_a_{a,b,c}`。F0 在原故障 SID 2725 的三相接入端与母线 31 之间插入 SPS 三相 V-I 测量模块，导出 `fault_branch_iabc_a_{a,b,c}`。此处测得故障支路入口电流，可能包含原故障模块的吸收支路电流；模块内部断路器电流语义需另外核实。该插入不修改故障模块的物理参数，但副本拓扑及测量块对数值结果的影响仍需在 MATLAB 中检查。

　　SLX 中额定有功最大的已有负荷为 SID 1914，连接母线 8，额定 P 为 522 MW，感性和容性无功均为 0，Y 接地，额定线电压表达式为 `(345000)*0.954036`。其 `LoadType=constant PQ` 是负荷潮流初始化设置；SPS 运行电路仍是并联 RLC 恒阻抗负荷。L5、L10、L20 在 t=1 s 分别接入以额定电压计为 26.1、52.2、104.4 MW 的同类三相新增支路。新增 SPS 三相断路器明确设为初态 open、三相切换启用、内部定时 t=1 s、Ron=0.001 Ω、Rs=1e6 Ω、Cs=inf。Cs=inf 对应纯阻 snubber，故两端约定每相断开时为 Rs，闭合时为 Ron 与 Rs 并联，约为 0.000999999999 Ω，再与负荷的并联 RLC 等效串联。模型两端使用相同设置；原三相故障参数保持原值。额定 Q 为 0，功率因数保持为 1；实际有功取决于接入后的端电压，不能将额定增量当作运行中的恒定功率。SPS 开关在 t=1 s 收到合闸命令；仍须用导出的支路电流核对实际响应与输出采样。新增支路的初始储能及断路器掩码参数要从 `metadata.json` 核实，再与 OpenModelica 配置逐项对齐。[SPS 三相断路器参数说明](https://jp.mathworks.com/help/simscape-electrical/powersys/ref/threephasebreaker.html)。

## 运行与产物

　　在装有兼容版本 MATLAB、Simulink 和 Specialized Power Systems 的环境中，将整个项目目录复制到同一相对结构，运行 `export_reference('B0', '/目标目录/reference')`。其余场景分别传入 F0、L5、L10、L20。MATLAB R2026a 及以后已移除 SPS，不能假定新版本兼容此 SLX。脚本在每个场景目录写入 `metadata.json`、`signals.csv`、`native.mat`。`metadata.json` 记录源文件和副本哈希、MATLAB 产品版本、有效求解器和 powergui 设置、初始化模式、故障和阶跃参数、信号 SID 与端口、单位以及状态。失败时状态为 `failed` 并附异常，不能作为参考输入。`native.mat` 保存原始采样；`signals.csv` 按物理时间每 100 微秒线性采样，原始采样及事件附近跳变仍应从 MAT 文件检查。

　　`export_effective_parameters('/目标目录/effective_parameters.json')` 在加载原 SLX 后查询每台 VSG 的 TransferFcn 分子、分母、初始状态，Sum 输入符号与各端口连线状态，以及 SPS 受控电压源、powergui、故障模块的掩码参数和模型求解诊断。每条记录保留 SID、路径、原表达式及 MATLAB 能返回的求值结果；未连接 Sum 端口的运行时数值行为仍需编译或运行探针验证。该导出脚本尚未在兼容 MATLAB 上执行，不能把静态参数或脚本本身当作有效参数报告。

　　F0 保留源故障的 10 s 投入、10.7 s 切除，观察至 20 s。B0 和 L 系列关闭故障，观察至 11 s。此时 L 系列结果包含启动过程，不能宣称已建立 `steady_state` 共同运行点。正式负荷阶跃验收要求先在两端得到相同周期稳态与控制状态，并记录预运行时长、状态获取方式和比较起点；另需补充扰动后 30 s 的慢衰减场景。

## 对照计算

　　L 系列比较还核对原负荷 SID、阶跃时间、断路器初态、Ron、Rs、Cs 与开闭态等效阻值。两端的新增支路参数不一致时拒绝生成误差报告。

　　比较器读取两端同名 `signals.csv` 和 `metadata.json`，核验完成状态、CSV 哈希、场景、初始化模式、源 SLX 与参数脚本哈希、单位映射、信号集合与时间覆盖。缺少上述元数据或内容不一致时拒绝比较。候选轨迹仅按物理时间线性插值到参考时间点，不调整单条波形延迟或相位。原始瞬时量逐列报告 RMSE、最大绝对误差、平均绝对误差和偏差。角频率除以 $2\pi$ 得 Hz。相角独立解缠绕，并以 VSG1 为参考计算相对角度，同时保留绝对相角。三相电压和电流各相使用居中的 60 Hz 单周期积分计算 RMS；P、Q 用同一窗口计算周期平均。窗口不足处不参加周期量统计。L 系列分别统计阶跃前、扰动后 0 至 2 s、2 至 5 s、5 至 10 s；F0 分故障前、故障中、恢复后。每台设备逐项保留，不用整体平均掩盖局部误差。

　　源端和候选端在同一物理时刻出现事件前、事件后两行时，均保留最后一行作为右连续样本。MATLAB 导出对每条原始 timeseries 使用 `unique(time,'last')` 后再插值；候选导出在相同时间戳保留最后原始行。双方在 `metadata.json` 中写入完全相同的 `event_sample_selection`，比较器核对该字段。事件时刻仍按物理时间对齐，不增加人为时间平移。

　　如需标幺化 RMSE，应提供预先确定的正数基准 JSON，例如 `{"vsg01_p_w_cycle_mean":100000000,"bus08_vllabc_v_a_rms":200000}`。电压基准须与线电压 RMS 相匹配，P/Q 基准须按逐机约定；近零量不以轨迹峰值作分母。比较命令示例：`python openmodelica_vsg/scripts/compare_reference.py --reference openmodelica_vsg/data/reference/L10 --candidate openmodelica_vsg/results/L10 --bases fixed_bases.json --thresholds openmodelica_vsg/data/cases/thresholds_candidate.json --output openmodelica_vsg/reports/L10_comparison.json`。候选侧需输出相同列名和单位，并记录已完成状态与 CSV 哈希。阈值文件当前为候选且未冻结，程序报告误差但不签发通过结论。

　　计划中的首轮阈值候选是频率最大误差 0.02 Hz、相对角度最大误差 0.5 度、电压 RMS 最大误差为对应额定值的 1%、P/Q 周期平均 RMSE 为逐机固定额定功率基准的 1%。参考采样精度检查完成后、查看迁移误差之前才可冻结。瞬时电流和故障峰值需经步长研究另设阈值。因源端使用离散 SPS Tustin 100 微秒而迁移端预期使用连续积分，数值差异须结合双方步长和容差敏感性独立分析。

　　比较器的协议测试位于 `tests/test_compare_reference.py`。合成信号验证了 0.03 Hz 频率差超过 0.02 Hz 候选阈值时形成记录，以及单位或初始化元数据不一致时拒绝比较；这些测试仅核查比较逻辑，不构成模型对照结果。
