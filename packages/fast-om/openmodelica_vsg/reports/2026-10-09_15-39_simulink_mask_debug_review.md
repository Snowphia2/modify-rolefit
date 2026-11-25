# 十台 VSG 参数作用域错误与故障复现记录

　　记录时间为 2026-10-09 15:39，Asia/Shanghai。此次修复定位了 Simulink 掩码参数作用域漏提问题。重新编译后，10 秒投入、10.7 秒切除的 OpenModelica 仿真出现 VSG2 持续失步，频率曲线的主要形态和幅值与用户提供的 MATLAB Scope1 截图接近。此次验证没有取得 MATLAB 的原始数值轨迹，尚未完成逐点误差对照。

## 实测对照与错误来源

　　用户提供同一 MATLAB 模型的两张频率图：10.59 秒切除后 VSG2 振荡衰减；10.7 秒切除后 VSG2 维持大幅振荡。Scope1 接收内部角频率，并乘以 `1/(2*pi*60)`，图上数值为频率标幺值。旧 OpenModelica 在 0.7 秒故障后恢复同步，因此与源模型产生了定性差异。

　　旧提取器读取内层增益文本 `1/M` 和 `D`，然后采用 MATLAB 脚本的公共变量 M、D。它遗漏了外层 Mask 对这些名字的局部绑定。原 SLX 的 VSG2 内层 Mask 使用 `M=M2`、`D=D2`；VSG1 与 VSG3 均使用 `M=M3`、`D=D3`。脚本中 `D2=M=0.02`、`M3=D=0.2`。用户通过 `slResolve` 在 MATLAB 中确认了模型作用域内的实际值。

| 机组 | 实际 M | 实际 D | 旧模型 M | 旧模型 D | 功率给定 MW |
|---|---:|---:|---:|---:|---:|
| VSG1 | 0.2 | 0.2 | 0.02 | 0.2 | 100 |
| VSG2 | 0.02 | 0.02 | 0.02 | 0.2 | 277.303 |
| VSG3 | 0.2 | 0.2 | 0.02 | 0.2 | 750 |
| VSG4 | 0.02 | 0.2 | 0.02 | 0.2 | 632 |
| VSG5 | 0.02 | 0.2 | 0.02 | 0.2 | 508 |
| VSG6 | 0.02 | 0.2 | 0.02 | 0.2 | 650 |
| VSG7 | 0.02 | 0.2 | 0.02 | 0.2 | 560 |
| VSG8 | 0.02 | 0.2 | 0.02 | 0.2 | 540 |
| VSG9 | 0.02 | 0.2 | 0.02 | 0.2 | 530 |
| VSG10 | 0.02 | 0.2 | 0.02 | 0.2 | 250 |

　　各机功率给定此前已分别保留。公共的 $10^9$ W 是功率误差归一化基准，不能用各机功率给定替换。实际控制方程为：

$$M_i\dot{\Delta\omega_i}=(P_{set,i}-P_{meas,i})/10^9-D_i\Delta\omega_i$$

　　内部角速度采用 rad/s。M 具有惯性作用、D 具有阻尼作用，但数值经过功率基准缩放，不能按名称将 M 数值等同于物理转动惯量 J。物理量换算与原模型参数复刻分别核查；本次修复保持原控制方程，恢复逐机实际取值。

## 可复用的 MATLAB 核查工具

　　工作区显示变量存在，只能证明脚本定义了该变量。`get_param` 显示模块参数的表达式，`slResolve` 则在模块作用域中解析表达式。两者结合可检查掩码变量、模型工作区和公共工作区之间的绑定。用户使用的逐机核查方法如下。

```matlab
vsg = find_system('NE39bus', 'LookUnderMasks', 'all', ...
    'FollowLinks', 'on', 'BlockType', 'SubSystem', 'Name', 'VSG');
rows = cell(numel(vsg), 5);
for k = 1:numel(vsg)
    parent = get_param(vsg{k}, 'Parent');
    mExpr = get_param(vsg{k}, 'M');
    dExpr = get_param(vsg{k}, 'D');
    rows(k,:) = {get_param(parent, 'Name'), ...
        mExpr, slResolve(mExpr, vsg{k}), ...
        dExpr, slResolve(dExpr, vsg{k})};
end
disp(cell2table(rows, 'VariableNames', ...
    {'VSG','M_expression','M_value','D_expression','D_value'}));
```

　　功率给定同样在其模块作用域求值，不能从机组名称、脚本 p0 或额定功率推定。

```matlab
rows = cell(numel(vsg), 4);
for k = 1:numel(vsg)
    parent = get_param(vsg{k}, 'Parent');
    block = [parent '/Constant1'];
    expr = get_param(block, 'Value');
    powerW = slResolve(expr, block);
    rows(k,:) = {get_param(parent, 'Name'), expr, powerW, powerW/1e6};
end
disp(cell2table(rows, 'VariableNames', ...
    {'VSG','P_expression','P_W','P_MW'}));
```

　　两段脚本由用户在 MATLAB 中执行；此次本机未运行 MATLAB。查找结果按名字可能呈 VSG1、VSG10、VSG2 的顺序，对照和绘图应按机组编号排列，不能依赖返回位置。

## 修复与新编译结果

　　[extract_controls.py](../scripts/extract_controls.py) 现在读取每台 VSG 的 Mask 参数表达式并解析源脚本赋值，保存实际 M、D 及来源。[generate_network.py](../scripts/generate_network.py) 为每台控制器显式传入 M、D。[test_controls.py](../scripts/test_controls.py) 增加原 SLX 掩码来源检查，覆盖 VSG2 的 D=0.02 及 VSG1、VSG3 的 M=0.2。生成数据与网络文本的一致性检查通过。

　　修复后重新编译，没有复用旧可执行文件。编译生成的 `VSG39.FaultCase_init.xml` 中，十台机器的 M、D 和功率给定共 30 个值逐项与提取结果核对一致。仿真使用 DASSL 相对容差 $10^{-6}$、最大内部步长 0.0001 秒、输出间隔 0.001 秒，运行至 20 秒。求解器成功退出，原始 CSV 和标准化 CSV 的来源及哈希保存在运行记录中。

| 指标 | 修正后 10.7 秒切除结果 |
|---|---|
| VSG2 末五秒频率范围 | 1.019225–1.036740 pu，即 61.1535–62.2044 Hz |
| 相对额定 60 Hz 的偏差 | +1.9225% 至 +3.6740% |
| 末五秒最大机间频差 | 2.09638 Hz |
| 20 秒机间频差 | 1.93081 Hz |
| 首次机对整周滑移 | 11.168 秒，DG1–DG2，相对 9.9 秒相角 |
| A/B/C 实际开断时刻 | 10.702100 / 10.707700 / 10.705600 秒 |

　　VSG2 在末五秒维持大幅频率振荡，并与其他机器发生相对角滑移。因此此次观察窗内判为持续失步。其幅值范围与用户 MATLAB 图中的蓝线接近，修正结果支持掩码参数漏提是此前定性差异的关键来源。此次同时恢复了三台机器的相关参数，未单独隔离每项参数的因果贡献。

![修正后的十机全程频率曲线](../results/F0_20s_mask_corrected_20261009/frequency_pu_0_20s.png)

　　[末五秒局部图](../results/F0_20s_mask_corrected_20261009/frequency_pu_15_20s.png)、[分析指标与编译参数](../results/F0_20s_mask_corrected_20261009/fault_analysis.json)、[运行源码快照与日志](../build/network_F0_20_mask_corrected_20261009/run.json)和[标准化产物记录](../results/F0_20s_mask_corrected_20261009/metadata.json)保存本次证据。分析入口为[analyze_mask_corrected_fault.py](../scripts/analyze_mask_corrected_fault.py)。

## 调试思路与适用边界

　　先对齐观测量和单位，再检查有效参数。此例先核对 Scope1 的频率标幺定义，然后比较故障前、故障中和切除后的完整曲线。共同频率均值、机间频差和单机振荡分别记录；平均值不能替代失步判断。

　　当失稳机器或扰动幅值不同，沿其信号和电气链核查。此次故障接线与母线31的映射没有发现错配，故障电流及电压跌落也确认扰动进入电路。接着检查 VSG2 的功率反馈、掩码作用域及编译后的实际增益，最终定位到参数解析错误。单个组件测试通过，不能替代全模型有效参数检查。

　　数值精度检查用于区分残余抖动与物理响应。旧版 0.7 秒实验中，仅改变 DASSL 容差便显著改变末段微小波动；但收紧容差无法弥补阻尼参数大十倍的模型错误。输出间隔、内部积分步长和误差容差应分别记录；原 Simulink 的 AbsTol=0.1 没有秒这一单位。

　　最后检查新源码是否进入可执行文件。新编译、源码快照、init.xml 参数、CSV 哈希和真实结束时间构成可追溯链。旧错误参数的故障、负荷扫描及 MARL 结果保留为历史实验，不能用于推断源模型的临界切除时间。修正后的 10.59 秒切除尚未复跑；准确临界时间和 MATLAB/SPS 逐点一致性仍未验证。
