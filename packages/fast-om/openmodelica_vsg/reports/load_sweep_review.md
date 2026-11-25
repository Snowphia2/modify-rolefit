# Bus 8 负荷扫描只读审查

　　审查范围为 `scripts/run_load_sweep.py`、`scripts/analyze_load_sweep.py`、`data/cases/load_sweep.json`、`reports/load_sweep_protocol.md` 和冻结网络的阶跃支路。审查时七组 40 秒运行均处于 `running`，因此本记录只评价实现与短时 smoke，不给出新平衡、失步或崩溃结论。本轮未修改模型、运行脚本和分析脚本。

## 已核对的实现

　　`SweepCase` 继承 `Network(loadStepFraction=0.05, loadStepTime=20)`，运行命令通过 `-override=loadStepFraction=...,loadStepTime=20` 覆盖顶层参数；`Network.mo` 将该参数传给 `stepLoad.fraction`。同一个编译二进制的 0%、5%、50% smoke 均完成，末端实际新增支路功率分别为 0、约 24.77、236.13 MW，验证运行时覆盖会影响支路电流。由于是恒阻抗负荷，实际功率随端电压变化，不能把额定 26.1、261 MW 当成运行中的固定增量。

　　`originalLoadP_W` 对提取清单中的 19 个原始负荷逐个求和 $\sum_{k=1}^{3}v_ki_k$；`stepP_W` 独立求和新增支路三个端口的 $v_ki_k$。分析器对两者使用完整 60 Hz 周期的时间加权均值，分别输出总原负荷变化和实际新增功率。源清单中的 19 个负荷均为接地 Y、$Q_L=Q_C=0$，这一聚合口径与当前被动电阻模型一致。Bus 8 的 $522(V_8/329.14242)^2$ MW 是额定参数和电压推算，不是独立表计；结果仍须与 `stepP_W`、源 MATLAB 轨迹交叉检查。

　　每组独立运行 0 至 40 秒；分析器为每组单独取 15 至 20 秒基线。低压判据使用各母线相对自身基线的周期 RMS，输出 `low_voltage_buses` 和 `low_voltage_diagnostic`；相对角持续滑移另列 `angle_slip` 分类。恒阻抗负荷随电压下降而减载的情形因此可描述为同步伴持续低压，不会仅因新增额定功率与实际功率不符而判为发电机失步。

## 审查中修复的缺口

| 严重度 | 发现时的行为 | 当前状态 |
|---|---|---|
| high | `low_buses` 在 `balanced` 分类分支使用时尚未定义，满足平衡条件的组会触发 `UnboundLocalError`，中断整批分析。 | 分析实现者已调整定义顺序，提取分类函数；七个合成分类用例通过。 |
| medium | `baseline_ok` 原先只写入摘要，未限制“同步新平衡”结论；0% 对照未通过时其他组也可能无条件获得稳定分类。 | 现增加 P/Q 半窗漂移和 39 母线 RMS 半窗漂移检查；单组基线未稳标条件结论，0% 对照未通过时所有扰动组标条件结论。 |
| medium | 协议要求检查相对角越过 180 度后继续增长、持续功率振荡迹象，原分类只有连续两个窗口超过 10 度的分支。 | 现增加 180 度分支及独立 `persistent_oscillation_diagnostic` 字段；仍须在真实轨迹中核对边界行为。 |

## 结果边界

　　`python scripts/analyze_load_sweep.py --self-test` 已通过七个分类合成用例。短时 smoke 仅检验运行时参数及新增支路功率响应；不检验 15 至 20 秒预扰动基线、40 秒末窗或多机同步。七组完整运行尚未完成，不能据额定增幅推断真实新增功率，也不能以求解器超时或数值失败宣称物理崩溃。

　　`source_startup_candidate` 仍缺少 SPS 初态与周期稳态对照；本轮扫描的稳定与低压分类仅适用于当前冻结的连续 EMT 模型。最终结论应先核对每组 `metadata.json` 的完成状态、轨迹哈希、15 至 20 秒基线，以及 35 至 40 秒末窗的频率、相角、P/Q 和逐母线电压。看似临界的幅值还需延长仿真和步长敏感性检查。
