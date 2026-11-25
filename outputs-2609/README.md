# 交通与电网实验输出

保留的历史条目指向 `2609-mmarl` 的共享存储。检查点、协议文件与原始轨迹仍在源位置。从当前仓库启动新实验时，输出指向新的本地路径，避免写入已链接的历史目录。

## SUMO

- Ingolstadt7 的 [原配时视频与统计](261022/ingolstadt7_smoke/) · [MAPPO 训练](261022/ingolstadt7_mappo/) · [IPPO 训练](261022/ingolstadt7_ippo_dtde/) · [基线对比](261023/ingolstadt7_baseline_comparison/)
- Ingolstadt21 的 [原配时](261028/ingolstadt21_smoke_seed11/) · [第一阶段 MAPPO 训练](261028/ingolstadt21_mappo/) · [后续 MAPPO 训练](261029/ingolstadt21_mappo/) · [IPPO 训练](261028/ingolstadt21_ippo_dtde/) · [三种子冻结评价](261029/ingolstadt21_frozen_evaluation/) · [J16 诊断](261029/ingolstadt21_ippo_congestion_diagnostics/)
- [60 秒延迟试验](261030/ingolstadt21_api_compensation_delay60_seed9001/) · [72 回合扰动对照](261104/ingolstadt21_disturbance_study/) · [全 21 路口 LLM 调用](261104/llm_all21_real_probe_v4_bolt/)
- [FIM-ODE 与 ODEFormer 独立运行环境](261023/numeric_dynamics_runtime/)

## Fast-OM

- [IEEE118 固定 M/D](261028/fast_om_python118_compatible/) · [64 步 MAPPO 训练](261028/fast_om_mappo_smoke64/) · [MAPPO 冻结评价](261028/fast_om_mappo_frozen/)
- [IPPO 训练、续训与冻结验证](261101/fast_om_ippo_local_validation/final/) · [100800 步 IPPO 训练与检查点](261101/fast_om_ippo_train100800/)
- [TD-MPC2 短验证与模型](261104/tdmpc2_ieee118_native_probe/) · [独立运行环境](261104/tdmpc2_feasibility/) · [全网 CCT 数据](261116/ieee118_tdmpc2_cct/) · [三方法 CCT 汇总](261116/ieee118_tdmpc2_cct/ippo_comparison/)

## 原论文相关对照

- [MultiWalker 切换对照](260927/mw_stage_switch_compare/summary.md)
