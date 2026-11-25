# 交通与电网实验脚本

[环境和初步结果](../notes-2609/README.md) · [已有输出和检查点](../outputs-2609/README.md)

## SUMO

本机两个仓库共用依赖环境，其中的 editable 安装指向原仓库。从 `2605-work2` 根目录运行时，用 `PYTHONPATH` 优先加载本仓库源码，并用 `uv run --no-sync` 跳过安装同步。下表所链接的历史命令也可以用同样方式运行。

```bash
export PYTHONPATH="$PWD/packages/MMARL:$PWD/packages/MMARL_custom:$PWD/packages/HARL${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync python script-2609/ingolstadt21_smoke.py --help
uv run --no-sync python script-2609/ingolstadt21_ippo_dtde/config.py --cfg job
```

| 用途 | 入口 |
| --- | --- |
| Ingolstadt7 训练 | [MAPPO](ingolstadt7_mappo/config.py) · [IPPO](ingolstadt7_ippo_dtde/config.py) |
| Ingolstadt21 训练 | [MAPPO](ingolstadt21_mappo/config.py) · [IPPO](ingolstadt21_ippo_dtde/config.py) · [100800 步训练参数](../notes-2609/261028-ingolstadt21-training-and-video.md) |
| 原配时仿真和可视化 | [7 路口](ingolstadt7_smoke_video.py) · [21 路口](ingolstadt21_smoke.py) · [21 路口视频](ingolstadt21_video.py) |
| 冻结评价和拥堵诊断 | [冻结评价](evaluate_ingolstadt21_frozen.py) · [诊断 J16](diagnose_ingolstadt21_ippo.py) · [评价汇总](summarize_ingolstadt21_frozen.py) |
| 扰动与模型补偿 | [独立扰动](run_ingolstadt21_disturbances.py) · [延迟补偿](run_ingolstadt21_compensation.py) · [批量扰动对照](run_ingolstadt21_disturbance_study.py) · [批量分析](analyze_ingolstadt21_disturbance_study.py) · [数值模型环境](../notes-2609/261023-numeric-dynamics-integration.md) |
| 全路网 LLM 调用试验 | [运行入口](run_ingolstadt21_llm_probe.py) · [参数与调用记录](../notes-2609/261104-llm-all-intersections-first-trial.md) |

## Fast-OM

Fast-OM 的训练和冻结评价使用原有模块。从仓库根目录进入 `packages/fast-om` 后执行 `uv run --no-sync python -m vsg_bench.train_ippo --help` 可查看参数。运行时把 `--output` 指向当前仓库下新建的实验路径。

| 用途 | 入口 |
| --- | --- |
| IEEE118 初步训练 | [IPPO 训练与续训](../packages/fast-om/vsg_bench/train_ippo.py) · [MAPPO 短训练](../packages/fast-om/vsg_bench/train_mappo.py) · [冻结评价](../packages/fast-om/vsg_bench/evaluate.py) · [IPPO 参数与检查点说明](../notes-2609/261101-fast-om-ippo-training.md) |
| TD-MPC2 短验证 | [采样与更新](probe_tdmpc2_grid.py) · [独立运行环境及复现命令](../notes-2609/261104-tdmpc2-ieee118-first-trial.md) |
| 逐母线 CCT 扫描 | [固定 M/D 和 TD-MPC2](scan_tdmpc2_cct.py) · [IPPO](scan_ippo_cct.py) · [三方法比较](analyze_ippo_cct.py) |

## 原论文相关对照

[MultiWalker 逐智能体切换](mw_agent_level_policy_switched_rollout.py) · [早期对照结果](../outputs-2609/260927/mw_stage_switch_compare/summary.md)

历史结果和模型运行环境通过链接访问。部分历史汇总脚本会写回固定结果目录，复跑时先查看脚本的输出参数和默认路径。支持 `--output` 的脚本可指定新的本地路径。
