# RoleFit 历史实验脚本

| 目录 | 内容 |
| --- | --- |
| [mapdn](mapdn/) | Case33 配电网电压控制、角色识别、策略切换、消融与电压诊断 |
| [sumo](sumo/) | 交通信号控制、扰动、策略切换与拥堵诊断 |
| [mw](mw/) | MultiWalker 故障、策略切换和团队规模实验 |
| [general](general/) | 文档抓取、导出、翻译和模型服务检查 |

[MAPDN 实验运行流程](mapdn/README.md) · [9 月起的交通与电网探索脚本](../script-2609/README.md)

从 `2605-work2` 根目录执行。当前的虚拟环境由两个仓库共用，下面的命令优先加载当前仓库的工作区包，并跳过依赖同步。

```bash
export PYTHONPATH="$PWD/packages/MMARL:$PWD/packages/MMARL_custom:$PWD/packages/HARL:$PWD/packages/MAPDN:$PWD/packages/SUMO${PYTHONPATH:+:$PYTHONPATH}"
uv run --no-sync python -m scripts.mapdn.mapdn_llm_stage_switched_rollout --help
uv run --no-sync python -m scripts.mw.mw_llm_stage_switched_compare_runner --help
uv run --no-sync python -m scripts.sumo.sumo_llm_stage_switched_compare_runner --help
```
