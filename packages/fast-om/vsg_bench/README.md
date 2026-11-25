# Fast-OM Benchmark：多VSG电网仿真环境

本地独立IPPO入口：`uv run python -m vsg_bench.train_ippo --help`。
训练、续训和冻结评价见[IPPO-local使用说明](methods/ippo_local.md)。每台VSG使用8维本地观测、本地奖励和独立actor/value/优化器。

　　Fast-OM 是本环境名称，全称为 Fast OpenModelica。vsg_bench 是其中的统一地图、任务指标、训练与评价入口；环境整体说明见 docs/fast-om.md。

　　vsg_bench提供统一地图、电气事件、任务指标、EnvPool并行运行、多智能体训练和冻结评价。核心地图为原39节点与IEEE118；固定控制、验证集调优固定控制、Kang式PPO、Yang式SAC和MAPPO-STAB已接入。目标不含充电站和通信故障。

　　推荐从[使用入口](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/QUICKSTART.md)运行固定控制、三种基线和冻结评价。最新完成条件见[精简交付范围](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RELEASE_SCOPE.md)，当前验证证据见[结果索引](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/RESULTS_INDEX.md)。

| 范围 | 实现与证据边界 |
|---|---|
| 原39、IEEE118 | 独立电气模型、负荷变化与短路；事件能力按后端校验 |
| 33径向/联络线、IEEE9 | 已实现；冻结版本有完整固定控制资格 |
| 简化混合39、弱网 | SG/VSG角色区分，真实EnvPool与训练接口；补充设备参数公开 |
| 风场混合39 | 2SG、8储能VSG、8GFL；退出与功率命令、短时原生对拍；完整资格尚未发布 |
| 方法与统计 | 基线名区分论文适配、自定义反馈和MAPPO消融；执行预检与正式排名分别记录 |

　　原始建设规格与历史实施过程保留在[系统规格](/root/autodl-tmp/proj_elc/261008-100-vsg/docs/vsg_grid_benchmark_spec.md)和[实施状态](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/IMPLEMENTATION_STATUS.md)。历史记录中的“待实现”以精简范围和最新证据为准，未纳入本次交付的扩展不会阻塞使用。

　　专题文档保留在methods和maps目录，涵盖动作单位、指标、精确续训、数值资格、原生反馈、固定调优、故障时长扫描及五种子实验。独立OpenModelica用于物理核验，EnvPool用于训练与批量评价。默认输出拒绝覆盖，失败产物保留。
