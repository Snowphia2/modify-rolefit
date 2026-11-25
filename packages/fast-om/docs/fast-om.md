# Fast-OM 环境说明

　　Fast-OM 是本仓库仿真环境的统一名称，取自 Fast OpenModelica 的缩写。该环境面向多虚拟同步发电机电网，将三相电气仿真、扰动工况、惯量与阻尼调节、多智能体强化学习和冻结评价整合为同一流程。

## 目录组成

| 路径 | 作用 |
|---|---|
| envpool_openmodelica_lab | C++ EnvPool 迁移工作区，含原生后端、离线导出与对拍工具 |
| vsg_bench | 统一地图、电气事件、任务指标、训练与冻结评价入口 |
| openmodelica_vsg | OpenModelica 模型、参数提取、生成与独立物理核验 |
| reports | 实验、方法比较与展示记录 |
| outputs | 冻结实验产物与原始轨迹，体积大，不纳入 Git |

## Git 管理边界

　　仓库只提交源码、配置、文档和小型结果。以下生成物保留在本地，不进入版本库：

| 路径或类型 | 说明 |
|---|---|
| outputs/ | 冻结实验产物、原始轨迹和模型数组 |
| envpool_openmodelica_lab/vendor/ | 第三方 EnvPool 与数值库副本 |
| envpool_openmodelica_lab/build、artifacts、oracle、results | 编译产物、本机 wheel、冻结参照和结果 |
| openmodelica_vsg/**/build、**/results | OpenModelica 生成程序与完整结果 |
| 大二进制与文献 PDF | 模型 `.bin`、`.npz` 等重体积输入输出 |

　　首次使用请按各 README 从本机已安装的 OpenModelica、Python 环境与依赖构建；上游依赖不通过 Git 分发，避免仓库膨胀。
