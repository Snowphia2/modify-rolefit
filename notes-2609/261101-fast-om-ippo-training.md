# Fast-OM本地IPPO训练接入

日期：2026-11-01。

已经在Fast-OM自带训练接口新增`ippo_local`。没有复制训练器；复用原采样、PPO、电气后端、M/D动作转换和冻结评价流程。

## 与此前MAPPO短训练的区别

| 项目 | 此前MAPPO-STAB/common_causal | 新IPPO-local |
|---|---|---|
| 每台actor观测 | 7175维，含全网历史 | 8维，本机测量、前轮控制和时间 |
| actor | 共享一套 | 54套独立 |
| critic | 集中团队value | 54套本地value |
| 奖励 | 团队稳定性奖励 | 每台自身频差与RoCoF代价 |
| 优化器 | 共同更新 | 54个本机优化器，各自优化本机actor/value |
| 动作 | 连续M/D调节 | 相同范围和平滑方式 |

由于观测、奖励和参数共享同时不同，后续成绩差异不能只归结为IPPO/MAPPO算法名称。

## 文件与职责

- `packages/fast-om/vsg_bench/ippo.py`：8维本地观测和本地奖励。
- `packages/fast-om/vsg_bench/train_ippo.py`：专用CLI，提供进度打印参数。
- `packages/fast-om/vsg_bench/train.py`：在原训练循环中注册新方法，复用保存及续训。
- `packages/fast-om/vsg_bench/algorithms/ppo.py`：原独立PPO增加逐agent奖励输入，保持原团队奖励路径。
- `packages/fast-om/vsg_bench/policy.py`：冻结加载与观测契约检查。
- `packages/fast-om/vsg_bench/tests/test_ippo_local.py`：信息、梯度隔离及真实环境训练/续训/冻结评价回归。

## 使用说明

完整训练、追加训练与冻结评价命令见[Fast-OM使用文档](../packages/fast-om/vsg_bench/methods/ippo_local.md)。全部使用uv run。

先从已跑通的IEEE118轻扰动场景开始，默认10毫秒决策、1毫秒积分。正式训练预算留给用户运行；本次只做短验证。

验证产物目录：`outputs-2609/261101/fast_om_ippo_local_validation/final/`，包括train128、resume32、frozen及验证摘要。早期开发验证目录另行保留，不覆盖旧MAPPO或其他实验结果。

## 实际验证结果

- 38项相关测试通过，覆盖本地信息与梯度隔离、原PPO/MAPPO回归、精确续训和冻结评价。
- IEEE118完成128联合步、6912个agent步、4次更新及1个完整训练回合。
- 54套actor、54套本地value参数均变化且有限；54个优化器分别保存。
- 从该检查点追加32步，累计160联合步，恢复成功。
- 冻结评价完成100次决策、完整1秒；轨迹为101×54个频率样本，动作参数为100×54×2，检查点文件未改变。
- 修改的6个Python文件Ruff自动修复检查、ty检查通过；Git空白检查通过。
- 这些结果验证执行与隔离，不证明128步策略已有控制收益，也不作为IPPO优于MAPPO的结论。

验证摘要：[validation.json](../outputs-2609/261101/fast_om_ippo_local_validation/final/validation.json)。

目前仍是Fast-OM自带接口版本，尚未增加MMARL CustomizedEnv封装。

## 2026-11-16补查：已有100800联合步训练产物

除上述短验证外，目录`outputs-2609/261101/fast_om_ippo_train100800/`保存了完整的一轮训练产物。`training_report.json`记录完成100800联合步、5443200个agent步；`checkpoint.pt`中的`runner_state.completed_joint_steps`也为100800。

该检查点采用54套独立actor／本地value、64×64隐藏层；训练场景仍为IEEE118母线59在0.2～0.4秒增加10MW名义负荷的1秒回合。11月16日用此已有检查点补充三相短路CCT扫描，运行中保持冻结。先前仅根据短验证笔记概括为“电网IPPO尚未长训练”不完整，以这份实存产物为准。
