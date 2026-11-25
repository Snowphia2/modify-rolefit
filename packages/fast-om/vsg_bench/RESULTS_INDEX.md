# 可复查结果索引

　　下表提供已有产物与适用范围。执行预检证明软件链路，数值资格证明登记控制器与采样轨迹，正式效果比较需要共同测试场景和训练种子。三种证据分别记录。

| 项目 | 产物 | 当前结论 |
|---|---|---|
| 原39固定控制资格 | [原39冻结资格](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/original39_imported_numerical_qualification_v3/progress.json) | 25/25通过；源码变更前的冻结版本，当前严格消费仍需匹配合同 |
| 33联络线固定控制资格 | [33联络线冻结资格](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/33_tie_sync_imported_numerical_qualification_v3/progress.json) | 25/25通过；同样限定冻结源码 |
| IEEE118完整固定控制资格 | [最终归档](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/ieee118_final_archive_v1/report.json) | 54/54通过，train/validation/test为21/12/21；冻结runtime严格消费通过，限定该版本和固定控制器 |
| 原39三种基线执行检查 | [最终归档](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/original39_final_archive_v1/report.json) | PPO/SAC/MAPPO及固定参照各12测试工况有效，48条原始轨迹复算通过、正常退出；4/8步执行预检，SAC选中检查点无梯度更新 |
| 风场扩展完整回归 | [冻结回归日志](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/wind_power_extension_regression_v1/pytest.log) | 300项通过、正常退出；冻结后修复单独验证 |
| 当前决策时钟与核心回归 | [本次检查](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/release_clock_checks_v1/worker_status.json) | 52项通过、正常退出；含45秒时钟回归及39/118/33/混合网、快照检查 |
| 推荐命令实际验证 | [入口验证摘要](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/quickstart_verified_v1/report.json) | 三种基线各64联合步；五项1秒评价及四候选固定选择，共9组产物通过 |
| 风功率斜坡独立对拍 | [斜坡比较](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/wind39_envpool_w2_ramp_pulse100ms_10us_v1/comparison.json) | 0.1秒固定动作通过，不赋予完整风场套件资格 |
| 风场设备退出 | [设备身份](/root/autodl-tmp/proj_elc/261008-100-vsg/outputs/vsg_bench/wind39_explicit_w2_exit30ms_v2/device_identity.json) | W2退出后同母线储能VSG保持在线；短时检查 |
| 原生学习反馈 | [反馈说明](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/methods/NATIVE_FEEDBACK.md) | 已记录案例按其场景、步长和方法声明；不泛化为全部策略资格 |

　　历史五种子实验保留在outputs/vsg_bench中的各冻结实验目录。未完成实验不能产生最终方法排名，也不阻塞精简版软件交付。已有验证失败保留在对应目录，包括风场45秒旧版时钟门槛失败和旧版负荷表校验失败。

　　当前源代码改动后，旧资格摘要被严格拒绝属于预期行为。复用原生参考需要生成的Modelica模型逐字一致，再执行当前EnvPool对拍；不能通过修改旧摘要哈希获得资格。实际状态与历次检查见[实施状态](/root/autodl-tmp/proj_elc/261008-100-vsg/vsg_bench/IMPLEMENTATION_STATUS.md)。
