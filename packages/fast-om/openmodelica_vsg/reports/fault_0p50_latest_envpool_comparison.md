# 0.50 秒故障十机频率对照

　　故障在 10 秒投入，10.50 秒发出切除命令。上图为固定 M/D，下图为最新完成课程阶段权重，均采用全过程 100 μs 积分与 30 秒期限。双方均无失步。

![十机频率对照](five_fault_durations_mappo_figures/comparison_0.50s_latest_envpool.png)

　　冻结权重来源：`/root/autodl-tmp/proj_elc/261008-100-vsg/openmodelica_vsg/results/marl_fault/envpool_curriculum_0p0_0p6_1M_seed7/stage8_0.90_1.00/checkpoint.pt`。SHA256：`eebc433edb32087a12b9cbbd7e7e24465a8b9d8a9643cc3d74505f1962b77e4a`。图中使用相同纵轴，频率除以 60 Hz 转为标幺值。本组固定参数本身能够保持同步，不将双方无失步表述为新增生存收益。
