"""
实验配置示例

定义 ExperimentConfig 实例，包含：
- env_id: 环境标识符
- env_cfg: 环境配置（包含 metric_cfgs 和 playbook_specs）
- algo_id: 算法标识符
- algo_cfg: 算法配置

注意：env_cfg 继承自 MMARL 框架中的 MultiWalkerEnvConfig。
"""

from dataclasses import dataclass, field

from mmarl.framework.core import (
    EnvId,
    AlgoId,
    ExperimentConfig,
)
from mmarl.framework.core.algo_configs import BaseMAPPOAlgoConfig
from mmarl.framework.core.configs import (
    SeedConfig,
    DeviceConfig,
    TrainConfig,
    EvalConfig,
)
from mmarl.framework.core.env.playbooks import PlaybookSpec
from mmarl.framework.envs.multiwalker.mmarl import MultiWalkerEnvConfig
from mmarl.framework.envs.multiwalker.mmarl.playbooks import (
    UphillParams,
)

# ==============================================
# MultiWalker 环境配置（继承自框架类）
# ==============================================


class MyMultiWalkerEnvConfig(MultiWalkerEnvConfig):
    """
    自定义 MultiWalker 环境配置

    继承自 MultiWalkerEnvConfig，可以覆盖默认值或添加自定义配置。
    """

    def __init__(self):
        super().__init__()
        # 覆盖默认值
        self.scenario = "move"
        self.max_cycles = 500
        self.n_walkers = 3
        self.reward_factor = 1.0  # move scenario 需要

        # 添加 playbook（可选）
        # 使用 PlaybookSpec 声明式配置（推荐方式）

        # 示例 1：添加速度测试 playbook（仅包含 event）
        # self.playbook_specs = [
        #     PlaybookSpec(
        #         name="speed_test",
        #         impl_cls=SpeedTestPlaybook,
        #         params=SpeedTestParams(
        #             trigger_step=100,
        #             new_target_v=0.5,
        #         ),
        #     ),
        # ]

        # 示例 2：添加上坡 playbook（包含配置覆写和自定义流程）
        self.playbook_specs = [
            PlaybookSpec(
                name="uphill",
                impl_id="multiwalker.uphill",
                params=UphillParams(
                    angle=10.0,
                    length=50,
                ),
            ),
        ]

        # 示例 3：添加组合压力测试 playbook
        # self.playbook_specs = [
        #     PlaybookSpec(
        #         name="combined_stress_test",
        #         impl_cls=CombinedStressTestPlaybook,
        #         params=CombinedStressTestParams(
        #             speed_trigger=50,
        #             new_target_v=0.5,
        #             friction_trigger=150,
        #             new_friction=5.0,
        #             paralyze_trigger=200,
        #             walker_idx=0,
        #         ),
        #     ),
        # ]


@dataclass
class MultiWalkerAlgoConfig(BaseMAPPOAlgoConfig):
    """
    MultiWalker 算法配置

    继承 BaseMAPPOAlgoConfig，只覆盖需要修改的字段。
    其他字段使用基类的默认值。
    """

    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=0))
    device: DeviceConfig = field(
        default_factory=lambda: DeviceConfig(
            cuda=False,
            cuda_deterministic=False,
        )
    )
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            n_rollout_threads=1,
            num_env_steps=10000000,
        )
    )
    eval: EvalConfig = field(
        default_factory=lambda: EvalConfig(n_eval_rollout_threads=1)
    )


# ==============================================
# 实验配置实例
# ==============================================

# 创建实验配置实例
experiment = ExperimentConfig(
    env_id=EnvId.PETTINGZOO_MW,
    env_cfg=MyMultiWalkerEnvConfig(),  # 使用自定义配置
    algo_id=AlgoId.MAPPO,
    algo_cfg=MultiWalkerAlgoConfig(),
)

# 如果需要添加 metric，可以这样做：
# from mmarl.framework.core.env.metrics import MetricSpec, BaseMetric
#
# class PackageAngleMetric(BaseMetric):
#     def on_step(self, log_dict):
#         # 从 log_dict 中提取 package_angle 并统计
#         pass
#     def on_episode_end(self, episode_stats):
#         # 计算 episode 级别的统计
#         pass
#
# experiment.env_cfg.metric_cfgs = [
#     MetricSpec(name="package_angle", impl_cls=PackageAngleMetric, params={}),
# ]
