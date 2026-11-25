"""
扰动观测实验的 Override 模块

导出实验目录下的自定义 Playbook、Metric、Summary 和 Interface。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.core.env.plugins.core.playbooks import PLAYBOOK_REGISTRY
from mmarl.framework.core.env.plugins.core.metrics import METRIC_REGISTRY
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .random_disturbance_playbook import (
    RandomDisturbancePlaybook,
    RandomDisturbanceParams,
)
from .disturbance_grid_playbook import (
    DisturbanceGridPlaybook,
    DisturbanceGridParams,
)
from .episode_success_metric import (
    EpisodeSuccessMetric,
    EpisodeSuccessParams,
)
from .disturbance_performance_metric import (
    DisturbancePerformanceMetric,
    DisturbancePerformanceParams,
)
from .parameter_grid import (
    ParameterGrid,
    ParameterGridConfig,
)
from .disturbance_reward_summary import (
    DisturbanceRewardSummary,
    DisturbanceRewardSummaryParams,
)
from .custom_interface import (
    DisturbEnvInterface,
)


# ==============================================
# 【注册自定义组件】
# ==============================================

# 注册自定义 Playbooks
PLAYBOOK_REGISTRY["custom.disturb_env.random_disturbance"] = RandomDisturbancePlaybook
PLAYBOOK_REGISTRY["custom.disturb_env.disturbance_grid"] = DisturbanceGridPlaybook

# 注册自定义 Metrics
METRIC_REGISTRY["custom.disturb_env.episode_success"] = EpisodeSuccessMetric
METRIC_REGISTRY["custom.disturb_env.disturbance_performance"] = DisturbancePerformanceMetric


class DisturbEnvOverrideConfig(OverrideConfig):
    """
    扰动观测实验 Override 配置

    注册 DisturbEnvInterface，通过 env_override 机制注入自定义 MultiWalkerEnv。
    """

    def configure(self) -> None:
        """配置方法：启用需要的 override"""
        # 启用自定义的环境接口，注入自定义 MultiWalkerEnv
        self.register(MultiWalkerEnvInterface, DisturbEnvInterface)


__all__ = [
    "RandomDisturbancePlaybook",
    "RandomDisturbanceParams",
    "DisturbanceGridPlaybook",
    "DisturbanceGridParams",
    "EpisodeSuccessMetric",
    "EpisodeSuccessParams",
    "DisturbancePerformanceMetric",
    "DisturbancePerformanceParams",
    "ParameterGrid",
    "ParameterGridConfig",
    "DisturbanceRewardSummary",
    "DisturbanceRewardSummaryParams",
    "DisturbEnvInterface",
    "DisturbEnvOverrideConfig",
]

