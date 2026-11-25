"""
吸引域测试实验的 Override 模块

导出实验目录下的自定义 Playbook 和 Metric。
"""

from mmarl.framework.core.override import OverrideConfig
from mmarl.framework.core.env.playbooks import PLAYBOOK_REGISTRY
from mmarl.framework.core.env.metrics import METRIC_REGISTRY
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)

from .basin_of_attraction_playbook import (
    BasinOfAttractionPlaybook,
    BasinOfAttractionParams,
)
from .episode_success_metric import (
    EpisodeSuccessMetric,
    EpisodeSuccessParams,
)
from .basin_of_attraction_metric import (
    BasinOfAttractionMetric,
    BasinOfAttractionMetricParams,
)
from .parameter_grid import (
    ParameterGrid,
    ParameterGridConfig,
)
from .basin_analyzer import (
    BasinOfAttractionAnalyzer,
)
from .custom_interface import (
    BasinOfAttractionInterface,
)
from .terrain_reward_summary import (
    TerrainRewardSummary,
    TerrainRewardSummaryParams,
)


# ==============================================
# 【注册自定义组件】
# ==============================================

# 注册自定义 Playbooks
PLAYBOOK_REGISTRY["custom.basin_of_attraction.basin_test"] = BasinOfAttractionPlaybook

# 注册自定义 Metrics
METRIC_REGISTRY["custom.basin_of_attraction.episode_success"] = EpisodeSuccessMetric
METRIC_REGISTRY["custom.basin_of_attraction.basin_of_attraction"] = BasinOfAttractionMetric


class ExperimentOverrideConfig(OverrideConfig):
    """
    吸引域测试实验 Override 配置

    注册 BasinOfAttractionInterface，通过 env_override 机制注入 DynamicTerrainMultiWalkerEnv。
    """

    def configure(self) -> None:
        """配置方法：启用需要的 override"""
        # 启用自定义的环境接口，注入 DynamicTerrainMultiWalkerEnv
        self.register(MultiWalkerEnvInterface, BasinOfAttractionInterface)


__all__ = [
    "BasinOfAttractionPlaybook",
    "BasinOfAttractionParams",
    "EpisodeSuccessMetric",
    "EpisodeSuccessParams",
    "BasinOfAttractionMetric",
    "BasinOfAttractionMetricParams",
    "ParameterGrid",
    "ParameterGridConfig",
    "BasinOfAttractionAnalyzer",
    "BasinOfAttractionInterface",
    "TerrainRewardSummary",
    "TerrainRewardSummaryParams",
    "ExperimentOverrideConfig",
]
