"""
MMARLMapdnEnv：带 hook 功能的 MAPDN 环境

继承 MapdnEnvInterface 和 MMARLEnvInterfaceWithPluginsBase，提供完整的 MMARL 功能。
"""

from mmarl.framework.envs.mapdn.harl.mapdn_interface import MapdnEnvInterface
from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
from mmarl.framework.core.env.interface_base import StepReturnType
from typing import TYPE_CHECKING, final, Any

if TYPE_CHECKING:
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
    from mmarl.framework.envs.mapdn.mmarl.config import MapdnEnvConfig


@final
class MMARLMapdnEnv(MapdnEnvInterface, MMARLEnvInterfaceWithPluginsBase):
    """
    MMARLMapdnEnv：带 hook 功能的 MAPDN 环境

    多继承组合：
    - MapdnEnvInterface: 核心环境实现（HARL 对接）
    - MMARLEnvInterfaceWithPluginsBase: Hook 功能（Event/Playbook/Metric）

    MRO: MMARLMapdnEnv -> MapdnEnvInterface -> MMARLEnvInterfaceWithPluginsBase -> MMARLEnvInterfaceBase
    """

    def __init__(
        self,
        cfg: "MapdnEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ):
        """
        初始化 MMARLMapdnEnv

        :param cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        """
        # 1. 先初始化 MMARLEnvInterfaceWithPluginsBase（hook 功能）
        # 只初始化 hook 相关属性，不调用 MMARLEnvInterfaceBase.__init__()
        MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)

        # 2. 再初始化 MapdnEnvInterface（环境逻辑）
        # 这会设置 library_env 和 root_env，并调用 MMARLEnvInterfaceBase.__init__()
        MapdnEnvInterface.__init__(self, cfg)

    def _build_env_specific_episode_stats(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """
        构建 MAPDN 环境特定的 episode 统计信息

        添加 sum_rewards（累计奖励）到 episode_stats，供 EpisodeRewardMetric 使用。

        :param ctx: 上下文信息（包含 step、env_rank 等）
        :return: 环境特定的 episode 统计信息字典
        """
        stats = {}

        # 从 root_env 获取累计奖励
        if hasattr(self.root_env, "sum_rewards"):
            stats["sum_rewards"] = self.root_env.sum_rewards

        return stats

    def _refresh_observations_if_needed(self, result: StepReturnType) -> StepReturnType:
        """
        刷新 observations（MAPDN 专用）

        因为 after_step 可能修改了负载，需要重新获取 obs 以反映变化。

        :param result: step 返回的结果元组
        :return: 更新了 observations 的结果元组
        """
        # 重新获取 obs 和 state
        # new_obs = self.library_env._type_safe_get_obs()
        # new_state = self.library_env.state()
        # return (
        #     self.unwrap(self.library_env.wrap(new_obs)),
        #     self.repeat(new_state),
        #     result[2],  # rewards
        #     result[3],  # dones
        #     result[4],  # infos
        #     result[5],  # action_available
        # )

        return result
