"""
MMARLMultiWalkerEnv：带 hook 功能的 MultiWalker 环境

继承 MultiWalkerEnvInterface 和 MMARLEnvInterfaceWithPluginsBase，提供完整的 MMARL 功能。
"""

from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
from mmarl.framework.core.env.interface_base import StepReturnType
from typing import TYPE_CHECKING, final, Any

if TYPE_CHECKING:
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig


@final
class MMARLMultiWalkerEnv(MultiWalkerEnvInterface, MMARLEnvInterfaceWithPluginsBase):
    """
    MMARLMultiWalkerEnv：带 hook 功能的 MultiWalker 环境

    多继承组合：
    - MultiWalkerEnvInterface: 核心环境实现（HARL 对接）
    - MMARLEnvInterfaceWithPluginsBase: Hook 功能（Event/Playbook/Metric）

    MRO: MMARLMultiWalkerEnv -> MultiWalkerEnvInterface -> MMARLEnvInterfaceWithPluginsBase -> MMARLEnvInterfaceBase
    """

    def __init__(
        self,
        cfg: "MultiWalkerEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ):
        """
        初始化 MMARLMultiWalkerEnv

        :param cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        """
        # 1. 先初始化 MMARLEnvInterfaceWithPluginsBase（hook 功能）
        # 只初始化 hook 相关属性，不调用 MMARLEnvInterfaceBase.__init__()
        MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)

        # 2. 再初始化 MultiWalkerEnvInterface（环境逻辑）
        # 这会设置 library_env 和 root_env，并调用 MMARLEnvInterfaceBase.__init__()
        MultiWalkerEnvInterface.__init__(self, cfg)

    def _check_any_fall(self) -> bool:
        """
        检测是否有 walker fall

        :return: 如果有任何 walker fall，返回 True
        """
        if self.root_env is not None and hasattr(self.root_env, "fallen_walkers"):
            return bool(any(self.root_env.fallen_walkers))
        return False

    def _build_env_specific_episode_stats(self, ctx: dict[str, Any]) -> dict[str, Any]:
        """
        构建 MultiWalker 特定的 episode 统计信息

        :param ctx: 上下文信息（包含 step、env_rank 等）
        :return: MultiWalker 特定的 episode 统计信息字典
        """
        any_fall = self._check_any_fall()
        
        # 计算成功情况：完成 max_cycles 且无 fall
        success = (self.cur_step == self.max_cycles) and (not any_fall)
        
        return {
            "angle": ctx.get("current_angle"),
            "slope_length": ctx.get("current_slope_length"),
            "any_fall": any_fall,
            "success": success,
        }

    def _refresh_observations_if_needed(self, result: StepReturnType) -> StepReturnType:
        """
        刷新 observations（MultiWalker）

        当前不执行二次获取，代码保留以备将来使用。

        :param result: step 返回的结果元组
        :return: 结果元组（当前不修改）
        """
        # ════════════════════════════════════════════════════════════════
        # 【备用】如需启用二次获取 obs，取消以下注释
        # ════════════════════════════════════════════════════════════════
        # new_obs_dict = {
        #     agent: self.library_env.aec_env.observe(agent)
        #     for agent in self.agents
        # }
        # new_state = self.library_env.state()
        # return (
        #     self.unwrap(new_obs_dict),
        #     self.repeat(new_state),
        #     result[2],  # rewards
        #     result[3],  # dones
        #     result[4],  # infos
        #     result[5],  # action_available
        # )
        return result
