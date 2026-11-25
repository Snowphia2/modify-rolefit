"""
MMARLOvercookedEnv：带 hook 功能的 Overcooked 环境

继承 OvercookedEnvInterface 和 MMARLEnvInterfaceWithPluginsBase，提供完整的 MMARL 功能。
"""

from mmarl.framework.envs.overcooked.harl.overcooked_interface import (
    OvercookedEnvInterface,
)
from mmarl.framework.core.env.interface_with_plugins_base import MMARLEnvInterfaceWithPluginsBase
from mmarl.framework.core.env.interface_base import StepReturnType
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
    from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
    from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
    from mmarl.framework.envs.overcooked.mmarl.config import OvercookedEnvConfig


@final
class MMARLOvercookedEnv(OvercookedEnvInterface, MMARLEnvInterfaceWithPluginsBase):
    """
    MMARLOvercookedEnv：带 hook 功能的 Overcooked 环境
    
    多继承组合：
    - OvercookedEnvInterface: 核心环境实现（HARL 对接）
    - MMARLEnvInterfaceWithPluginsBase: Hook 功能（Event/Playbook/Metric）
    
    MRO: MMARLOvercookedEnv -> OvercookedEnvInterface -> MMARLEnvInterfaceWithPluginsBase -> MMARLEnvInterfaceBase
    """
    
    def __init__(
        self,
        cfg: "OvercookedEnvConfig",
        playbook_specs: list["PlaybookSpec"] | None = None,
        metric_cfgs: list["MetricSpec"] | None = None,
    ):
        """
        初始化 MMARLOvercookedEnv
        
        :param cfg: 环境配置对象
        :param playbook_specs: playbook 配置列表
        :param metric_cfgs: metric 配置列表（可选）
        """
        # 1. 先初始化 MMARLEnvInterfaceWithPluginsBase（hook 功能）
        # 只初始化 hook 相关属性，不调用 MMARLEnvInterfaceBase.__init__()
        MMARLEnvInterfaceWithPluginsBase.__init__(self, playbook_specs, metric_cfgs)
        
        # 2. 再初始化 OvercookedEnvInterface（环境逻辑）
        # 这会设置 library_env 和 root_env，并调用 MMARLEnvInterfaceBase.__init__()
        OvercookedEnvInterface.__init__(self, cfg)

    def _refresh_observations_if_needed(self, result: StepReturnType) -> StepReturnType:
        """
        刷新 observations（Overcooked）

        当前不执行二次获取，代码保留以备将来使用。

        :param result: step 返回的结果元组
        :return: 结果元组（当前不修改）
        """
        # ════════════════════════════════════════════════════════════════
        # 【备用】如需启用二次获取 obs，取消以下注释
        # ════════════════════════════════════════════════════════════════
        # state = self.library_env.root_env.state
        # obs_p0, obs_p1 = self.library_env.root_env.featurize_state_mdp(state)
        # new_obs = [obs_p0.astype(np.float32), obs_p1.astype(np.float32)]
        # new_state = self.library_env.state()
        # return (
        #     new_obs,
        #     [new_state] * self.n_agents,
        #     result[2],  # rewards
        #     result[3],  # dones
        #     result[4],  # infos
        #     result[5],  # action_available
        # )
        return result

