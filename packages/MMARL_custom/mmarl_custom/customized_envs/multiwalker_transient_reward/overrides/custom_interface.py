"""
暂态奖励环境专用 Interface

通过 env_override 注入自定义 MultiWalkerEnv（带阶段化奖励）。
复用 multiwalker_transient 的 info 扩展逻辑。
"""

from typing import TYPE_CHECKING, Any

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .mw_transient_reward_env import MultiWalkerEnv

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig


@override_candidate(MultiWalkerEnvInterface)
class TransientRewardEnvInterface(MultiWalkerEnvInterface):
    """
    暂态奖励环境专用 Interface
    
    通过 env_override 注入自定义 MultiWalkerEnv，
    使用阶段化动态奖励替代原有的角度奖励。
    
    使用方式：
        1. 在 TransientRewardOverrideConfig 中注册此 override
        2. 框架会自动使用此 Interface 替代默认的 MultiWalkerEnvInterface
        3. 创建环境时，会使用带阶段化奖励的 MultiWalkerEnv
    """

    def _create_environments(self, cfg: "MultiWalkerEnvConfig") -> tuple[Any, Any]:
        """
        创建环境实例，注入自定义 root_env
        
        :param cfg: 环境配置对象
        :return: (library_env, root_env) 元组
        """
        args = cfg.to_harl_env_args()

        # 注入自定义 env 类（带阶段化奖励）
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MultiWalkerEnv

        # 复用父类的封装逻辑
        return self._create_environments_with_args(args)
    
    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """
        覆写 step 方法，扩展 info 字典
        
        复用 multiwalker_transient 的 info 扩展逻辑：
        - package_weight
        - outage_status
        - package_angle_velocity
        - package_angle_acceleration
        - angle_history
        - velocity_history
        - system_phase
        """
        # 调用父类方法
        obs, state, rewards, dones, infos, avail_actions = super().step(actions)
        
        # 扩展 info 字典
        if isinstance(self.root_env, MultiWalkerEnv):
            for agent in self.library_env.agents:
                if agent not in infos:  # type: ignore[operator]
                    continue
                
                # 添加新增字段
                infos[agent]["package_weight"] = self.root_env.package_weight  # type: ignore[index]
                infos[agent]["outage_status"] = self.root_env.outage_status.tolist()  # type: ignore[index]
                infos[agent]["package_angle_velocity"] = self.root_env.package_angle_velocity  # type: ignore[index]
                infos[agent]["package_angle_acceleration"] = self.root_env.package_angle_acceleration  # type: ignore[index]
                infos[agent]["angle_history"] = self.root_env.angle_history.copy()  # type: ignore[index]
                infos[agent]["velocity_history"] = self.root_env.velocity_history.copy()  # type: ignore[index]
                infos[agent]["system_phase"] = ["steady", "transient", "collapse"][self.root_env.system_phase_code]  # type: ignore[index]
        
        return obs, state, rewards, dones, infos, avail_actions

