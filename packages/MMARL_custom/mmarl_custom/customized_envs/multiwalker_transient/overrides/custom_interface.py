"""
暂态环境专用 Interface

通过 env_override 注入自定义 MultiWalkerEnv（扩展观测空间和状态管理）。
同时扩展 info 字典，添加历史窗口数据。
"""

from typing import TYPE_CHECKING, Any

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .mw_transient_env import MultiWalkerEnv

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig


@override_candidate(MultiWalkerEnvInterface)
class TransientEnvInterface(MultiWalkerEnvInterface):
    """
    暂态环境专用 Interface

    通过 env_override 注入自定义 MultiWalkerEnv，
    扩展观测空间和状态管理。

    使用方式：
        1. 在实验配置的 __init__.py 中注册此 override
        2. 框架会自动使用此 Interface 替代默认的 MultiWalkerEnvInterface
        3. 创建环境时，会使用自定义的 MultiWalkerEnv 作为 root_env
    """

    def _create_environments(self, cfg: "MultiWalkerEnvConfig") -> tuple[Any, Any]:
        """
        创建环境实例，注入自定义 root_env

        :param cfg: 环境配置对象
        :return: (library_env, root_env) 元组
        """
        args = cfg.to_harl_env_args()

        # 注入自定义 env 类
        if "custom" not in args:
            args["custom"] = {}
        args["custom"]["env_override"] = MultiWalkerEnv

        # 复用父类的封装逻辑
        return self._create_environments_with_args(args)

    def step(self, actions: Any) -> tuple[Any, Any, Any, Any, Any, Any]:
        """
        覆写 step 方法，扩展 info 字典

        在原有 info 基础上添加：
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
        # 类型注解：root_env 是自定义的 MultiWalkerEnv，包含新增属性
        from .mw_transient_env import MultiWalkerEnv

        if isinstance(self.root_env, MultiWalkerEnv):
            for agent in self.library_env.agents:
                # 确保 agent 存在于 infos 中
                if agent not in infos:
                    continue

                # 添加新增字段
                # type: ignore[attr-defined] - 自定义 MultiWalkerEnv 包含这些属性
                infos[agent]["package_weight"] = self.root_env.package_weight  # type: ignore[attr-defined]
                infos[agent]["outage_status"] = self.root_env.outage_status.tolist()  # type: ignore[attr-defined]
                infos[agent]["package_angle_velocity"] = (
                    self.root_env.package_angle_velocity
                )  # type: ignore[attr-defined]
                infos[agent]["package_angle_acceleration"] = (
                    self.root_env.package_angle_acceleration
                )  # type: ignore[attr-defined]
                infos[agent]["angle_history"] = self.root_env.angle_history.copy()  # type: ignore[attr-defined]
                infos[agent]["velocity_history"] = self.root_env.velocity_history.copy()  # type: ignore[attr-defined]
                infos[agent]["system_phase"] = ["steady", "transient", "collapse"][
                    self.root_env.system_phase_code
                ]  # type: ignore[attr-defined]

        return obs, state, rewards, dones, infos, avail_actions
