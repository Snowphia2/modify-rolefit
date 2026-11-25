"""
MultiWalker 原版 Reward 专用 Interface

通过 env_override 注入自定义 MultiWalkerEnv（使用原版 reward 设计）。
"""

from typing import TYPE_CHECKING, Any

from mmarl.framework.core.env.plugins.core.overrides.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .mw_original_reward_env import MultiWalkerOriginalRewardEnv

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig


@override_candidate(MultiWalkerEnvInterface)
class OriginalRewardInterface(MultiWalkerEnvInterface):
    """
    原版 Reward 环境专用 Interface

    通过 env_override 注入自定义 MultiWalkerEnv，
    使用原版 reward 设计（移除 angle delta 和 angle 惩罚）。

    使用方式：
        1. 在实验配置的 __init__.py 中注册此 override
        2. 框架会自动使用此 Interface 替代默认的 MultiWalkerEnvInterface
        3. 创建环境时，会使用自定义的 MultiWalkerOriginalRewardEnv 作为 root_env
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
        args["custom"]["env_override"] = MultiWalkerOriginalRewardEnv

        # 复用父类的封装逻辑
        return self._create_environments_with_args(args)
