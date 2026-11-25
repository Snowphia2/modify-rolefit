"""
吸引域测试专用 Interface

通过 env_override 注入 DynamicTerrainMultiWalkerEnv，支持动态地形配置功能。

注意：如果吸引域测试已经通过直接修改 terrain_config 工作，此文件可选。
但此文件展示了如何使用 env_override 机制注入自定义 root_env。
"""

from mmarl.framework.core.override import override_candidate
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from harl.envs.pettingzoo_mw.walker.multiwalker.dynamic_terrain_env import (
    DynamicTerrainMultiWalkerEnv,
)
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.config import MultiWalkerEnvConfig


@override_candidate(MultiWalkerEnvInterface)
class BasinOfAttractionInterface(MultiWalkerEnvInterface):
    """
    吸引域测试专用 Interface

    通过 env_override 注入 DynamicTerrainMultiWalkerEnv，
    支持动态地形配置功能。

    使用方式：
        1. 在实验配置的 __init__.py 中注册此 override
        2. 框架会自动使用此 Interface 替代默认的 MultiWalkerEnvInterface
        3. 创建环境时，会使用 DynamicTerrainMultiWalkerEnv 作为 root_env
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
        args["custom"]["env_override"] = DynamicTerrainMultiWalkerEnv

        # 复用父类的封装逻辑
        return self._create_environments_with_args(args)
