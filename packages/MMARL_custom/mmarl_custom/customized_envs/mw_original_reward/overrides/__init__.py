"""
MultiWalker 原版 Reward Override 模块

提供环境接口 override 配置。
"""

from mmarl.framework.core.env.plugins.core.overrides.override import OverrideConfig
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from .interface import OriginalRewardInterface


class MWOriginalRewardOverrideConfig(OverrideConfig):
    """
    MultiWalker 原版 Reward Override 配置

    注册自定义组件以替换框架默认实现。
    """

    def configure(self) -> None:
        """配置 override：注册自定义环境接口"""
        # 注册自定义环境接口
        self.register(MultiWalkerEnvInterface, OriginalRewardInterface)


__all__ = [
    "MWOriginalRewardOverrideConfig",
    "OriginalRewardInterface",
]
