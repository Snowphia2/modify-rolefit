"""
MultiWalker 原版 Reward 环境

使用原版 PettingZoo MultiWalker 的 reward 设计，移除 multiwalker_custom 中添加的额外奖励。
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MWOriginalRewardConfig


class MWOriginalRewardEnv(BaseCustomizedEnv):
    """
    MultiWalker 原版 Reward 定制环境

    特点：
    - 使用原版 reward 设计（移除 angle delta 和 angle 惩罚）
    - 通过 override 机制注入自定义环境类
    """

    default_config_cls = MWOriginalRewardConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )


__all__ = [
    "MWOriginalRewardEnv",
    "MWOriginalRewardConfig",
]
