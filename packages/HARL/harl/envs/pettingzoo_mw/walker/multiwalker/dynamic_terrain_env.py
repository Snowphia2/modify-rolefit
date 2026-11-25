"""
动态地形 MultiWalker 环境

通过继承 MultiWalkerEnv 实现动态地形配置功能，避免修改底层代码。
"""

from typing import Any, Callable
from .multiwalker_custom import MultiWalkerEnv


class DynamicTerrainMultiWalkerEnv(MultiWalkerEnv):
    """
    支持动态地形配置的 MultiWalker 环境

    通过继承扩展，避免修改 multiwalker_custom.py

    使用方式：
        1. 在 reset 之前调用 set_current_rank(rank) 设置当前环境的 rank
        2. 可选：设置 set_terrain_config_callback(callback) 使用回调方式
        3. 调用 reset() 时，会自动根据 rank 或回调生成地形配置
    """

    def __init__(self, *args, **kwargs):
        """
        初始化动态地形环境

        参数与 MultiWalkerEnv 相同
        """
        super().__init__(*args, **kwargs)
        self._terrain_config_callback: Callable[[int], list[dict[str, Any]]] | None = (
            None
        )
        self._current_rank: int = 0

    def set_terrain_config_callback(
        self, callback: Callable[[int], list[dict[str, Any]]]
    ) -> None:
        """
        设置地形配置回调函数

        :param callback: 回调函数，接收 rank (int) 作为参数，返回地形配置列表
        """
        self._terrain_config_callback = callback

    def set_current_rank(self, rank: int) -> None:
        """
        设置当前环境的 rank

        :param rank: 环境在 VecEnv 中的 rank
        """
        self._current_rank = rank

    def reset(self):
        """
        重写 reset，在生成地形前调用回调或使用直接设置的方式

        如果设置了回调，会调用回调函数获取地形配置。
        否则，如果 terrain_config 已经被设置（例如通过 Playbook），则直接使用。
        """
        # 如果有回调，动态设置 terrain_config
        if self._terrain_config_callback is not None:
            self.terrain_config = self._terrain_config_callback(self._current_rank)

        # 调用父类 reset（会使用 self.terrain_config 生成地形）
        return super().reset()
