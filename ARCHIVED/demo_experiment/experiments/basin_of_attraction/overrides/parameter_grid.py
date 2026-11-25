"""
参数网格生成器

用于生成参数组合的笛卡尔积，支持 rank → 参数映射。
"""

from dataclasses import dataclass


@dataclass
class ParameterGridConfig:
    """
    参数网格配置

    :param angles: 角度列表（如 [1, 3, 5, ..., 49]）
    :param slope_lengths: 坡长列表（如 [5, 7, 10]）
    :param mapping_mode: 映射模式，可选值 "rank", "episode"（目前只支持 "rank"）
    """

    angles: list[float]
    slope_lengths: list[int]
    # mapping_mode: 可选值 "rank", "episode"
    mapping_mode: str = "rank"


class ParameterGrid:
    """
    参数网格：生成角度×坡长的笛卡尔积

    使用示例：
        config = ParameterGridConfig(
            angles=[1, 3, 5],
            slope_lengths=[5, 10]
        )
        grid = ParameterGrid(config)
        angle, length = grid.get_params_by_rank(0)  # (1, 5)
        angle, length = grid.get_params_by_rank(1)  # (3, 5)
        angle, length = grid.get_params_by_rank(2)  # (5, 5)
        angle, length = grid.get_params_by_rank(3)  # (1, 10)
    """

    def __init__(self, config: ParameterGridConfig):
        """
        初始化参数网格

        :param config: 参数网格配置
        """
        self.config = config
        # 生成笛卡尔积：[(angle1, length1), (angle1, length2), ...]
        self.grid = [
            (angle, length)
            for angle in config.angles
            for length in config.slope_lengths
        ]

    def get_params_by_rank(self, rank: int) -> tuple[float, int]:
        """
        根据 rank 获取参数组合（循环映射）

        如果 rank 超出范围，会循环映射到网格内。

        :param rank: 环境在 VecEnv 中的 rank
        :return: (angle, slope_length) 元组
        """
        idx = rank % len(self.grid)
        return self.grid[idx]

    def get_total_combinations(self) -> int:
        """
        获取参数组合总数

        :return: 组合总数
        """
        return len(self.grid)




