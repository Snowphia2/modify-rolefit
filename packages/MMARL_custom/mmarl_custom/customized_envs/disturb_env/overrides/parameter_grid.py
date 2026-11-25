"""
参数网格生成器

用于生成参数组合的笛卡尔积，支持 rank → 参数映射。
适配扰动测试：摩擦力 × 包裹质量
"""

from dataclasses import dataclass


@dataclass
class ParameterGridConfig:
    """
    参数网格配置

    :param frictions: 摩擦力列表（如 [1.5, 2.0, 2.5, 3.0, 3.5]）
    :param masses: 包裹质量列表（如 [0.5, 0.75, 1.0, 1.25, 1.5]）
    :param mapping_mode: 映射模式，可选值 "rank", "episode"（目前只支持 "rank"）
    """

    frictions: list[float]
    masses: list[float]
    # mapping_mode: 可选值 "rank", "episode"
    mapping_mode: str = "rank"


class ParameterGrid:
    """
    参数网格：生成摩擦力×质量的笛卡尔积

    使用示例：
        config = ParameterGridConfig(
            frictions=[1.5, 2.0, 2.5],
            masses=[0.5, 1.0, 1.5]
        )
        grid = ParameterGrid(config)
        friction, mass = grid.get_params_by_rank(0)  # (1.5, 0.5)
        friction, mass = grid.get_params_by_rank(1)  # (2.0, 0.5)
        friction, mass = grid.get_params_by_rank(2)  # (2.5, 0.5)
        friction, mass = grid.get_params_by_rank(3)  # (1.5, 1.0)
    """

    def __init__(self, config: ParameterGridConfig):
        """
        初始化参数网格

        :param config: 参数网格配置
        """
        self.config = config
        # 生成笛卡尔积：[(friction1, mass1), (friction1, mass2), ...]
        self.grid = [
            (friction, mass) for friction in config.frictions for mass in config.masses
        ]

    def get_params_by_rank(self, rank: int) -> tuple[float, float]:
        """
        根据 rank 获取参数组合（循环映射）

        如果 rank 超出范围，会循环映射到网格内。

        :param rank: 环境在 VecEnv 中的 rank
        :return: (friction, mass) 元组
        """
        idx = rank % len(self.grid)
        return self.grid[idx]

    def get_total_combinations(self) -> int:
        """
        获取参数组合总数

        :return: 组合总数
        """
        return len(self.grid)

