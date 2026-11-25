"""
暂态参数网格生成器

用于生成单扰动参数列表，支持 rank → 参数映射。
适配暂态扰动测试：4 Weight + 6 Outage = 10 种组合

每次只启用一个扰动：
- Weight 扰动：按 scale（L/S/NL/NS）区分
- Outage 扰动：3 walker × 2 幅度（L/S）= 6 种
"""

from dataclasses import dataclass


@dataclass
class TransientParameterGridConfig:
    """
    暂态参数网格配置

    :param weight_scales: Weight 尺度列表（如 ["L", "S", "NL", "NS"]）
    :param outage_walker_indices: Outage Walker 索引列表（如 [0, 1, 2]）
    :param outage_scales: Outage 幅度列表（如 ["L", "S"]）
    """

    weight_scales: list[str]
    outage_walker_indices: list[int]
    outage_scales: list[str]  # L = 1.0（完全失效），S = 0.2（轻微）


@dataclass
class TransientGridEntry:
    """
    参数网格条目

    :param weight_scale: Weight 尺度（None 表示不启用）
    :param outage_walker_idx: Outage Walker 索引（None 表示不启用）
    :param outage_scale: Outage 幅度尺度（None 表示不启用）
    """

    weight_scale: str | None
    outage_walker_idx: int | None
    outage_scale: str | None


class TransientParameterGrid:
    """
    暂态参数网格：生成单扰动参数列表（每次只启用一个扰动）

    使用示例：
        config = TransientParameterGridConfig(
            weight_scales=["L", "S", "NL", "NS"],
            outage_walker_indices=[0, 1, 2],
            outage_scales=["L", "S"],
        )
        grid = TransientParameterGrid(config)
        # 前 4 个是 Weight-only
        entry = grid.get_params_by_rank(0)  # weight_scale="L"
        entry = grid.get_params_by_rank(3)  # weight_scale="NS"
        # 后 6 个是 Outage-only（3 walker × 2 幅度）
        entry = grid.get_params_by_rank(4)  # walker_idx=0, scale="L"
        entry = grid.get_params_by_rank(5)  # walker_idx=0, scale="S"
        entry = grid.get_params_by_rank(6)  # walker_idx=1, scale="L"
        ...
    """

    def __init__(self, config: TransientParameterGridConfig):
        """
        初始化暂态参数网格

        :param config: 参数网格配置
        """
        self.config = config
        self.grid: list[TransientGridEntry] = []

        # ════════════════════════════════════════════════════════════════
        # Weight-only：按 scale 区分
        # ════════════════════════════════════════════════════════════════
        for weight_scale in config.weight_scales:
            self.grid.append(
                TransientGridEntry(
                    weight_scale=weight_scale,
                    outage_walker_idx=None,
                    outage_scale=None,
                )
            )

        # ════════════════════════════════════════════════════════════════
        # Outage-only：3 walker × 2 幅度 = 6 种
        # ════════════════════════════════════════════════════════════════
        for walker_idx in config.outage_walker_indices:
            for outage_scale in config.outage_scales:
                self.grid.append(
                    TransientGridEntry(
                        weight_scale=None,
                        outage_walker_idx=walker_idx,
                        outage_scale=outage_scale,
                    )
                )

    def get_params_by_rank(self, rank: int) -> TransientGridEntry:
        """
        根据 rank 获取参数组合（循环映射）

        如果 rank 超出范围，会循环映射到网格内。

        :param rank: 环境在 VecEnv 中的 rank
        :return: TransientGridEntry 参数条目
        """
        idx = rank % len(self.grid)
        return self.grid[idx]

    def get_total_combinations(self) -> int:
        """
        获取参数组合总数

        :return: 组合总数（4 Weight + 6 Outage = 10）
        """
        return len(self.grid)
