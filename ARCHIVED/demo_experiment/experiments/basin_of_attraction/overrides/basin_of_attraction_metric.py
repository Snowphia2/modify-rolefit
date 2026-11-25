"""
BasinOfAttractionMetric：吸引域汇总统计

统计各参数组合的成功率，生成吸引域分析结果。
"""

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.metrics.base_metric import (
    BaseMetricParams,
    StatisticsConfig,
)
from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
    MultiWalkerBaseMetric,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.metrics.base_metric import (
        MultiWalkerStepTransition,
    )


@dataclass
class BasinOfAttractionMetricParams(BaseMetricParams):
    """
    BasinOfAttractionMetric 参数配置
    """

    pass


class BasinOfAttractionMetric(MultiWalkerBaseMetric):
    """
    BasinOfAttractionMetric：吸引域汇总统计

    收集每个 episode 的成功情况，按参数组合（角度 × 坡长）分组统计成功率。
    """

    def __init__(
        self,
        params: BasinOfAttractionMetricParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "basin_of_attraction",
    ) -> None:
        """
        初始化 BasinOfAttractionMetric

        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置（不计算统计，只收集数据）
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=[],  # 不计算统计，只收集数据
            )

        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )
        # 存储每个 episode 的数据
        self._episode_data: list[dict[str, Any]] = []

    def after_step(self, transition: "MultiWalkerStepTransition") -> float | None:  # type: ignore[override]
        """
        Step 时不记录数据，只在 episode 结束时记录

        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: None，不在此处记录数据
        """
        return None

    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        收集每个 episode 的数据

        :param episode_stats: 包含 episode 统计信息的字典，应包含：
            - success: 是否成功
            - angle: 当前测试角度
            - slope_length: 当前测试坡长
        """
        self._episode_data.append(
            {
                "success": episode_stats.get("success", False),
                "angle": episode_stats.get("angle"),
                "slope_length": episode_stats.get("slope_length"),
            }
        )

    def result(self) -> dict[str, Any]:
        """
        生成吸引域统计结果

        按 (angle, slope_length) 分组统计成功率。

        :return: 统计结果字典，键为 "angle_{angle}_length_{length}"，值为成功率
        """
        if not self._episode_data:
            return {}

        # 按 (angle, slope_length) 分组统计成功率
        grouped = defaultdict(lambda: {"total": 0, "success": 0})
        for data in self._episode_data:
            angle = data.get("angle")
            slope_length = data.get("slope_length")
            if angle is None or slope_length is None:
                continue

            key = (angle, slope_length)
            grouped[key]["total"] += 1
            if data.get("success", False):
                grouped[key]["success"] += 1

        # 计算成功率
        result = {}
        for (angle, length), stats in grouped.items():
            success_rate = (
                stats["success"] / stats["total"] if stats["total"] > 0 else 0.0
            )
            result[f"angle_{angle}_length_{length}"] = success_rate

        return result

    def get_episode_data(self) -> list[dict[str, Any]]:
        """
        获取所有 episode 的详细数据

        :return: episode 数据列表
        """
        return self._episode_data.copy()

    def reset(self) -> None:
        """
        重置内部状态

        清空存储的 episode 数据，用于下一轮 evaluation。
        """
        super().reset()
        self._episode_data.clear()




