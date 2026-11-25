"""
EpisodeSuccessMetric：统计 Episode 成功情况

记录每个 episode 是否成功（完成 max_cycles 且无 walker fall），
用于评估 policy 在不同参数组合下的成功率。
"""

from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from mmarl.framework.core.env.plugins.core.metrics.base_metric import (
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
class EpisodeSuccessParams(BaseMetricParams):
    """
    EpisodeSuccessMetric 参数配置
    """
    pass


class EpisodeSuccessMetric(MultiWalkerBaseMetric):
    """
    EpisodeSuccessMetric：统计 Episode 成功情况
    
    在 episode 结束时记录是否成功：
    - 成功条件：完成 max_cycles 且无 walker fall
    - 记录详细数据：success, angle, slope_length, step, any_fall
    """
    
    def __init__(
        self,
        params: EpisodeSuccessParams | None = None,
        statistics_config: StatisticsConfig | None = None,
        name: str = "episode_success",
    ) -> None:
        """
        初始化 EpisodeSuccessMetric
        
        :param params: 参数配置
        :param statistics_config: 统计配置，如果为 None 则使用默认配置
        :param name: Metric 名称
        """
        # 如果没有提供统计配置，使用默认配置
        if statistics_config is None:
            statistics_config = StatisticsConfig(
                choices=["cnt", "avg"],
            )
        
        super().__init__(
            params=params,
            statistics_config=statistics_config,
            name=name,
        )
        # 存储每个 episode 的详细数据
        self._episode_data: list[dict[str, Any]] = []
    
    def after_step(
        self, transition: "MultiWalkerStepTransition"
    ) -> float | None:  # type: ignore[override]
        """
        Step 时不记录数据，只在 episode 结束时记录
        
        :param transition: Step 转换数据结构（MultiWalker 专用类型）
        :return: None，不在此处记录数据
        """
        return None
    
    def on_episode_end(self, episode_stats: dict[str, Any]) -> None:
        """
        Episode 结束时记录成功情况
        
        :param episode_stats: 包含 episode 统计信息的字典，应包含：
            - success: 是否成功（由 MMARLEnvInterfaceWithPluginsBase 计算）
            - step: 当前步数
            - max_cycles: 最大周期数
            - any_fall: 是否有 walker fall
            - angle: 当前测试角度
            - slope_length: 当前测试坡长
        """
        success = episode_stats.get("success", False)
        step = episode_stats.get("step")
        any_fall = episode_stats.get("any_fall", False)
        angle = episode_stats.get("angle")
        slope_length = episode_stats.get("slope_length")
        
        # 记录详细数据
        self._episode_data.append({
            "success": success,
            "angle": angle,
            "slope_length": slope_length,
            "step": step,
            "any_fall": any_fall,
        })
    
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

