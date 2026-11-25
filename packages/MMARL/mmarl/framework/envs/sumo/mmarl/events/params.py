"""
SUMO Event 参数配置

为每个 Event 定义对应的 Params dataclass，提供类型安全和序列化支持。
"""

from dataclasses import dataclass
from mmarl.framework.core.env.plugins.core.events import BaseEventParams


@dataclass
class LaneCloseParams(BaseEventParams):
    """车道关闭事件参数"""
    lane_id: str = "A2B2_1"  # 要关闭的车道 ID
    waiting_time_threshold: float = 100.0  # 等待时间阈值（秒），超过此值的车辆将被移除
    trigger_step: int | None = None  # 触发步数（None 表示立即触发）


@dataclass
class TrafficSurgeParams(BaseEventParams):
    """流量激增事件参数"""
    trigger_step: int | None = None  # 触发步数（None 表示立即触发）
    num_vehicles: int = 50  # 注入车辆数量
    route_ids: list[str] | None = None  # 目标路由列表（None=随机选择所有可用路由）
    depart_speed: str = "max"  # 出发速度（"max" 或其他数值）
    depart_lane: str = "best"  # 出发车道（"best", "first", "random" 等）


@dataclass
class ContinuousSurgeParams(BaseEventParams):
    """
    持续车流注入事件参数

    每个 control step 按 rate_per_step 注入若干辆车，可处理 < 1 的亚速率。
    适用场景:
        - 评估/render 时让源头车流不断绝（route 文件喂完后仍能持续灌车）
        - 给策略加入"持续高负载"的扰动验证 collapse 行为
    """
    rate_per_step: float = 5.0          # 辆/控制步（支持 float < 1，用累加器处理亚速率）
    route_ids: list[str] | None = None  # 候选路由列表（None=随机选择所有可用路由）
    depart_speed: str = "max"           # 出发速度（"max" 或数值字符串）
    depart_lane: str = "best"           # 出发车道（"best", "first", "random" 等）
    start_step: int | None = None       # 独立使用时的起始步（None=立即开始）
    end_step: int | None = None         # 独立使用时的结束步（None=不限）

