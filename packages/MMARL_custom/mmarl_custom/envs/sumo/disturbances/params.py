"""独立扰动配置；时间单位为回合起点后的仿真秒，窗口为[start_s, end_s)。"""

from dataclasses import dataclass, field
import math
import re

from mmarl.framework.core.env.plugins.core.events import BaseEventParams
from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams


@dataclass
class WindowParams(BaseEventParams):
    name: str = 'disturbance'
    start_s: float = 900
    end_s: float = 1500

    def __post_init__(self) -> None:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', self.name):
            raise ValueError('Event name must contain only letters, digits, underscore or hyphen')
        if not math.isfinite(self.start_s) or not math.isfinite(self.end_s) or not 0 <= self.start_s < self.end_s:
            raise ValueError('Require finite 0 <= start_s < end_s')


@dataclass
class DirectionalSurgeParams(WindowParams):
    """指定完整有向路径，增加固定辆/秒的需求；不是原流量的倍率。"""

    source_edge: str = ''
    route_edges: list[str] = field(default_factory=list)
    extra_vehicles_per_s: float = 0.1

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.source_edge or not self.route_edges or self.route_edges[0] != self.source_edge:
            raise ValueError('Surge route must start at source_edge')
        if not math.isfinite(self.extra_vehicles_per_s) or self.extra_vehicles_per_s <= 0:
            raise ValueError('Extra demand must be finite and positive')


@dataclass
class RoadSlowdownParams(WindowParams):
    """道路各车道限速乘以speed_factor；不声称容量按同倍率下降。"""

    edge_id: str = ''
    speed_factor: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.edge_id or not math.isfinite(self.speed_factor) or not 0 < self.speed_factor < 1:
            raise ValueError('Require an edge and 0 < speed_factor < 1')


@dataclass
class TemporaryLaneClosureParams(WindowParams):
    """关闭一条车道的准入权限；不删车、不强制全网重路由。"""

    lane_id: str = ''

    def __post_init__(self) -> None:
        super().__post_init__()
        if not self.lane_id:
            raise ValueError('lane_id is required')


@dataclass
class DisturbanceParams(BasePlaybookParams):
    surges: list[DirectionalSurgeParams] = field(default_factory=list)
    slowdowns: list[RoadSlowdownParams] = field(default_factory=list)
    closures: list[TemporaryLaneClosureParams] = field(default_factory=list)
