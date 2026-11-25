"""预先固定的六组冻结策略试验；与示例preset分开，避免更改旧实验定义。"""

from typing import Literal

import sumolib
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.envs.sumo.disturbances import (
    DirectionalSurgeParams, DisturbanceParams, RoadSlowdownParams,
    TemporaryLaneClosureParams, disturbance_spec,
)

from .exp_config import Ingolstadt21EnvConfig

Experiment = Literal['normal', 'surge', 'slowdown', 'closure', 'simultaneous', 'staggered']
EXPERIMENTS: tuple[Experiment, ...] = ('normal', 'surge', 'slowdown', 'closure', 'simultaneous', 'staggered')


def experiment_specs(name: Experiment) -> list[PlaybookSpec]:
    """不读取评价结果；所有方法使用同一静态扰动定义。"""
    if name not in EXPERIMENTS:
        raise ValueError(name)
    if name == 'normal':
        return []
    combined = name in ('simultaneous', 'staggered')
    params = DisturbanceParams()
    if name == 'surge' or combined:
        net = sumolib.net.readNet(Ingolstadt21EnvConfig().net_file)
        path, _ = net.getShortestPath(net.getEdge('10425609#0'), net.getEdge('-128361102#1'), vClass='passenger')
        if path is None:
            raise ValueError('Cannot construct J16 passenger route')
        params.surges.append(DirectionalSurgeParams(
            name='j16_source_surge', start_s=900, end_s=1500,
            source_edge='10425609#0', route_edges=[edge.getID() for edge in path], extra_vehicles_per_s=.2,
        ))
    if name == 'slowdown' or combined:
        start, end = (1200, 1800) if name == 'staggered' else (900, 1500)
        params.slowdowns.append(RoadSlowdownParams(
            name='j16_downstream_slowdown', start_s=start, end_s=end,
            edge_id='201963537#1', speed_factor=.2,
        ))
    if name == 'closure' or combined:
        start, end = (1500, 2100) if name == 'staggered' else (900, 1500)
        # 单项关闭相连下游车道；组合试验在另一道路上加入独立故障。
        lane = '128361109#1_1' if combined else '201963537#1_2'
        params.closures.append(TemporaryLaneClosureParams(
            name='temporary_lane_fault', start_s=start, end_s=end, lane_id=lane,
        ))
    return [disturbance_spec(params)]


def disturbance_end(name: Experiment) -> int:
    return 2100 if name == 'staggered' else 1500 if name != 'normal' else 0
