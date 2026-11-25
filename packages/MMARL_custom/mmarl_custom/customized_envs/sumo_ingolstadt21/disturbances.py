"""21路网独立扰动示例；默认参数仅用于实验起点，不代表已筛选的最优场景。"""

from typing import Literal

import sumolib
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.envs.sumo.disturbances import (
    DirectionalSurgeParams, DisturbanceParams, RoadSlowdownParams,
    TemporaryLaneClosureParams, disturbance_spec,
)

from .exp_config import Ingolstadt21EnvConfig

Scenario = Literal['surge', 'slowdown', 'closure', 'multi']


def preset(scenario: Scenario, *, start_s: float = 900, end_s: float = 1500) -> PlaybookSpec:
    """单项预设彼此独立；multi在三条不同道路上组合，配置均可自行替换。"""
    params = DisturbanceParams()
    window = dict(start_s=start_s, end_s=end_s)
    if scenario in ('surge', 'multi'):
        net = sumolib.net.readNet(Ingolstadt21EnvConfig().net_file)
        path, _ = net.getShortestPath(net.getEdge('124812856#0'), net.getEdge('-128361102#1'), vClass='passenger')
        if path is None:
            raise ValueError('No passenger route for preset source/destination')
        params.surges.append(DirectionalSurgeParams(
            name='entry_surge', source_edge='124812856#0', route_edges=[e.getID() for e in path],
            extra_vehicles_per_s=0.1, **window,
        ))
    if scenario in ('slowdown', 'multi'):
        params.slowdowns.append(RoadSlowdownParams(
            name='road_slowdown', edge_id='201089423#0', speed_factor=0.5, **window,
        ))
    if scenario in ('closure', 'multi'):
        params.closures.append(TemporaryLaneClosureParams(
            name='lane_closure', lane_id='128361109#1_1', **window,
        ))
    if scenario not in ('surge', 'slowdown', 'closure', 'multi'):
        raise ValueError(f'Unknown scenario: {scenario}')
    return disturbance_spec(params)
