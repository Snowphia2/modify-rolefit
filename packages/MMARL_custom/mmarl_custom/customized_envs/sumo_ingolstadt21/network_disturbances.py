"""全路网独立补偿版场景：三个扰动分布于J16、J08和J14，单项与组合位置一致。"""

from typing import cast

from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl_custom.envs.sumo.disturbances import DisturbanceParams
from .disturbance_experiments import Experiment, experiment_specs


def network_experiment_specs(name: Experiment) -> list[PlaybookSpec]:
    specs = experiment_specs(name)
    for spec in specs:
        params = cast(DisturbanceParams, spec.params)
        for slowdown in params.slowdowns:
            slowdown.name = 'j08_road_slowdown'
            slowdown.edge_id = '-24693977#1'
        for closure in params.closures:
            closure.name = 'j14_lane_fault'
            closure.lane_id = '128361109#1_1'
    return specs
