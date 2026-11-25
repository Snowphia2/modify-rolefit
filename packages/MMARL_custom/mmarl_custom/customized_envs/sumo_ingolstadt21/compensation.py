"""21路口补偿场景组装；J16映射集中在场景层。"""

from pathlib import Path
from typing import Any

from mmarl_custom.envs.sumo.compensation import CompensationRuntime, CompensationSettings, build_compensation
from mmarl_custom.envs.sumo.telemetry import ApproachConfig, SumoApproachSensor


J16_APPROACH = ApproachConfig(
    signal_id='gneJ143', source_edge='10425609#0',
    approach_edges=('10425609#0', '10425609#1'),
    connector_edges=('10425609#0', '10425609#1'), signal_links=(0, 1, 2),
)


def create_compensation(env: Any, output: Path, settings: CompensationSettings) -> CompensationRuntime:
    sensor = SumoApproachSensor(env.root_env, Path(env.config.net_file), Path(env.config.route_file),
                                J16_APPROACH, settings.controller.target_phase)
    return build_compensation(sensor, env.agents, output, settings)
