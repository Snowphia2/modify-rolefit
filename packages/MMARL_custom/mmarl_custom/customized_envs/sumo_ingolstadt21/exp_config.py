"""复用Ingolstadt7的训练方法，将场景和轨迹输出切换为21控制器。"""

from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from mmarl_custom.customized_envs.sumo_ingolstadt.exp_config import (
    IngolstadtAlgoConfig, IngolstadtConfig, IngolstadtEnvConfig,
)
from mmarl_custom.customized_envs.sumo_ingolstadt.dtde_config import DTDEAlgoConfig


def trajectory_directory(method: str) -> str:
    return datetime.now(ZoneInfo('Asia/Shanghai')).strftime(
        f'outputs-2609/%y%m%d/ingolstadt21_{method}/trajectories/run_%H%M%S',
    )


@dataclass
class Ingolstadt21EnvConfig(IngolstadtEnvConfig):
    net_file: str = 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.net.xml'
    route_file: str = 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt21/ingolstadt21.rou.xml'
    sumo_warnings: bool = True


@dataclass
class Ingolstadt21DTDEEnvConfig(Ingolstadt21EnvConfig):
    decentralized: bool = True


@dataclass
class Ingolstadt21Config(IngolstadtConfig):
    env_cfg: IngolstadtEnvConfig = field(default_factory=lambda: Ingolstadt21EnvConfig(
        trajectory_dir=trajectory_directory('mappo'),
    ))
    eval_env_cfg: IngolstadtEnvConfig = field(default_factory=Ingolstadt21EnvConfig)


@dataclass
class Ingolstadt21DTDEConfig(Ingolstadt21Config):
    env_cfg: IngolstadtEnvConfig = field(default_factory=lambda: Ingolstadt21DTDEEnvConfig(
        trajectory_dir=trajectory_directory('ippo_dtde'),
    ))
    eval_env_cfg: IngolstadtEnvConfig = field(default_factory=Ingolstadt21DTDEEnvConfig)
    train_algo_cfg: IngolstadtAlgoConfig = field(default_factory=DTDEAlgoConfig)
    eval_algo_cfg: IngolstadtAlgoConfig = field(default_factory=DTDEAlgoConfig)
