"""独立 PPO：本地观测、本地奖励、独立 actor/critic。"""

from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from .exp_config import IngolstadtAlgoConfig, IngolstadtConfig, IngolstadtEnvConfig


@dataclass
class DTDEEnvConfig(IngolstadtEnvConfig):
    decentralized: bool = True


@dataclass
class DTDEAlgoConfig(IngolstadtAlgoConfig):
    def __post_init__(self) -> None:
        self.algo.share_param = False


@dataclass
class IngolstadtDTDEConfig(IngolstadtConfig):
    env_cfg: IngolstadtEnvConfig = field(default_factory=lambda: DTDEEnvConfig(
        trajectory_dir=datetime.now(ZoneInfo('Asia/Shanghai')).strftime(
            'outputs-2609/%y%m%d/ingolstadt7_ippo_dtde/trajectories/run_%H%M%S',
        ),
    ))
    eval_env_cfg: IngolstadtEnvConfig = field(default_factory=DTDEEnvConfig)
    train_algo_cfg: IngolstadtAlgoConfig = field(default_factory=DTDEAlgoConfig)
    eval_algo_cfg: IngolstadtAlgoConfig = field(default_factory=DTDEAlgoConfig)
