"""真实一小时需求，集中 critic 与仅本地输入的 actor。"""

from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from mmarl.framework.core.configs.algo_configs import BaseMAPPOAlgoConfig, PPOParamConfig
from mmarl.framework.core.configs.configs import (
    CheckpointConfig, DeviceConfig, EvalConfig, ModelConfig, SeedConfig, TrainConfig, WandbConfig,
)
from mmarl.framework.core.configs.hydra_config import HydraRunConfig
from mmarl.framework.envs.sumo.mmarl.config import SumoEnvConfig


@dataclass
class IngolstadtEnvConfig(SumoEnvConfig):
    decentralized: bool = False
    net_file: str = 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt7/ingolstadt7.net.xml'
    route_file: str = 'packages/SUMO/sumo_rl/nets/RESCO/ingolstadt7/ingolstadt7.rou.xml'
    begin_time: int = 57600
    num_seconds: int = 3600
    delta_time: int = 10
    yellow_time: int = 3
    min_green: int = 5
    max_green: int = 60
    enforce_max_green: bool = True
    reward_fn: str = 'queue'
    additional_sumo_cmd: str = '--no-step-log true --duration-log.disable true'
    trajectory_dir: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.max_cycles = self.num_seconds // self.delta_time

    def get_interface_class(self) -> type:
        from mmarl_custom.envs.sumo.interface import HeterogeneousSumoInterface
        return HeterogeneousSumoInterface

    def to_harl_env_args(self) -> dict:
        args = super().to_harl_env_args()
        if self.decentralized:
            args['state_type'] = 'FP'
        return args


@dataclass
class IngolstadtAlgoConfig(BaseMAPPOAlgoConfig):
    seed: SeedConfig = field(default_factory=lambda: SeedConfig(seed=11))
    device: DeviceConfig = field(default_factory=lambda: DeviceConfig(cuda=True, torch_threads=2))
    train: TrainConfig = field(default_factory=lambda: TrainConfig(
        n_rollout_threads=4, num_env_steps=100_000, episode_length=360,
        log_interval=1, eval_interval=5,
    ))
    eval: EvalConfig = field(default_factory=lambda: EvalConfig(
        use_eval=True, n_eval_rollout_threads=1, eval_episodes=1,
    ))
    model: ModelConfig = field(default_factory=lambda: ModelConfig(hidden_sizes=[64, 64]))
    algo: PPOParamConfig = field(default_factory=lambda: PPOParamConfig(
        gamma=0.99, share_param=True, fixed_order=True, ppo_epoch=5,
        actor_num_mini_batch=2, critic_num_mini_batch=2,
    ))


@dataclass
class IngolstadtConfig(HydraRunConfig):
    env_cfg: IngolstadtEnvConfig = field(default_factory=lambda: IngolstadtEnvConfig(
        trajectory_dir=datetime.now(ZoneInfo('Asia/Shanghai')).strftime(
            'outputs-2609/%y%m%d/ingolstadt7_mappo/trajectories/run_%H%M%S',
        ),
    ))
    eval_env_cfg: IngolstadtEnvConfig = field(default_factory=IngolstadtEnvConfig)
    train_algo_cfg: IngolstadtAlgoConfig = field(default_factory=IngolstadtAlgoConfig)
    eval_algo_cfg: IngolstadtAlgoConfig = field(default_factory=IngolstadtAlgoConfig)
    wandb: WandbConfig = field(default_factory=lambda: WandbConfig(enabled=False))
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
