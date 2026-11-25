"""
MAPDN case33 轻度负荷上升场景：从 baseline checkpoint 续训 1M 步。
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import TrainConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.mapdn_transient import MapdnTransientEnv

from common import BaseResumeRunConfig, ResumeTrainAlgoConfig


@dataclass
class Train1mAlgoConfig(ResumeTrainAlgoConfig):
    train: TrainConfig = field(
        default_factory=lambda: TrainConfig(
            num_env_steps=1_000_000,
            n_rollout_threads=20,
            episode_length=240,
        )
    )


@dataclass
class RunConfig(BaseResumeRunConfig):
    mode: RunMode = RunMode.TRAIN
    train_algo_cfg: Train1mAlgoConfig = field(default_factory=Train1mAlgoConfig)
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-mapdn",
            group="case33-load-rise-resume-1m",
            tags=["mapdn", "case33", "load_rise", "resume", "1m"],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    MapdnTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
