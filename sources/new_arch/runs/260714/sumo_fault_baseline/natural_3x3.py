from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleConfig,
    SumoMultiScaleEnv,
)
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoMultiScaleEnvConfig,
    SumoSceneScale,
)


@dataclass
class Natural3x3EnvConfig(SumoMultiScaleEnvConfig):
    """3x3 自然场景：不注入任何扰动。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = []
        self.eval_playbook_specs = []


@dataclass
class Natural3x3EvalEnvConfig(SumoMultiScaleEnvConfig):
    """3x3 自然场景评估配置：不注入任何扰动。"""

    def __post_init__(self) -> None:
        super().__post_init__()
        self.playbook_specs = []
        self.eval_playbook_specs = []


@dataclass
class RunConfig(SumoMultiScaleConfig):
    """SUMO 3x3 baseline：自然普通场景。"""

    mode: RunMode = RunMode.TRAIN

    env_cfg: Natural3x3EnvConfig = field(
        default_factory=lambda: Natural3x3EnvConfig(
            scale=SumoSceneScale.MEDIUM_3x3,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )
    )
    eval_env_cfg: Natural3x3EvalEnvConfig = field(
        default_factory=lambda: Natural3x3EvalEnvConfig(
            scale=SumoSceneScale.MEDIUM_3x3,
            extended_obs_enabled=False,
            transient_reward_enabled=False,
        )
    )
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-fault-baseline",
            group="natural_3x3",
            tags=["sumo", "3x3", "baseline", "natural"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    SumoMultiScaleEnv.run(cfg)


if __name__ == "__main__":
    main()
