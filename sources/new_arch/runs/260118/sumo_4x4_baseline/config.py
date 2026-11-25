"""
SUMO 4x4 Grid Baseline 训练配置

Baseline 配置：
- 使用 4x4 网格场景（16 个交通信号灯节点）
- 关闭扩展观测（extended_obs_enabled=False）
- 关闭暂态奖励（transient_reward_enabled=False）
- 保留课程学习 Playbook（与主实验相同）
- 使用原始 pressure reward 和标准观测空间
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl.framework.core.configs.configs import WandbConfig
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleEnv,
    SumoMultiScaleConfig,
)
from mmarl_custom.customized_envs.sumo_multi_scale.exp_config import (
    SumoMultiScaleEnvConfig,
    SumoSceneScale,
    SumoMultiScaleEvalEnvConfig,
)


@dataclass
class RunConfig(SumoMultiScaleConfig):
    """本次运行配置：4x4 Grid Baseline"""

    mode: RunMode = RunMode.TRAIN

    # 覆盖为 4x4 场景 + Baseline 配置
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(
            scale=SumoSceneScale.LARGE_4x4,
            extended_obs_enabled=False,  # Baseline：关闭扩展观测
            transient_reward_enabled=False,  # Baseline：关闭暂态奖励
        )
    )

    eval_env_cfg: SumoMultiScaleEvalEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEvalEnvConfig(
            scale=SumoSceneScale.LARGE_4x4,
            extended_obs_enabled=False,  # Baseline：关闭扩展观测
            transient_reward_enabled=False,  # Baseline：关闭暂态奖励
        )
    )

    # 更新 wandb 配置（标记为 baseline 组）
    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=True,
            project="mmarl-sumo-multi-scale",
            group="baseline",  # 标记为 baseline 组
            tags=["baseline", "4x4", "sumo"],
            sync_tensorboard=True,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    SumoMultiScaleEnv.run(cfg)


if __name__ == "__main__":
    main()
