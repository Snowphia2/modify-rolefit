"""
MAPDN case33 自然场景基线配置

目标：
- 使用 case33_3min_final
- 不添加任何扰动
- 默认复用现有 baseline checkpoint
- 尽量只通过配置完成
"""

from pathlib import Path
from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.configs import CheckpointConfig, WandbConfig
from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.mapdn_baseline import (
    MapdnBaselineConfig,
    MapdnBaselineEnv,
)
from mmarl_custom.customized_envs.mapdn_baseline.exp_config import MapdnBaselineEnvConfig


BASELINE_CHECKPOINT = str(Path(__file__).resolve().parents[5] / "mmarl_models/mapdn_baseline_raw/models")


@dataclass
class RunConfig(MapdnBaselineConfig):
    """case33 无扰动自然场景 run 配置"""

    mode: RunMode = RunMode.EVAL

    env_cfg: MapdnBaselineEnvConfig = field(
        default_factory=lambda: MapdnBaselineEnvConfig(
            scenario="case33_3min_final",
            max_cycles=240,
        )
    )

    checkpoint: CheckpointConfig = field(
        default_factory=lambda: CheckpointConfig(
            path=BASELINE_CHECKPOINT,
        )
    )

    wandb: WandbConfig = field(
        default_factory=lambda: WandbConfig(
            enabled=False,
            project="mmarl-mapdn",
            group="case33-natural-baseline",
            tags=["mapdn", "case33", "natural", "baseline"],
            sync_tensorboard=False,
        )
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    cfg.env_cfg.metric_cfgs = cfg.env_cfg.get_default_metric_specs()
    MapdnBaselineEnv.run(cfg)


if __name__ == "__main__":
    main()
