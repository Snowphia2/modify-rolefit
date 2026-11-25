"""
斜坡地形角度课程学习运行配置

训练：30M 步，使用 SlopeCurriculumPlaybook
- 0-20M：平地基础训练
- 20M-22M：小角度（0°-5°）
- 22M-26M：中角度（5°-10°）
- 26M-30M：大角度（10°-15°）

评估：30 rank 斜坡网格（0.5°-15°）
"""

from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.multiwalker_slope_terrain import (
    MultiWalkerSlopeTerrainEnv,
    SlopeTerrainRunConfig,
)


@dataclass
class RunConfig(SlopeTerrainRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MultiWalkerSlopeTerrainEnv.run(cfg)


if __name__ == "__main__":
    main()
