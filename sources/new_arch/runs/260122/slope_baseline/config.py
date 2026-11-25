"""
斜坡地形 Baseline 运行配置

训练：20M 步，纯平地（无 playbook，无斜坡）
评估：普通评估，无 event，无斜坡
"""

from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.multiwalker_slope_terrain import (
    MultiWalkerSlopeTerrainEnv,
    SlopeBaselineRunConfig,
)


@dataclass
class RunConfig(SlopeBaselineRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    # 注意：Baseline 配置使用 SlopeBaselineRunConfig，但 CustomizedEnv 相同
    # 需要在运行时指定使用 SlopeBaselineRunConfig
    MultiWalkerSlopeTerrainEnv.run(cfg)


if __name__ == "__main__":
    main()
