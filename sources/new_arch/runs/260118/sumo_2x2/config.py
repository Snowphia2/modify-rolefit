"""
SUMO 2x2 Grid 训练配置

使用 2x2 网格场景（4 个交通信号灯节点）的 SUMO 交通控制实验。
场景特性：
- 节点数：4（junction IDs: 1, 2, 5, 6）
- 场景文件：2x2grid
- 扰动强度：surge 10-30 辆，lane_ids 根据场景自动调整
"""

from dataclasses import dataclass, field

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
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
    """本次运行配置：2x2 Grid 场景"""

    mode: RunMode = RunMode.TRAIN

    # 覆盖默认场景为 SMALL_2x2
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(scale=SumoSceneScale.SMALL_2x2)
    )
    eval_env_cfg: SumoMultiScaleEvalEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEvalEnvConfig(
            scale=SumoSceneScale.SMALL_2x2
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
