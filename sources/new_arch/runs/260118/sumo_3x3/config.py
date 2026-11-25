"""
SUMO 3x3 Grid 训练配置

使用 3x3 网格场景（9 个交通信号灯节点）的 SUMO 交通控制实验。
场景特性：
- 节点数：9（junction IDs: 0-8）
- 场景文件：3x3grid
- 扰动强度：surge 20-60 辆，lane_ids 根据场景自动调整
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
    SumoMultiScaleEvalEnvConfig,
    SumoSceneScale,
)


@dataclass
class RunConfig(SumoMultiScaleConfig):
    """本次运行配置：3x3 Grid 场景"""

    mode: RunMode = RunMode.TRAIN

    # 覆盖默认场景为 MEDIUM_3x3
    env_cfg: SumoMultiScaleEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEnvConfig(scale=SumoSceneScale.MEDIUM_3x3)
    )
    eval_env_cfg: SumoMultiScaleEvalEnvConfig = field(
        default_factory=lambda: SumoMultiScaleEvalEnvConfig(
            scale=SumoSceneScale.MEDIUM_3x3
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
