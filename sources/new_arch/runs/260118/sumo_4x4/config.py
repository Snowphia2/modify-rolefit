"""
SUMO 4x4 Grid 训练配置

使用 4x4 网格场景（16 个交通信号灯节点）的 SUMO 交通控制实验。
场景特性：
- 节点数：16（junction IDs: A0-A3, B0-B3, C0-C3, D0-D3）
- 场景文件：RESCO/grid4x4
- 扰动强度：surge 40-120 辆，lane_ids 根据场景自动调整
"""

from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.sumo_multi_scale import (
    SumoMultiScaleEnv,
    SumoMultiScaleConfig,
)


@dataclass
class RunConfig(SumoMultiScaleConfig):
    """本次运行配置：4x4 Grid 场景（默认）"""

    mode: RunMode = RunMode.TRAIN

    # 使用默认的 LARGE_4x4，无需额外覆盖


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    SumoMultiScaleEnv.run(cfg)


if __name__ == "__main__":
    main()
