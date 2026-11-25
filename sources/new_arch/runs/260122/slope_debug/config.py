"""
斜坡地形调试运行配置

使用 DEBUG 模式进行交互式调试，可以一步一步查看数据。
"""

from dataclasses import dataclass

import hydra
from hydra.core.config_store import ConfigStore

from mmarl.framework.core.configs.hydra_config import RunMode
from mmarl_custom.customized_envs.multiwalker_slope_terrain import (
    MultiWalkerSlopeTerrainEnv,
    SlopeTerrainRunConfig,
)
from .debug_handler import SlopeTerrainDebugHandler


@dataclass
class RunConfig(SlopeTerrainRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.DEBUG


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：创建 Handler 并运行"""
    # 创建调试处理器
    handler = SlopeTerrainDebugHandler()

    # 运行调试模式
    MultiWalkerSlopeTerrainEnv.run(cfg, debug_handler=handler)

    # 运行结束后可以访问收集的数据
    print("\n=== 调试完成 ===")
    print(f"收集了 {len(handler.episode_summaries)} 个 episode 的数据")
    if len(handler.episode_summaries) > 0:
        print(f"第一个 episode 有 {len(handler.episode_summaries[0]['step_data'])} 步数据")


if __name__ == "__main__":
    main()
