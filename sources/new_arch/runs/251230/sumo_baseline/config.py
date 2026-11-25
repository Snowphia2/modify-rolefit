"""
SUMO baseline 运行配置

使用 Hydra 配置系统，支持命令行覆盖。
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.sumo_baseline import SumoBaselineEnv, SumoBaselineConfig
from mmarl.framework.core.configs.hydra_config import RunMode

@dataclass
class RunConfig(SumoBaselineConfig):
    """本次运行配置：覆盖默认参数"""
    mode = RunMode.TRAIN

cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)

@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    SumoBaselineEnv.run(cfg)

if __name__ == "__main__":
    main()

