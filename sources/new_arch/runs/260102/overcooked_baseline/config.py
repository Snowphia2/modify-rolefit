"""
Overcooked Baseline 运行配置

使用 Hydra 管理配置，一行调用即可运行。
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.overcooked_baseline import (
    OvercookedBaselineEnv,
    OvercookedBaselineConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(OvercookedBaselineConfig):
    """
    本次运行配置：覆盖默认参数

    使用嵌套结构，可以通过 Hydra 命令行覆盖任何字段：
    - mode=train
    - env_cfg.layout_name=asymmetric_advantages
    - env_cfg.horizon=500
    - env_cfg.max_cycles=500
    - algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    mode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    OvercookedBaselineEnv.run(cfg)


if __name__ == "__main__":
    main()



