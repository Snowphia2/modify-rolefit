"""
Overcooked Transient 运行配置

支持订单激增事件和课程学习的 Overcooked 环境。

课程学习阶段（总训练 2M 步）：
- Stage 1 (0-500k): 无扰动，基础训练
- Stage 2 (500k-1M): 轻度订单激增（1-2 个 bonus order）
- Stage 3 (1M-1.5M): 中度订单激增（2-3 个 bonus order）
- Stage 4 (1.5M-2M): 重度订单激增（3 个 bonus order + 更高倍数）
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.overcooked_transient import (
    OvercookedTransientEnv,
    OvercookedTransientConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(OvercookedTransientConfig):
    """
    本次运行配置：使用课程学习

    课程学习配置在 env_cfg.playbook_specs 中定义。
    可以通过 Hydra 命令行覆盖任何字段：
    - mode=train
    - env_cfg.layout_name=asymmetric_advantages
    - wandb.project=my_project
    """

    mode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    OvercookedTransientEnv.run(cfg)


if __name__ == "__main__":
    main()
