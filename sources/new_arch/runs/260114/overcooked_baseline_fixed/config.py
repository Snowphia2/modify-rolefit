"""
Overcooked Baseline Fixed 运行配置

修复版 baseline：优化超参数，训练步数 2M。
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
    本次运行配置：使用修复后的超参数

    优化内容：
    - num_env_steps: 2M（从 40M 降低）
    - lr: 0.0005（从 0.001 降低）
    - critic_lr: 0.0002（从 0.0005 降低）
    - actor_num_mini_batch: 4（从 1 增加）
    - max_grad_norm: 0.5（从 10.0 收紧）
    - ppo_epoch: 5（从 10 减少）
    - use_linear_lr_decay: True（启用学习率衰减）

    使用嵌套结构，可以通过 Hydra 命令行覆盖任何字段：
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
    OvercookedBaselineEnv.run(cfg)


if __name__ == "__main__":
    main()
