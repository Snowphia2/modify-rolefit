"""
MultiWalker 暂态 Baseline 运行配置

使用原始 31 维观测 + Curriculum Learning（课程学习）。

运行命令：
    uv run -m sources.new_arch.runs.260102.transient_baseline.config

命令行参数覆盖：
    # 修改 walker 数量
    uv run -m sources.new_arch.runs.260102.transient_baseline.config env_cfg.n_walkers=4

    # 修改 gamma
    uv run -m sources.new_arch.runs.260102.transient_baseline.config train_algo_cfg.algo.gamma=0.999

    # 评估模式
    uv run -m sources.new_arch.runs.260102.transient_baseline.config mode=eval \
        checkpoint.from_experiment=transient_baseline
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.multiwalker_transient_baseline import (
    MultiWalkerTransientBaselineEnv,
    TransientBaselineRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(TransientBaselineRunConfig):
    """
    本次运行配置：覆盖默认参数

    使用嵌套结构，可以通过 Hydra 命令行覆盖任何字段：
    - mode=train
    - env_cfg.scenario=raw
    - env_cfg.max_cycles=1000
    - train_algo_cfg.algo.gamma=0.99
    - wandb.project=my_project
    """

    mode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MultiWalkerTransientBaselineEnv.run(cfg)


if __name__ == "__main__":
    main()

