"""
课程学习扰动系统测试配置

测试全局步数追踪和课程学习 Playbook 的集成。
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore
from mmarl_custom.customized_envs.multiwalker_transient import (
    MultiWalkerTransientEnv,
    TransientEnvRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(TransientEnvRunConfig):
    """本次运行配置：测试课程学习"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数：一行调用即可运行"""
    MultiWalkerTransientEnv.run(cfg)


if __name__ == "__main__":
    main()

