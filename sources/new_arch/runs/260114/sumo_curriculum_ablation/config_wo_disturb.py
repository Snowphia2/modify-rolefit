"""
SUMO Curriculum W/O Disturb 环境运行配置

消融实验 2：去掉 disturb observation（t_max 和 dt_max）
- 保留：phase indicator 和 phase reward
- 去掉：disturb observation（t_max 和 dt_max）
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.sumo_curriculum_wo_disturb import (
    SumoCurriculumWoDisturbEnv,
)
from mmarl_custom.customized_envs.sumo_curriculum_wo_disturb.exp_config import (
    SumoCurriculumWoDisturbConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(SumoCurriculumWoDisturbConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    SumoCurriculumWoDisturbEnv.run(cfg)


if __name__ == "__main__":
    main()
