"""
MAPDN Curriculum W/O Phase 环境运行配置

消融实验 1：去掉 phase indicator 和 phase reward
- 保留：voltage 和 dv 观测 + outage one-hot
- 去掉：phase indicator（观测中的 phase 维度）和 phase reward
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_curriculum_wo_phase import (
    MapdnCurriculumWoPhaseEnv,
)
from mmarl_custom.customized_envs.mapdn_curriculum_wo_phase.exp_config import (
    MapdnCurriculumWoPhaseConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(MapdnCurriculumWoPhaseConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnCurriculumWoPhaseEnv.run(cfg)


if __name__ == "__main__":
    main()
