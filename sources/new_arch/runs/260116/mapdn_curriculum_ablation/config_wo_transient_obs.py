"""
MAPDN Curriculum W/O Transient Obs 环境运行配置

消融实验 2：去掉暂态观测（voltage 和 dv）
- 保留：phase indicator 和 phase reward + outage one-hot
- 去掉：voltage 和 dv 观测
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.mapdn_curriculum_wo_transient_obs import (
    MapdnCurriculumWoTransientObsEnv,
)
from mmarl_custom.customized_envs.mapdn_curriculum_wo_transient_obs.exp_config import (
    MapdnCurriculumWoTransientObsConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(MapdnCurriculumWoTransientObsConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MapdnCurriculumWoTransientObsEnv.run(cfg)


if __name__ == "__main__":
    main()
