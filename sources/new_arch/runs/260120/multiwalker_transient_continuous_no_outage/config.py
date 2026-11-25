"""
MultiWalker 无 Outage 连续暂态环境运行配置

核心特性：
- 无 Outage 扰动：仅 Weight 扰动
- 分阶段 Weight 课程学习：Small (0.1~1.0) + Large (1.0~3.0)
- 30 组评估参数网格：0.1~3.0
- 无 Outage Observation：35 维（不含 outage one-hot）
- 默认 terrain_roughness=0.2

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-25M)：Small Weight 扰动 (0.1~1.0)
- 阶段 3 (25M-30M)：Large Weight 扰动 (1.0~3.0)
"""

from dataclasses import dataclass
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous_no_outage import (
    MultiWalkerTransientContinuousNoOutageEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous_no_outage.exp_config import (
    NoOutageContinuousRunConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


@dataclass
class RunConfig(NoOutageContinuousRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousNoOutageEnv.run(cfg)


if __name__ == "__main__":
    main()
