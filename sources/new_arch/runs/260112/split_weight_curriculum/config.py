"""
MultiWalker 分阶段 Weight 课程学习运行配置

课程学习策略：
- 阶段 1 (0-20M)：无扰动
- 阶段 2 (20M-25M)：Small Weight (0.2~1.0)
- 阶段 3 (25M-30M)：Large Weight (1.0~2.0)
- 阶段 4 (30M-40M)：Outage 扰动（固定 80%）

评估地形配置：
- 平地50步 -> 上坡20步（4度）-> 平地400步
"""

from dataclasses import dataclass, field
from typing import Any
import hydra
from hydra.core.config_store import ConfigStore

from mmarl_custom.customized_envs.multiwalker_transient_continuous import (
    MultiWalkerTransientContinuousEnv,
)
from mmarl_custom.customized_envs.multiwalker_transient_continuous.exp_config import (
    SplitWeightRunConfig,
    ContinuousEvalEnvConfig,
)
from mmarl.framework.core.configs.hydra_config import RunMode


# ════════════════════════════════════════════════════════════════
# 自定义评估环境配置（带地形）
# ════════════════════════════════════════════════════════════════


@dataclass
class CustomTerrainEvalEnvConfig(ContinuousEvalEnvConfig):
    """
    自定义地形评估环境配置

    地形配置：平地50步 -> 上坡20步（4度）-> 平地400步
    """

    def to_harl_env_args(self) -> dict[str, Any]:
        """转换为 HARL 期望的 env_args 结构，添加地形配置"""
        env_args = super().to_harl_env_args()

        # 添加地形配置：平地50 -> 上坡20（4度）-> 平地400
        env_args["terrain_config"] = [
            {"type": "terrain", "length": 400},
            # {"type": "up", "length": 50, "angle": 8.0},
            # {"type": "flat", "length": 400},
        ]

        return env_args


# ════════════════════════════════════════════════════════════════
# 运行配置
# ════════════════════════════════════════════════════════════════


@dataclass
class RunConfig(SplitWeightRunConfig):
    """本次运行配置"""

    mode: RunMode = RunMode.TRAIN

    # 使用自定义地形评估配置
    eval_env_cfg: CustomTerrainEvalEnvConfig = field(
        default_factory=CustomTerrainEvalEnvConfig
    )


cs = ConfigStore.instance()
cs.store(name="config", node=RunConfig)


@hydra.main(version_base=None, config_name="config")
def main(cfg: RunConfig) -> None:
    """主函数"""
    MultiWalkerTransientContinuousEnv.run(cfg)


if __name__ == "__main__":
    main()
