"""
SUMO Multi-Scale 实验

支持 2x2、3x3、4x4 三种场景规模的 SUMO 交通信号控制实验：
- 通过 SumoSceneScale 枚举自动配置场景文件和扰动参数
- 统一的 CustomizedEnv，避免代码重复
- 课程学习策略根据场景规模自动调整
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import SumoMultiScaleConfig


class SumoMultiScaleEnv(BaseCustomizedEnv):
    """SUMO Multi-Scale 定制环境（支持 2x2/3x3/4x4 场景切换）"""

    default_config_cls = SumoMultiScaleConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
