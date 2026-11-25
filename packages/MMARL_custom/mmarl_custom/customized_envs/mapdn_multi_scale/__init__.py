"""
MAPDN Multi-Scale 实验

支持 case33、case141、case322 三种场景规模的 MAPDN 电压控制实验：
- 通过 MapdnSceneScale 枚举自动配置场景参数和扰动强度
- 统一的 CustomizedEnv，避免代码重复
- 课程学习策略根据智能体数量动态调整
- 完全复用 mapdn_transient_curriculum 的 Override 配置
"""

from mmarl.framework.core.runtime.customized_env import BaseCustomizedEnv, EntrypointBundle
from .exp_config import MapdnMultiScaleConfig


class MapdnMultiScaleEnv(BaseCustomizedEnv):
    """MAPDN Multi-Scale 定制环境（支持 case33/case141/case322 场景切换）"""

    default_config_cls = MapdnMultiScaleConfig

    @classmethod
    def get_entrypoints(cls) -> EntrypointBundle:
        from .entrypoint import TrainEntrypoint, EvalEntrypoint, RenderEntrypoint

        return EntrypointBundle(
            train=TrainEntrypoint,
            eval=EvalEntrypoint,
            render=RenderEntrypoint,
        )
