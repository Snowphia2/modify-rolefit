"""
自定义环境接口示例

演示如何使用 override 机制替换框架默认的环境接口实现。
通过 override `_create_environments` 方法，可以自定义 library_env 和 root_env 的创建逻辑。
"""

from typing import Any
from pettingzoo.utils.conversions import aec_to_parallel_wrapper
import supersuit as ss
from typing import cast

from mmarl.framework.core.override import override_candidate
from mmarl.framework.core.env import (
    GeneralObsType,
    GeneralActionType,
)
from mmarl.framework.envs.multiwalker.harl.multiwalker_interface import (
    MultiWalkerEnvInterface,
)
from harl.envs.pettingzoo_mw.walker.multiwalker.multiwalker import (
    env_with_raw,
    all_multiwalkers_united,
)


@override_candidate(MultiWalkerEnvInterface)
class MyMultiWalkerEnvInterface(MultiWalkerEnvInterface):
    """
    自定义 MultiWalker 环境接口

    通过 override `_create_environments` 方法，可以自定义环境创建逻辑。
    例如：可以添加额外的 wrapper、修改环境参数、或使用完全不同的环境实现。
    """

    def _create_environments(
        self, args: dict[str, Any]
    ) -> tuple[
        aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
        all_multiwalkers_united,
    ]:
        """
        自定义环境创建逻辑

        此示例展示如何：
        1. 修改环境参数（例如添加自定义参数）
        2. 添加额外的 wrapper
        3. 使用自定义的环境创建逻辑

        :param args: 环境参数字典
        :return: (library_env, root_env) 元组
        """
        # 示例：可以修改 args 添加自定义参数
        # modified_args = {**args, "custom_param": "custom_value"}

        # 使用默认的环境创建逻辑
        base_env, raw_env = env_with_raw(**args)
        root_env: all_multiwalkers_united = raw_env.env

        # 可以在这里添加额外的 wrapper 或修改
        # 例如：添加自定义的 observation wrapper
        library_env = cast(
            aec_to_parallel_wrapper[str, GeneralObsType, GeneralActionType],
            ss.pad_action_space_v0(
                ss.pad_observations_v0(aec_to_parallel_wrapper(base_env))
            ),
        )

        # 示例：可以在这里对 root_env 进行自定义修改
        # root_env.custom_setting = "custom_value"

        return library_env, root_env






