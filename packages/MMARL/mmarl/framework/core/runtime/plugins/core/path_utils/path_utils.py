"""路径工具函数

[已弃用] 请使用 PathManager 模块替代。
"""

import warnings
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmarl.framework.core import EnvId

from ..path_manager.path_manager import PathManager


def generate_run_group(env_id: "EnvId") -> str:
    """
    生成 run_group 路径

    [DEPRECATED] 请使用 PathManager.generate_run_group() 替代。

    此函数将在未来版本中移除。

    格式：YYMMDD/HHmm/ss-mmm-{env_name}
    例如：251231/1116/21-252-pettingzoo_mw

    :param env_id: 环境 ID
    :return: run_group 路径字符串
    """
    warnings.warn(
        "path_utils.generate_run_group() is deprecated. "
        "Use PathManager.generate_run_group() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return PathManager.generate_run_group(env_id.value)
