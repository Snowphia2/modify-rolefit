"""
包裹质量变化事件

在指定步数时改变包裹质量。
"""

from typing import Any, TYPE_CHECKING, cast

from mmarl.framework.envs.multiwalker.mmarl.events.base_event import (
    MultiWalkerBaseEvent,
)
from mmarl.framework.envs.multiwalker.mmarl.events.params import (
    PackageMassChangeParams,
)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


class PackageMassChangeEvent(MultiWalkerBaseEvent):
    """
    包裹质量变化事件

    在指定步数时改变包裹质量。
    """

    def on_reset(
        self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]
    ) -> None:
        """重置时不做任何操作"""
        pass

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """step 前不做任何操作"""
        pass

    def after_step(
        self,
        env: "MMARLMultiWalkerEnv",
        transition: dict[str, Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        step 后检查是否需要改变包裹质量

        :param env: MultiWalker 环境实例（类型已特化）
        :param transition: transition 信息
        :param ctx: 上下文信息
        """
        if self.params is None:
            return

        p = cast(PackageMassChangeParams, self.params)
        current_step = ctx.get("step", 0)
        if current_step == p.trigger_step:
            # 修改包裹质量
            # env 类型为 MMARLMultiWalkerEnv，无需空值检查
            root_env = env.root_env
            package = root_env.package
            if package is not None:
                # 修改包裹的密度或质量
                if hasattr(package, "mass"):
                    package.mass = p.new_mass
                elif hasattr(package, "fixtures"):
                    # 通过修改密度来改变质量
                    for fixture in package.fixtures:
                        if hasattr(fixture, "density"):
                            # 计算新的密度（质量 = 密度 * 体积）
                            # 这里简化处理，直接设置一个比例
                            fixture.density = p.new_mass / 10.0
