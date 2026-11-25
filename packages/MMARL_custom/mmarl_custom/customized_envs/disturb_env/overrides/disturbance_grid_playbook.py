"""
扰动参数网格测试 Playbook

根据 rank 自动切换测试参数（摩擦力和包裹质量），用于评估 policy 在不同扰动参数组合下的性能。
"""

from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)

# 从实验目录导入 ParameterGrid
from .parameter_grid import ParameterGrid, ParameterGridConfig

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class DisturbanceGridParams(BasePlaybookParams):
    """
    扰动参数网格测试 Playbook 参数

    :param frictions: 摩擦力列表，默认 [1.5, 2.0, 2.5, 3.0, 3.5]
    :param masses: 包裹质量列表，默认 [0.5, 0.75, 1.0, 1.25, 1.5]
    :param trigger_step: 触发扰动的步数（默认 50，给模型稳定后再测试）
    """

    frictions: list[float] = field(default_factory=lambda: [1.5, 2.0, 2.5, 3.0, 3.5])
    masses: list[float] = field(default_factory=lambda: [0.5, 0.75, 1.0, 1.25, 1.5])
    trigger_step: int = 50


class DisturbanceGridPlaybook(MultiWalkerBasePlaybook):
    """
    扰动参数网格测试 Playbook：根据 rank 自动切换测试参数

    在 reset 时根据 env_rank 动态设置扰动参数，实现参数扫描。
    每个 rank 对应一个参数组合（摩擦力 × 质量）。
    在 trigger_step 时触发一次性扰动。
    """

    def __init__(self, name: str, params: DisturbanceGridParams | None = None):
        """
        初始化扰动参数网格测试 playbook

        :param name: playbook 名称
        :param params: Playbook 参数配置（dataclass 实例）
        """
        if params is None:
            params = DisturbanceGridParams()
        super().__init__(name, params=params)

        # 构建参数网格
        p = cast(DisturbanceGridParams, self.params)
        self._grid = ParameterGrid(
            ParameterGridConfig(
                frictions=p.frictions,
                masses=p.masses,
            )
        )

    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表

        根据当前 rank 动态生成 Events。
        注意：此方法在初始化时调用，此时还没有 rank 信息，
        所以返回空列表，实际 Events 在 on_reset 中动态创建。

        :return: EventSpec 列表（空列表，Events 在 on_reset 中动态创建）
        """
        return []

    def on_reset(self, env: "MMARLMultiWalkerEnv", ctx: dict[str, Any]) -> None:
        """
        在 reset 时根据 rank 动态设置扰动参数

        关键：此方法在 MMARLEnvInterfaceWithPluginsBase.reset() 中被调用，
              在底层 super().reset() **之前** 执行。
              因此可以修改 env.root_env，然后底层 reset 会使用新配置。

        :param env: MultiWalker 环境实例
        :param ctx: 上下文信息，包含 env_rank
        """
        rank = ctx.get("env_rank", 0)
        p = cast(DisturbanceGridParams, self.params)

        # 根据 rank 获取参数组合
        friction, mass = self._grid.get_params_by_rank(rank)

        # ════════════════════════════════════════════════════════════════
        # 动态创建 Events，在 trigger_step 时触发扰动
        # ════════════════════════════════════════════════════════════════
        # 注意：Events 需要在 MMARLEnvInterfaceWithPluginsBase 初始化时注册，
        #      但这里我们在 reset 时动态修改环境参数，而不是使用 Events。
        #      因为 Events 的 trigger_step 是固定的，而我们需要在 reset 时设置。

        # 存储到 ctx，供 Metric 使用
        ctx["current_friction"] = friction
        ctx["current_mass"] = mass

        # 在 env.root_env 上设置，供后续访问
        if env.root_env is not None:
            if not hasattr(env.root_env, "_current_test_friction"):
                env.root_env._current_test_friction = None  # type: ignore[attr-defined]
            if not hasattr(env.root_env, "_current_test_mass"):
                env.root_env._current_test_mass = None  # type: ignore[attr-defined]
            env.root_env._current_test_friction = friction  # type: ignore[attr-defined]
            env.root_env._current_test_mass = mass  # type: ignore[attr-defined]

    def before_step(
        self,
        env: "MMARLMultiWalkerEnv",
        actions: list[Any],
        ctx: dict[str, Any],
    ) -> None:
        """
        Step 前检查是否触发扰动

        在 trigger_step 时应用扰动参数。

        :param env: MultiWalker 环境实例
        :param actions: 动作列表
        :param ctx: 上下文信息，包含 step
        """
        current_step = ctx.get("step", 0)
        p = cast(DisturbanceGridParams, self.params)

        # 在 trigger_step 时触发扰动
        if current_step == p.trigger_step:
            friction = ctx.get("current_friction")
            mass = ctx.get("current_mass")

            root_env = env.root_env
            if root_env is None:
                return

            # 应用摩擦力变化
            if friction is not None:
                if root_env is not None and hasattr(root_env, "terrain"):
                    assert root_env.terrain is not None
                    for ter in root_env.terrain:
                        ter.fixtures[0].friction = friction

            # 应用质量变化
            if mass is not None:
                if hasattr(root_env, "package") and root_env.package is not None:
                    if hasattr(root_env.package, "mass"):
                        root_env.package.mass = mass
                    elif hasattr(root_env.package, "fixtures"):
                        # 通过修改密度来改变质量
                        for fixture in root_env.package.fixtures:
                            if hasattr(fixture, "density"):
                                fixture.density = mass / 10.0

