"""
暂态参数网格测试 Playbook

根据 rank 自动切换测试参数（WeightScale 和 OutageScale），用于评估 policy 在不同暂态扰动参数组合下的性能。
"""

from typing import Any, TYPE_CHECKING, cast
from dataclasses import dataclass, field

from mmarl.framework.core.env.plugins.core.playbooks import BasePlaybookParams
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.envs.multiwalker.mmarl.playbooks.base_playbook import (
    MultiWalkerBasePlaybook,
)
from common_logger import get_logger

from .transient_parameter_grid import (
    TransientParameterGrid,
    TransientParameterGridConfig,
)
from .curriculum_playbook import (
    WeightScale,
    OutageScale,
    WEIGHT_SCALE_MAP,
    OUTAGE_SCALE_MAP,
)

logger = get_logger(__name__)

if TYPE_CHECKING:
    from mmarl.framework.envs.multiwalker.mmarl.mmarl_multiwalker_env import (
        MMARLMultiWalkerEnv,
    )


@dataclass
class TransientGridParams(BasePlaybookParams):
    """
    暂态参数网格测试 Playbook 参数

    :param weight_scales: Weight 尺度列表，默认 ["L", "S", "NL", "NS"]
    :param outage_walker_indices: Outage Walker 索引列表，默认 [0, 1, 2]
    :param outage_scales: Outage 幅度列表，默认 ["L", "S"]
    :param trigger_step: 触发扰动的步数（默认 500，给模型稳定后再测试）

    注意：每次只启用一个扰动，总共 10 种组合（4 Weight + 3*2 Outage）
    """

    weight_scales: list[str] = field(default_factory=lambda: ["L", "S", "NL", "NS"])
    outage_walker_indices: list[int] = field(default_factory=lambda: [0, 1, 2])
    outage_scales: list[str] = field(default_factory=lambda: ["L", "S"])
    trigger_step: int = 500


class TransientGridPlaybook(MultiWalkerBasePlaybook):
    """
    暂态参数网格测试 Playbook：根据 rank 自动切换测试参数

    在 reset 时根据 env_rank 动态设置扰动参数，实现参数扫描。
    每个 rank 对应一个参数组合（Weight-only 或 Outage-only）。
    在 trigger_step 时触发一次性扰动。

    组合方式：4 Weight + 6 Outage = 10 种组合（每次只启用一个扰动）
    - Weight: 按 scale（L/S/NL/NS）区分
    - Outage: 3 walker × 2 幅度（L/S）= 6 种
    """

    def __init__(self, name: str, params: TransientGridParams | None = None):
        """
        初始化暂态参数网格测试 playbook

        :param name: playbook 名称
        :param params: Playbook 参数配置（dataclass 实例）
        """
        if params is None:
            params = TransientGridParams()
        super().__init__(name, params=params)

        # 构建参数网格
        p = cast(TransientGridParams, self.params)
        self._grid = TransientParameterGrid(
            TransientParameterGridConfig(
                weight_scales=p.weight_scales,
                outage_walker_indices=p.outage_walker_indices,
                outage_scales=p.outage_scales,
            )
        )

        # 记录初始质量（用于倍率计算）
        self._initial_package_mass: float | None = None

        # ════════════════════════════════════════════════════════════════
        # 当前 episode 的参数（跨 reset/step 保持）
        # ════════════════════════════════════════════════════════════════
        self._current_weight_scale: str | None = None
        self._current_outage_walker_idx: int | None = None
        self._current_outage_scale: str | None = None

    def get_events(self) -> list["EventSpec"]:
        """
        获取该 playbook 包含的 events 列表

        根据当前 rank 动态生成 Events。
        注意：此方法在初始化时调用，此时还没有 rank 信息，
        所以返回空列表，实际扰动在 before_step 中动态应用。

        :return: EventSpec 列表（空列表，扰动在 before_step 中动态应用）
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
        episode_count = ctx.get("episode_count", 1)

        # ════════════════════════════════════════════════════════════════
        # 计算参数组合索引
        # - Eval 模式：使用 rank（多个并行环境，每个 rank 对应不同参数）
        # - Render 模式：使用 episode_count（单环境，每个 episode 轮换参数）
        # ════════════════════════════════════════════════════════════════
        total_combinations = self._grid.get_total_combinations()

        # 如果只有一个环境（render 模式），用 episode_count 来轮换参数
        # episode_count 从 1 开始，需要减 1 转为从 0 开始的索引
        if rank == 0:
            combination_idx = (episode_count - 1) % total_combinations
        else:
            combination_idx = rank % total_combinations

        # 根据 combination_idx 获取参数组合（TransientGridEntry）
        entry = self._grid.get_params_by_rank(combination_idx)

        # ════════════════════════════════════════════════════════════════
        # 存储到实例变量（跨 reset/step 保持，ctx 每次 step 都是新的）
        # ════════════════════════════════════════════════════════════════
        self._current_weight_scale = entry.weight_scale
        self._current_outage_walker_idx = entry.outage_walker_idx
        self._current_outage_scale = entry.outage_scale

        # 记录初始质量（如果尚未记录）
        if env.root_env is not None:
            if hasattr(env.root_env, "package") and env.root_env.package is not None:
                self._initial_package_mass = env.root_env.package.mass
                logger.debug(
                    "[TransientGridPlaybook] Rank %d: 记录初始包裹质量 %.2f",
                    rank,
                    self._initial_package_mass,
                )

        # ════════════════════════════════════════════════════════════════
        # 输出详细的参数组合信息
        # ════════════════════════════════════════════════════════════════
        if entry.weight_scale is not None:
            # Weight 扰动
            try:
                weight_ratio = WEIGHT_SCALE_MAP[WeightScale(entry.weight_scale)]
                weight_info = f"{entry.weight_scale} ({weight_ratio:.1f}x)"
            except (ValueError, KeyError):
                weight_info = f"{entry.weight_scale} (unknown)"
            outage_info = "None"
        elif entry.outage_walker_idx is not None and entry.outage_scale is not None:
            # Outage 扰动
            weight_info = "None"
            try:
                motor_reduction = OUTAGE_SCALE_MAP[OutageScale(entry.outage_scale)]
                outage_info = f"Walker{entry.outage_walker_idx}/{entry.outage_scale} ({motor_reduction:.1f})"
            except (ValueError, KeyError):
                outage_info = (
                    f"Walker{entry.outage_walker_idx}/{entry.outage_scale} (unknown)"
                )
        else:
            weight_info = "None"
            outage_info = "None"

        logger.info(
            "[TransientGridPlaybook] Episode %d, Rank %d (组合索引 %d/%d): "
            "Weight=%s, Outage=%s",
            episode_count,
            rank,
            combination_idx,
            total_combinations - 1,
            weight_info,
            outage_info,
        )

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
        p = cast(TransientGridParams, self.params)

        # 在 trigger_step 时触发扰动
        if current_step != p.trigger_step:
            return

        rank = ctx.get("env_rank", 0)
        root_env = env.root_env
        if root_env is None:
            logger.warning(
                "[TransientGridPlaybook] Rank %d, Step %d: root_env 为 None，跳过扰动",
                rank,
                current_step,
            )
            return

        # ════════════════════════════════════════════════════════════════
        # 应用 Weight 扰动（使用 on_reset 中设置的实例变量）
        # ════════════════════════════════════════════════════════════════
        if self._current_weight_scale is not None:
            try:
                weight_scale = WeightScale(self._current_weight_scale)
                new_weight_ratio = WEIGHT_SCALE_MAP[weight_scale]
                self._apply_weight_change(root_env, new_weight_ratio)
                logger.info(
                    "[TransientGridPlaybook] Rank %d, Step %d: 应用 WeightChange %s (%.1fx)",
                    rank,
                    current_step,
                    self._current_weight_scale,
                    new_weight_ratio,
                )
            except (ValueError, KeyError) as e:
                logger.warning(
                    "[TransientGridPlaybook] Rank %d: 无效的 WeightScale '%s': %s",
                    rank,
                    self._current_weight_scale,
                    e,
                )

        # ════════════════════════════════════════════════════════════════
        # 应用 Outage 扰动（使用 on_reset 中设置的 walker_idx 和 scale）
        # ════════════════════════════════════════════════════════════════
        if (
            self._current_outage_walker_idx is not None
            and self._current_outage_scale is not None
        ):
            try:
                outage_scale = OutageScale(self._current_outage_scale)
                motor_reduction = OUTAGE_SCALE_MAP[outage_scale]
                self._apply_outage(
                    root_env, self._current_outage_walker_idx, motor_reduction
                )
                logger.info(
                    "[TransientGridPlaybook] Rank %d, Step %d: 应用 Outage Walker%d %s (%.1f)",
                    rank,
                    current_step,
                    self._current_outage_walker_idx,
                    self._current_outage_scale,
                    motor_reduction,
                )
            except (ValueError, KeyError) as e:
                logger.warning(
                    "[TransientGridPlaybook] Rank %d: 无效的 OutageScale '%s': %s",
                    rank,
                    self._current_outage_scale,
                    e,
                )

    def _apply_weight_change(self, root_env: Any, new_weight_ratio: float) -> None:
        """
        修改包裹重量（复用 curriculum_playbook 的逻辑）

        :param root_env: 底层环境实例
        :param new_weight_ratio: 新的重量倍数
        """
        # 边界条件检查
        if root_env is None:
            logger.warning("[TransientGridPlaybook] root_env 为 None，跳过重量变化")
            return

        if not hasattr(root_env, "package") or root_env.package is None:
            logger.warning("[TransientGridPlaybook] package 未初始化，跳过重量变化")
            return

        # 使用记录的初始质量（避免 magic number）
        DEFAULT_PACKAGE_MASS = 4.57
        if self._initial_package_mass is None:
            logger.warning(
                "[TransientGridPlaybook] 未记录初始质量，使用默认值 %.2f "
                "（可能不准确，请检查 on_reset 是否被调用）",
                DEFAULT_PACKAGE_MASS,
            )
            self._initial_package_mass = DEFAULT_PACKAGE_MASS

        # 更新状态变量（用于 observation）
        from .mw_transient_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            root_env.package_weight = new_weight_ratio  # type: ignore[attr-defined]

        # 更新物理质量（直接修改 package.mass）
        root_env.package.mass = self._initial_package_mass * new_weight_ratio

    def _apply_outage(
        self, root_env: Any, walker_idx: int, motor_reduction: float
    ) -> None:
        """
        应用 Walker Outage（复用 curriculum_playbook 的逻辑）

        :param root_env: 底层环境实例
        :param walker_idx: Walker 索引
        :param motor_reduction: Motor 降额因子（0.0 = 无影响，1.0 = 完全失效）
        """
        if root_env is None:
            logger.warning("[TransientGridPlaybook] root_env 为 None，跳过 outage")
            return

        # 检查是否是自定义的 MultiWalkerEnv（带 outage_status 属性）
        from .mw_transient_env import MultiWalkerEnv

        if isinstance(root_env, MultiWalkerEnv):
            # 更新 outage 状态
            root_env.outage_status[walker_idx] = True  # type: ignore[attr-defined]
            root_env.outage_reduction[walker_idx] = motor_reduction  # type: ignore[attr-defined]
