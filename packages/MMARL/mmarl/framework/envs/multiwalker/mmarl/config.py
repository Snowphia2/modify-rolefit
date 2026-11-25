"""
MultiWalker 环境配置类

定义 MultiWalkerEnvConfig，继承自 BaseEnvConfig，包含 multiwalker 环境的所有参数。
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Union

from mmarl.framework.core.configs.configs import BaseEnvConfig
from mmarl.framework.core.configs.env_id import EnvId
from mmarl.framework.core.env.plugins.core.metrics import MetricSpec
from mmarl.framework.core.env.plugins.core.events import EventSpec
from mmarl.framework.core.env.plugins.core.playbooks import PlaybookSpec
from mmarl.framework.envs.multiwalker.mmarl.metrics import (
    PackageAngleParams,
    DeltaAngleParams,
    PackageProgressParams,
    EpisodeTerminationParams,
    EarlyStopParams,
    DeltaDeltaAngleParams,
)
from mmarl.framework.envs.multiwalker.mmarl.events import (
    FrictionChangeParams,
    SpeedChangeParams,
    PackageMassChangeParams,
    WalkerParalyzeParams,
)
from mmarl.framework.envs.multiwalker.mmarl.playbooks import (
    UphillParams,
    FrictionTestParams,
    SpeedTestParams,
    PackageMassTestParams,
    WalkerParalyzeTestParams,
    CombinedStressTestParams,
)


# ==============================================
# 扰动配置类
# ==============================================


@dataclass
class DisturbItemConfig:
    """单个扰动项配置"""

    disturb_enabled: bool = False
    obs_enabled: bool = False


@dataclass
class DisturbConfig:
    """扰动配置集合"""

    friction: DisturbItemConfig = field(default_factory=DisturbItemConfig)
    motor: DisturbItemConfig = field(default_factory=DisturbItemConfig)
    package_mass: DisturbItemConfig = field(default_factory=DisturbItemConfig)
    skill_move_speed: DisturbItemConfig = field(default_factory=DisturbItemConfig)


@dataclass
class MultiWalkerEnvConfig(BaseEnvConfig):
    """
    MultiWalker 环境配置

    包含 multiwalker 环境的所有参数，以及 metric_cfgs 和 playbook_cfgs。
    """

    env_id: EnvId = EnvId.PETTINGZOO_MW  # type: ignore[assignment]

    # ==============================================
    # 环境基础参数
    # ==============================================
    n_walkers: int = 3
    position_noise: float = 1e-3
    angle_noise: float = 1e-3
    forward_reward: float = 1.0
    terminate_reward: float = -100.0
    fall_reward: float = -10.0
    shared_reward: bool = True
    terminate_on_fall: bool = True
    remove_on_fall: bool = False
    terrain_length: int = 600
    max_cycles: int = 500

    # ==============================================
    # 自定义参数（custom）
    # ==============================================
    scenario: str = "default"  # "default", "move", 或其他
    use_angle_reward: bool = False
    talk: bool = False
    is_eval: bool = False
    terrain_config: list[dict[str, Any]] = field(default_factory=list)

    # ==============================================
    # 扰动参数（disturbs）
    # ==============================================
    disturbs: DisturbConfig = field(default_factory=DisturbConfig)

    # ==============================================
    # move scenario 特定参数
    # ==============================================
    reward_factor: float | None = None  # 仅在 move scenario 下使用

    # ==============================================
    # eval 扰动列表
    # ==============================================
    eval_disturb: list[dict[str, Any]] = field(default_factory=list)

    def to_harl_env_args(self) -> dict[str, Any]:
        """
        转换为 HARL 期望的 env_args 结构

        覆写基类的默认实现，因为 MultiWalker 需要将 disturbs 放入 custom 字典中。

        :return: HARL env_args 字典
        """
        # 使用 asdict 获取基础字典
        base_dict = asdict(self)

        # 提取 custom 相关字段
        custom: dict[str, Any] = {
            "scenario": self.scenario,
            "use_angle_reward": self.use_angle_reward,
            "talk": self.talk,
            "is_eval": self.is_eval,
            "disturbs": asdict(self.disturbs),
        }

        # 仅在 move scenario 下添加 reward_factor
        if self.scenario == "move" and self.reward_factor is not None:
            custom["reward_factor"] = self.reward_factor

        # 添加 eval_disturb
        if self.eval_disturb:
            custom["eval_disturb"] = self.eval_disturb

        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # 确保 render_mode 被包含（如果存在）
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        render_mode = getattr(self, "render_mode", None)

        # 构建完整的 env_args（排除 custom 相关字段和 disturbs）
        env_args = {
            "n_walkers": self.n_walkers,
            "position_noise": self.position_noise,
            "angle_noise": self.angle_noise,
            "forward_reward": self.forward_reward,
            "terminate_reward": self.terminate_reward,
            "fall_reward": self.fall_reward,
            "shared_reward": self.shared_reward,
            "terminate_on_fall": self.terminate_on_fall,
            "remove_on_fall": self.remove_on_fall,
            "terrain_length": self.terrain_length,
            "max_cycles": self.max_cycles,
            "custom": custom,
        }

        # 如果 render_mode 存在，添加到 env_args
        if render_mode is not None:
            env_args["render_mode"] = render_mode

        return env_args

    @classmethod
    def get_default_metric_specs(cls) -> list[MetricSpec]:
        """
        获取默认的 Metric 配置列表

        返回 MultiWalker 环境的默认 Metric 配置，包括：
        - PackageAngleMetric: 统计包裹角度
        - DeltaAngleMetric: 统计角度变化量
        - PackageProgressMetric: 统计包裹前进距离
        - EpisodeTerminationMetric: 统计 Episode 终止步数
        - EarlyStopMetric: 统计提前终止的 Episode 数量

        :return: MetricSpec 列表
        """
        return [
            MetricSpec(
                name="package_angle",
                impl_id="multiwalker.package_angle",
                params=PackageAngleParams(),
            ),
            MetricSpec(
                name="delta_angle",
                impl_id="multiwalker.delta_angle",
                params=DeltaAngleParams(),
            ),
            MetricSpec(
                name="delta_delta_angle",
                impl_id="multiwalker.delta_delta_angle",
                params=DeltaDeltaAngleParams(),
            ),
            MetricSpec(
                name="package_x",
                impl_id="multiwalker.package_progress",
                params=PackageProgressParams(),
            ),
            MetricSpec(
                name="episode_termination",
                impl_id="multiwalker.episode_termination",
                params=EpisodeTerminationParams(),
            ),
            MetricSpec(
                name="early_stop",
                impl_id="multiwalker.early_stop",
                params=EarlyStopParams(),
            ),
        ]


# ==============================================
# 【环境特定配置类（类型安全）】
# ==============================================


@dataclass
class MultiWalkerMetricConfig:
    """
    MultiWalker Metric 配置（类型安全）

    使用 Union 描述所有可能的 params 类型，IDE 提供完整补全。
    """

    name: str
    impl_id: str
    params: Union[
        PackageAngleParams,
        DeltaAngleParams,
        DeltaDeltaAngleParams,
        EpisodeTerminationParams,
        PackageProgressParams,
        None,
    ] = None


@dataclass
class MultiWalkerEventConfig:
    """
    MultiWalker Event 配置（类型安全）

    使用 Union 描述所有可能的 params 类型，IDE 提供完整补全。
    """

    name: str
    impl_id: str
    params: Union[
        FrictionChangeParams,
        SpeedChangeParams,
        PackageMassChangeParams,
        WalkerParalyzeParams,
        None,
    ] = None


@dataclass
class MultiWalkerPlaybookConfig:
    """
    MultiWalker Playbook 配置（类型安全）

    使用 Union 描述所有可能的 params 类型，IDE 提供完整补全。
    """

    name: str
    impl_id: str
    params: Union[
        UphillParams,
        FrictionTestParams,
        SpeedTestParams,
        PackageMassTestParams,
        WalkerParalyzeTestParams,
        CombinedStressTestParams,
        None,
    ] = None


# ==============================================
# 【便捷转换函数】
# ==============================================


def to_metric_spec(config: MultiWalkerMetricConfig) -> MetricSpec:
    """将 MultiWalkerMetricConfig 转换为 MetricSpec"""
    return MetricSpec(**asdict(config))


def to_event_spec(config: MultiWalkerEventConfig) -> EventSpec:
    """将 MultiWalkerEventConfig 转换为 EventSpec"""
    return EventSpec(**asdict(config))


def to_playbook_spec(config: MultiWalkerPlaybookConfig) -> PlaybookSpec:
    """将 MultiWalkerPlaybookConfig 转换为 PlaybookSpec"""
    return PlaybookSpec(**asdict(config))
